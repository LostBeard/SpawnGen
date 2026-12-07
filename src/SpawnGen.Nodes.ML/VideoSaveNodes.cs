using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.Codecs.Video;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

// Written clean-room (docs/CLEANROOM.md) from ComfyUI's /object_info entries (Save Video, Save WEBM: inputs, tooltips, defaults) and black-box
// runs (2026-11-12): file names (prefix_00001_.ext in the prefix's subfolder), the ui entry and its metadata (kind video, size, duration, fps;
// frame_count for MP4 only, not for MKV or WebM), auto picking MP4 (WebM for AV1), MKV staying MKV for every codec. Encoding is SpawnDev.Codecs' VideoFileEncoderGpu. SpawnDev.Codecs is patent-free:
// no H.264, so SpawnGen writes AV1 (sides that are multiples of 64) or VP9 where ComfyUI writes H.264. crf maps to the encoders' quantizer index as
// libvpx / libaom map cq-level (Codecs' VideoFileEncodeOptions.QIndexFromCrf); every frame is a key frame for now, so files are larger than ComfyUI's.

/// <summary>What the video save nodes share: the codec choice, the frame rate as a fraction, the sound, the ui entry.</summary>
internal static class VideoFiles
{
    /// <summary>crf (cq-level, a FLOAT widget in ComfyUI) rounded into 0..63, then Codecs' libvpx / libaom quantizer_to_qindex table.</summary>
    public static int QIndexFromCrf(double crf) => VideoFileEncodeOptions.QIndexFromCrf((int)Math.Round(Math.Clamp(crf, 0, 63)));

    /// <summary>AV1 needs both sides to be multiples of 64 in Codecs' encoder.</summary>
    public static bool Av1Fits(int width, int height) => width % 64 == 0 && height % 64 == 0;

    /// <summary>The frame rate as a fraction: whole numbers over 1, the NTSC rates (29.97, 23.976, 59.94) over 1001, others over 1000 reduced.</summary>
    public static (int Num, int Den) Rational(double fps)
    {
        if (fps <= 0 || double.IsNaN(fps)) throw new ArgumentOutOfRangeException(nameof(fps), "The frame rate must be above 0.");
        if (Math.Abs(fps - Math.Round(fps)) < 1e-6) return ((int)Math.Round(fps), 1);
        double ntsc = fps * 1001 / 1000;
        if (Math.Abs(ntsc - Math.Round(ntsc)) < 1e-3) return ((int)Math.Round(ntsc) * 1000, 1001);
        int num = (int)Math.Round(fps * 1000), den = 1000, g = Gcd(num, den);
        return (num / g, den / g);
        static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
    }

    /// <summary>The sound as the Opus encoder takes it: interleaved, at an Opus rate (others resampled to 48 kHz).</summary>
    public static LoadedAudio? Audio(AudioClip? clip)
    {
        if (clip is null || clip.ChannelCount == 0) return null;
        if (clip.SampleRate is not (8000 or 12000 or 16000 or 24000 or 48000)) clip = AudioDsp.Resample(clip, 48000);
        int n = clip.Channels[0].Length, c = clip.ChannelCount;
        var interleaved = new float[n * c];
        for (int ch = 0; ch < c; ch++)
            for (int i = 0; i < n; i++) interleaved[i * c + ch] = clip.Channels[ch][i];
        return new LoadedAudio(clip.SampleRate, c, interleaved);
    }

    public static async Task<(ResultFile File, UiOutput Ui)> SaveAsync(ImageBatch frames, double fps, AudioClip? audio, string filenamePrefix, VideoContainer container,
        VideoCodec codec, int? qindex, NodeContext context, IServiceProvider services)
    {
        var accelerator = (await GpuHelpers.RuntimeAsync(services)).Accelerator;
        int w = frames.Width, h = frames.Height;
        var prefix = SavePrefix.ComputeVars(filenamePrefix, w, h, DateTime.Now);
        var mp4 = container == VideoContainer.Mp4;
        var extension = container switch { VideoContainer.Mp4 => "mp4", VideoContainer.Mkv => "mkv", _ => "webm" };
        // the file is built on the device and stored from there (Codecs 1.1.7: in the browser straight into JS, nothing in the .NET heap)
        var store = Results.For(services);
        var file = (await EncodeOnDeviceAsync(frames, fps, audio, container, codec, qindex, accelerator,
            view => store.SaveDeviceAsync("output", prefix, view, extension))) with
        {
            Metadata = new ResultMetadata("video", w, h)
            {
                Duration = Math.Round(frames.Batch / fps, 6), Fps = fps, FrameCount = mp4 ? frames.Batch : null,
            },
        };
        var ui = new UiOutput("images", new object[] { file });
        ui["animated"] = new object[] { true };
        return (file, ui);
    }

    /// <summary>
    /// The frames (and sound) as a video file's bytes, encoded from the frames on the device (Codecs' device overload: nothing of the picture
    /// crosses to the host; 2026-12-07, it had been a .NET pixel loop into float[]s, the .NET heap in the browser). RGBA frames lose their
    /// alpha on the device first. A clip held in several buffers cannot be encoded yet: Codecs' encoder takes one buffer of frames.
    /// </summary>
    public static Task<byte[]> EncodeAsync(ImageBatch frames, double fps, AudioClip? audio, VideoContainer container, VideoCodec codec, int? qindex,
        ILGPU.Runtime.Accelerator accelerator) =>
        EncodeOnDeviceAsync(frames, fps, audio, container, codec, qindex, accelerator, async view => await view.CopyToHostAsync());

    /// <summary>
    /// <see cref="EncodeAsync"/> with the file on the device: <paramref name="consume"/> gets exactly the file as a device view, valid while it runs
    /// (SpawnDev.Codecs 1.1.7's EncodeToDeviceAsync). The frames go to the encoder as they are held, one view per part of the clip (a clip larger
    /// than one GPU buffer is in parts: 2026-12-07, TJ's 1344x960 x 185 frames), grey / RGB / RGBA as they are (FrameChannels); a two-channel
    /// picture is made RGB in a kernel first.
    /// </summary>
    public static async Task<T> EncodeOnDeviceAsync<T>(ImageBatch frames, double fps, AudioClip? audio, VideoContainer container, VideoCodec codec, int? qindex,
        ILGPU.Runtime.Accelerator accelerator, Func<ILGPU.Runtime.ArrayView1D<byte, ILGPU.Stride1D.Dense>, Task<T>> consume)
    {
        if (frames.Batch == 0) throw new ArgumentException("There are no frames to save.");
        int w = frames.Width, h = frames.Height, channels = frames.Channels;
        var views = (await frames.DevicePartsAsync(accelerator)).Select(p => p.View).ToList();
        var owned = new List<IDisposable>();
        try
        {
            if (channels == 2)
            {
                for (int i = 0; i < views.Count; i++)
                {
                    var rgb = accelerator.Allocate1D<float>(views[i].Length / 2 * 3);
                    owned.Add(rgb);
                    ImageKernels.ToRgb(accelerator, views[i], 2, rgb.View);
                    views[i] = rgb.View;
                }
                channels = 3;
            }
            var (num, den) = Rational(fps);
            using var encoder = new VideoFileEncoderGpu(accelerator);
            var file = await encoder.EncodeToDeviceAsync(views, w, h, num, den, Audio(audio),
                new VideoFileEncodeOptions { Container = container, Codec = codec, QIndex = qindex, FrameChannels = channels });
            return await consume(file);
        }
        finally { foreach (var o in owned) o.Dispose(); }
    }
}

/// <summary>
/// Save Video: the VIDEO as a file in the output folder (prefix "video/ComfyUI" gives video/ComfyUI_00001_.mp4), with its sound (Opus). ComfyUI's
/// format / codec / encoding choices; codec auto writes AV1 when both sides are multiples of 64, else VP9 (ComfyUI writes H.264, which SpawnGen
/// does not: SpawnDev.Codecs is patent-free). Format auto is MP4, WebM for AV1; MKV is Matroska for every codec. The prompt and workflow are
/// not embedded in the file yet.
/// </summary>
[Node("SaveVideo", Category = "video", DisplayName = "Save Video", IsOutput = true, Description = "Saves the input videos to your ComfyUI output directory."), DeviceTensors]
public sealed class SaveVideo
{
    const string CodecTip = "The output video codec. Auto preserves a compatible source stream. H.264 and AV1 re-encoding support SDR, HDR (HLG), and HDR PQ.";

    static DynamicOption Codec(string key, double crf, double max) => new(key, DynamicInput.Nested("encoding",
        [
            new DynamicOption("auto"),
            new DynamicOption("re-encode", DynamicInput.Float("crf", crf, 0, max, 1, "Lower values produce higher quality and larger files.")),
        ], tooltip: $"Automatic preserves compatible {(key == "h264" ? "H.264" : "AV1")} streams. Re-encode applies custom encoding options."));

    static DynamicInput Codecs(bool h264) => DynamicInput.Nested("codec",
        h264 ? [new DynamicOption("auto"), Codec("h264", 18, 51), Codec("av1", 24, 63)] : [new DynamicOption("auto"), Codec("av1", 24, 63)], tooltip: CodecTip);

    public static IEnumerable<DynamicOption> Formats() =>
        [new("auto", Codecs(true)), new("mp4", Codecs(true)), new("mkv", Codecs(true)), new("webm", Codecs(false))];

    public async Task<(VideoClip Video, UiOutput Ui)> ExecuteAsync(
        [Input(Tooltip = "The video to save.")] VideoClip video, NodeContext context, IServiceProvider services,
        [Input(Tooltip = "The prefix for the file to save. This may include formatting information such as %date:yyyy-MM-dd% or %Empty Latent Image.width% to include values from nodes.")]
        string filenamePrefix = "video/ComfyUI",
        [DynamicCombo(nameof(Formats)), Input(Tooltip = "The output container. Auto uses MP4 for Auto/H.264 and WebM for AV1. MP4, MKV, and WebM select a specific container.")]
        DynamicChoice? format = null)
    {
        var codecChoice = format?.Get<DynamicChoice?>("codec", null);
        string formatKey = format?.Key ?? "auto", codecKey = codecChoice?.Key ?? "auto";
        var encoding = codecChoice?.Get<DynamicChoice?>("encoding", null);
        int? qindex = encoding?.Key == "re-encode" ? VideoFiles.QIndexFromCrf(encoding.Get("crf", codecKey == "h264" ? 18.0 : 24.0)) : null;

        if (codecKey == "h264")
            throw new NotSupportedException("H.264 is not available: SpawnGen's codecs are patent-free. Choose codec auto (AV1 or VP9) or av1.");
        var frames = video.Frames;
        bool av1 = codecKey == "av1" || VideoFiles.Av1Fits(frames.Width, frames.Height);
        if (av1 && !VideoFiles.Av1Fits(frames.Width, frames.Height))
            throw new NotSupportedException($"AV1 needs sides that are multiples of 64 for now, got {frames.Width}x{frames.Height}; choose codec auto (VP9).");
        var container = formatKey switch
        {
            "webm" => VideoContainer.WebM, "mp4" => VideoContainer.Mp4, "mkv" => VideoContainer.Mkv,
            _ => codecKey == "av1" ? VideoContainer.WebM : VideoContainer.Mp4,
        };
        var (_, ui) = await VideoFiles.SaveAsync(frames, video.Fps, video.Audio, filenamePrefix, container, av1 ? VideoCodec.Av1 : VideoCodec.Vp9, qindex, context, services);
        return (video, ui);
    }
}

/// <summary>
/// Save WEBM: the pictures as a WebM video (VP9 or AV1, no sound) in the output folder, prefix_00001_.webm. crf as ComfyUI's (lower is better and
/// larger). An alpha channel is not kept yet (ComfyUI keeps it with VP9).
/// </summary>
[Node("SaveWEBM", Category = "video", DisplayName = "Save WEBM", IsOutput = true, OutputNames = ["images"]), DeviceTensors]
public sealed class SaveWEBM
{
    public async Task<(ImageBatch Images, UiOutput Ui)> ExecuteAsync(
        [Input(Tooltip = "RGBA images are saved with their alpha channel as transparency (vp9 codec only).")] ImageBatch images, NodeContext context, IServiceProvider services,
        string filenamePrefix = "ComfyUI",
        [Input(Options = ["vp9", "av1"])] string codec = "vp9",
        [Input(Min = 0.01, Max = 1000.0, Step = 0.01)] double fps = 24.0,
        [Input(Min = 0.0, Max = 63.0, Step = 1, Tooltip = "Higher crf means lower quality with a smaller file size, lower crf means higher quality higher filesize.")] double crf = 32.0)
    {
        if (codec == "av1" && !VideoFiles.Av1Fits(images.Width, images.Height))
            throw new NotSupportedException($"AV1 needs sides that are multiples of 64 for now, got {images.Width}x{images.Height}; choose vp9.");
        var (_, ui) = await VideoFiles.SaveAsync(images, fps, null, filenamePrefix, VideoContainer.WebM, codec == "av1" ? VideoCodec.Av1 : VideoCodec.Vp9,
            VideoFiles.QIndexFromCrf(crf), context, services);
        return (images, ui);
    }
}
