using SpawnDev.Codecs.Video;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

// Written clean-room (docs/CLEANROOM.md) from ComfyUI's /object_info entries and black-box runs (2026-11-12): the files Load Video lists (by
// extension), what Get Video Components gives for a loaded file (bit depth "8", colour space "sRGB", no audio when the file has none), and Load
// Video's ui entry. The decoding is SpawnDev.Codecs' video loader (WebM / Matroska, MP4, IVF; VP9 and AV1), whose frames Geordi checked bit for
// bit against ComfyUI's LoadVideo (Fixtures/codecs-load-refs, and 2026-12-15 the AV1 files ComfyUI's SaveVideo writes). AAC sound (ComfyUI writes
// it in MP4) is decoded by SpawnDev.MultiMedia (Media Foundation / WebCodecs), the priming dropped as ffmpeg drops it.

/// <summary>
/// Load Video: a video file from the input folder as a VIDEO (frames, frame rate, sound). Lists what ComfyUI lists (3gp, avi, m4v, mkv, mov, mp4,
/// mpeg, mpg, ogv, webm, wmv); SpawnGen decodes WebM / Matroska, MP4 / MOV and IVF files with VP9 or AV1 video (Opus, Vorbis or AAC sound) so far.
/// Frames are RGB in 0..1 (an alpha channel is dropped, as ComfyUI does); the sound is channels x samples.
/// </summary>
[Node("LoadVideo", Category = "video", DisplayName = "Load Video")]
public sealed class LoadVideo
{
    /// <summary>The extensions ComfyUI's Load Video lists (measured).</summary>
    public static readonly string[] Extensions = [".3gp", ".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ogv", ".webm", ".wmv"];

    public static string[] VideoNames() =>
        [.. InputFiles.Store.List(n => Extensions.Contains(Path.GetExtension(n).ToLowerInvariant()))];

    public async Task<(VideoClip Video, UiOutput Ui)> ExecuteAsync([Input(OptionsProvider = nameof(VideoNames), Upload = "video")] string file, IServiceProvider services)
    {
        var name = RecordAudio.StripAnnotation(file);
        var bytes = await InputFiles.Store.ReadAsync(name);
        var accelerator = (await GpuHelpers.RuntimeAsync(services)).Accelerator;
        // Codecs 1.1.19: a load that starts during the idle warm-up waits for the kernels it needs and builds none twice (SpawnGen's own wait
        // for the whole warm-up went: it would now also wait for the idle full-parser build, measured no gain on 2026-12-16)
        var video = await ReadAsync(LoaderFor(accelerator), name, bytes);
        if (video.Timings is { } timings) Console.WriteLine($"[loadvideo] {name}: {timings}");
        var audio = Audio(video.Audio) ?? await DecodeAacAsync(video.UndecodedAudio);
        var clip = new VideoClip(Frames(video), video.FrameRate, audio, video.BitDepth.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ColorSpace(video.TransferCharacteristics));

        var entry = new ResultFile(Path.GetFileName(name), Path.GetDirectoryName(name)?.Replace('\\', '/') ?? "", "input")
        {
            Metadata = new ResultMetadata("video", video.Width, video.Height)
            {
                Duration = Math.Round(Math.Max(clip.Seconds, clip.Audio is { } a ? a.Seconds : 0), 3), Fps = video.FrameRate,
            },
        };
        var ui = new UiOutput("images", new object[] { entry });
        ui["animated"] = new object[] { true };
        return (clip, ui);
    }

    /// <summary>The film, or an error that names the file and says whether it is too large, of another kind, or damaged.</summary>
    internal static async Task<LoadedVideo> ReadAsync(VideoLoaderGpu loader, string name, byte[] bytes)
    {
        try { return await loader.LoadAsync(bytes); }
        catch (SpawnDev.Codecs.DecodeLimitException e) { throw TooLarge.Said($"'{name}'", e); }
        catch (NotSupportedException e)
        {
            throw new NotSupportedException($"'{name}': {e.Message} (SpawnGen decodes VP9 and AV1 video in WebM, MKV, MP4, MOV and IVF files so far)", e);
        }
        catch (InvalidDataException e) { throw SpawnGen.Nodes.Core.DamagedFile.Named(name, e); }
    }

    /// <summary>
    /// Get Video Components' color_space from the stream's transfer characteristics (ITU-T H.273 code), as ComfyUI's VIDEO_TRANSFER_COLOR_SPACES
    /// maps it: BT.709 (1) and sRGB (13) are "sRGB", HLG (18) "HDR", PQ (16) "HDR PQ", anything else (2 = unspecified) "sRGB".
    /// </summary>
    internal static string ColorSpace(int transferCharacteristics) => transferCharacteristics switch
    {
        18 => "HDR",
        16 => "HDR PQ",
        _ => "sRGB",
    };

    sealed class SharedLoader(VideoLoaderGpu loader)
    {
        public readonly VideoLoaderGpu Loader = loader;
        public Task? WarmUp;
    }

    static readonly System.Runtime.CompilerServices.ConditionalWeakTable<ILGPU.Runtime.Accelerator, SharedLoader> Loaders = new();

    static SharedLoader Shared(ILGPU.Runtime.Accelerator accelerator) => Loaders.GetValue(accelerator, a => new SharedLoader(new VideoLoaderGpu(a)));

    /// <summary>
    /// The accelerator's one video loader. It holds its warmed decoders (ILGPU's kernel caches hold kernels weakly: a loader made per load
    /// built every kernel again, minutes per load in the browser, Geordi 2026-12-15); it lives as long as the accelerator.
    /// </summary>
    internal static VideoLoaderGpu LoaderFor(ILGPU.Runtime.Accelerator accelerator) => Shared(accelerator).Loader;

    /// <summary>
    /// Builds the loader's kernels once (the idle warm-up, CodecWarmUp): every caller gets the same task, so a warm-up already under way is
    /// joined, never repeated. It is what common files need: AV1 key and motion frames, VP9, the converter, Opus. The full AV1 parser, which only
    /// files with rare coding tools need (some screen recordings), is left to the first such file, which then waits about two minutes for it
    /// (Chrome, RTX 2060). Built ahead for everyone (until 2026-12-23) it kept Chrome's GPU process busy for 135 s after the first video instead
    /// of 36, and a page opened or reloaded in that time could not draw until it was done.
    /// </summary>
    internal static Task WarmUpAsync(ILGPU.Runtime.Accelerator accelerator)
    {
        var shared = Shared(accelerator);
        lock (shared) return shared.WarmUp ??= shared.Loader.WarmUpAsync();
    }

    /// <summary>The decoded frames (each H x W x 3 interleaved, ComfyUI's IMAGE layout) as one batch.</summary>
    internal static ImageBatch Frames(LoadedVideo video)
    {
        int per = video.Width * video.Height * 3;
        var batch = new ImageBatch(video.Frames.Count, video.Height, video.Width, 3);
        for (int f = 0; f < video.Frames.Count; f++)
        {
            if (video.Frames[f].Length != per) throw new InvalidDataException($"Frame {f} has {video.Frames[f].Length} values, expected {per}.");
            Array.Copy(video.Frames[f], 0, batch.Data, f * per, per);
        }
        return batch;
    }

    /// <summary>
    /// A sound track the video loader leaves undecoded: AAC (ComfyUI writes it beside the video in MP4) through SpawnDev.MultiMedia, the encoder
    /// priming dropped and the end padding kept, as ffmpeg (ComfyUI's LoadVideo) does. Null without one; another codec is an error that names it.
    /// </summary>
    internal static async Task<AudioClip?> DecodeAacAsync(UndecodedAudio? track)
    {
        if (track is null) return null;
        if (track.Codec != "mp4a") throw new NotSupportedException($"the video's sound is {track.Codec}, which SpawnGen does not decode yet");
        using var decoder = await SpawnDev.MultiMedia.AudioDecoderFactory.CreateAacAsync(track.Config, track.SampleRate, track.Channels);
        var packets = track.Packets.Select(p => ((ReadOnlyMemory<byte>)p.Data, p.Pts * 10_000_000L / Math.Max(1, track.Timescale)));
        var skip = (int)(track.PrimingSamples * track.SampleRate / Math.Max(1, track.Timescale));
        var samples = await SpawnDev.MultiMedia.AudioDecoderFactory.DecodeAllAsync(decoder, packets, skip);
        return Audio(new LoadedAudio(decoder.SampleRate, decoder.Channels, samples));
    }

    /// <summary>Interleaved samples to channels x samples (ComfyUI's waveform layout); null without sound.</summary>
    internal static AudioClip? Audio(LoadedAudio? audio)
    {
        if (audio is null || audio.Channels <= 0) return null;
        int n = audio.Samples.Length / audio.Channels;
        var channels = new float[audio.Channels][];
        for (int c = 0; c < audio.Channels; c++)
        {
            var s = channels[c] = new float[n];
            for (int i = 0; i < n; i++) s[i] = audio.Samples[i * audio.Channels + c];
        }
        return new AudioClip(channels, audio.SampleRate);
    }
}
