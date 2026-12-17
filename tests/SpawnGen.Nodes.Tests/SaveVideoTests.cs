using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnDev.Codecs.Video;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>Save Video / Save WEBM: the codec and quality choices, and files that load back (WebM through Codecs' loader) on the CPU accelerator.</summary>
public class SaveVideoTests
{
    static ImageBatch Frames(int n, int w, int h)
    {
        var b = new ImageBatch(n, h, w, 3);
        for (int f = 0; f < n; f++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = ((f * h + y) * w + x) * 3;
                    b.Data[i] = x / (float)(w - 1); b.Data[i + 1] = y / (float)(h - 1); b.Data[i + 2] = f / (float)Math.Max(1, n - 1);
                }
        return b;
    }

    [TestCase(0, 1)]
    [TestCase(24, 96)]
    [TestCase(32, 128)]
    [TestCase(61, 244)]
    [TestCase(62, 249)]
    [TestCase(63, 255)]
    public void Crf_maps_to_the_quantizer_index_as_libvpx_and_libaom_do(double crf, int qindex) =>
        Assert.That(VideoFilesAccess.QIndexFromCrf(crf), Is.EqualTo(qindex));

    [TestCase(24.0, 24, 1)]
    [TestCase(29.97, 30000, 1001)]
    [TestCase(23.976, 24000, 1001)]
    [TestCase(12.5, 25, 2)]
    public void The_frame_rate_becomes_a_fraction(double fps, int num, int den) => Assert.That(VideoFilesAccess.Rational(fps), Is.EqualTo((num, den)));

    [Test]
    public async Task A_VP9_WebM_with_sound_loads_back_with_its_frames_rate_and_sound()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        var frames = Frames(6, 64, 48);
        var tone = new AudioClip([Enumerable.Range(0, 22050).Select(i => MathF.Sin(i * 0.05f) * 0.4f).ToArray(), new float[22050]], 44100);
        var bytes = await VideoFilesAccess.EncodeAsync(frames, 12.0, tone, VideoContainer.WebM, VideoCodec.Vp9, VideoFilesAccess.QIndexFromCrf(10), accelerator);
        var video = await new WebMVideoLoaderGpu(accelerator).LoadAsync(bytes);
        Assert.That((video.Width, video.Height, video.Frames.Count, video.FrameRate), Is.EqualTo((64, 48, 6, 12.0)));
        double err = 0;
        for (int f = 0; f < 6; f++)
            for (int i = 0; i < video.Frames[f].Length; i++) err += Math.Abs(video.Frames[f][i] - frames.Data[f * 64 * 48 * 3 + i]);
        Assert.That(err / frames.Data.Length, Is.LessThan(0.03), "the frames come back");
        Assert.That((video.Audio!.SampleRate, video.Audio.Channels), Is.EqualTo((48000, 2)), "44.1 kHz sound is resampled to an Opus rate");
        Assert.That(video.Audio.Samples.Length / 2, Is.EqualTo(24000).Within(960), "half a second of sound");
    }

    /// <summary>
    /// The encode reads the frames on the device (2026-12-07: it had been a .NET pixel loop); RGBA frames lose their alpha there and give the same
    /// file as the same pictures without it.
    /// </summary>
    [Test]
    public async Task RGBA_frames_save_the_same_file_as_their_RGB()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        var rgb = Frames(4, 64, 48);
        var rgba = new ImageBatch(4, 48, 64, 4);
        for (int p = 0; p < 4 * 48 * 64; p++) { for (int k = 0; k < 3; k++) rgba.Data[p * 4 + k] = rgb.Data[p * 3 + k]; rgba.Data[p * 4 + 3] = 0.25f; }
        var a = await VideoFilesAccess.EncodeAsync(rgb, 12.0, null, VideoContainer.WebM, VideoCodec.Vp9, VideoFilesAccess.QIndexFromCrf(20), accelerator);
        var b = await VideoFilesAccess.EncodeAsync(rgba, 12.0, null, VideoContainer.WebM, VideoCodec.Vp9, VideoFilesAccess.QIndexFromCrf(20), accelerator);
        Assert.That(b, Is.EqualTo(a));
    }

    /// <summary>
    /// A clip on the device goes through Create Video (a device node: nothing read back) to Trim Video (a host node): the executor finds the
    /// frames inside the VIDEO and brings them over for it (ICarriesTensors), so the trimmed frames are right.
    /// </summary>
    [Test]
    public async Task A_device_clip_reaches_a_host_video_node_through_create_video()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        var host = Frames(6, 64, 48);
        var device = ImageBatch.FromDevice(6, 48, 64, 3, accelerator.Allocate1D(host.Data));
        var registry = new SpawnGen.Engine.Nodes.NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);
        var g = new SpawnGen.Engine.Graph.PromptGraph();
        g.Add("clip", "EmptyImage", ("width", 64L), ("height", 48L), ("batch_size", 6L), ("color", 0L));
        g.Add("video", "CreateVideo", ("images", SpawnGen.Engine.Graph.PromptInput.Link("clip")), ("fps", 6.0));
        g.Add("cut", "Video Slice", ("video", SpawnGen.Engine.Graph.PromptInput.Link("video")), ("start_time", 0.5), ("duration", 0.5), ("strict_duration", false));
        g.Add("parts", "GetVideoComponents", ("video", SpawnGen.Engine.Graph.PromptInput.Link("cut")));
        var run = await new SpawnGen.Engine.Execution.PromptExecutor(registry).ExecuteAsync(g, new SpawnGen.Engine.Execution.ExecutionOptions
        {
            OutputNodeIds = ["parts"],
            ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["clip"] = new([device], null) },
        });
        Assert.That(device.OnHost, Is.True, "the host node's input was brought over from inside the VIDEO");
        var cut = (ImageBatch)run.Outputs["parts"].Values[0]!;
        Assert.That(cut.Batch, Is.EqualTo(3), "frames 3, 4, 5 (0.5 s to 1 s at 6 fps)");
        Assert.That(cut.Data, Is.EqualTo(host.Data[(3 * 64 * 48 * 3)..]));
    }

    /// <summary>
    /// A clip held in parts (a clip larger than one GPU buffer comes from the library that way; TJ's 1344x960 x 185 frames is 2.86 GB) saves the
    /// same file as the same frames in one buffer (Codecs 1.1.7: the encoder takes the parts, and the file is built on the device).
    /// </summary>
    [Test]
    public async Task A_clip_held_in_parts_saves_the_same_file_as_one_buffer()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        var whole = Frames(4, 64, 48);
        long item = 64L * 48 * 3;
        var parts = new List<MemoryBuffer1D<float, ILGPU.Stride1D.Dense>>
        {
            accelerator.Allocate1D(whole.Data.AsSpan(0, (int)item).ToArray()),
            accelerator.Allocate1D(whole.Data.AsSpan((int)item, (int)(3 * item)).ToArray()),
        };
        using var split = ImageBatch.FromDeviceParts(48, 64, 3, parts);
        Assert.That(split.IsSplit, Is.True);
        var a = await VideoFilesAccess.EncodeAsync(whole, 12.0, null, VideoContainer.WebM, VideoCodec.Vp9, VideoFilesAccess.QIndexFromCrf(20), accelerator);
        var b = await VideoFilesAccess.EncodeAsync(split, 12.0, null, VideoContainer.WebM, VideoCodec.Vp9, VideoFilesAccess.QIndexFromCrf(20), accelerator);
        Assert.That(b, Is.EqualTo(a));
    }

    [Test]
    public async Task An_AV1_MP4_is_an_MP4()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        var bytes = await VideoFilesAccess.EncodeAsync(Frames(3, 128, 64), 24.0, null, VideoContainer.Mp4, VideoCodec.Av1, null, accelerator);
        Assert.That(System.Text.Encoding.ASCII.GetString(bytes, 4, 4), Is.EqualTo("ftyp"));
    }

    [Test]
    public void Save_Video_offers_ComfyUIs_formats_codecs_and_encoding_modes()
    {
        var s = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(SaveVideo).Assembly).GetSchema("SaveVideo")!;
        Assert.That(s.Inputs.Select(i => i.Name), Is.EqualTo(new[] { "video", "filename_prefix", "format", "format.codec", "format.codec.encoding", "format.codec.encoding.crf" }));
        Assert.That(s.FindInput("format")!.Widget!.ResolveOptions(), Is.EqualTo(new[] { "auto", "mp4", "mkv", "webm" }));
        Assert.That(s.FindInput("format.codec")!.Widget!.ResolveOptions(), Is.EqualTo(new[] { "auto", "h264", "av1" }));
        Assert.That(s.FindInput("filename_prefix")!.Widget!.Default, Is.EqualTo("video/ComfyUI"));
        var w = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(SaveVideo).Assembly).GetSchema("SaveWEBM")!;
        Assert.That(w.Inputs.Select(i => i.Name), Is.EqualTo(new[] { "images", "filename_prefix", "codec", "fps", "crf" }));
    }

    [TestCase("auto", 96)]
    [TestCase("av1", 128)]
    public async Task Save_Video_writes_MKV_as_Matroska_named_and_described_as_ComfyUI_does(string codec, int width)
    {
        // Measured with ComfyUI (Save Video, format mkv, codec auto and av1, 3 frames 128x64 at 24 fps): video/probe_mkv_00001_.mkv,
        // metadata {kind video, width 128, height 64, duration 0.125, fps 24.0} with no frame_count (MP4 alone carries it).
        using var ilgpu = ILGPU.Context.Create(b => b.CPU());
        using var acc = ilgpu.CreateCPUAccelerator(0);
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath()), acc);
        var store = new MemoryResultStore();
        var dump = Environment.GetEnvironmentVariable("SPAWNGEN_DUMP_DIR");
        var services = new Services(store, runtime);
        var encoding = new DynamicChoice("re-encode", new Dictionary<string, object?> { ["crf"] = 20.0 });
        var format = new DynamicChoice("mkv", new Dictionary<string, object?> { ["codec"] = new DynamicChoice(codec, new Dictionary<string, object?> { ["encoding"] = encoding }) });

        var (_, ui) = await new SaveVideo().ExecuteAsync(new VideoClip(Frames(3, width, 64), 24.0), NodeCtx(services), services, "video/probe_mkv", format);

        var file = (ResultFile)((object[])ui["images"]!)[0];
        var written = store.Get(file.Type, file.Filename, file.Subfolder);
        Assert.That((file.Filename, file.Subfolder, file.Type), Is.EqualTo(("probe_mkv_00001_.mkv", "video", "output")));
        var m = file.Metadata!;
        Assert.That((m.Kind, m.Width, m.Height, m.Duration, m.Fps, m.FrameCount), Is.EqualTo(("video", width, 64, (double?)0.125, (double?)24.0, (int?)null)));
        Assert.That(System.Text.Encoding.ASCII.GetString(written!).Contains("matroska"), Is.True, "EBML DocType matroska");
        Assert.That(System.Text.Encoding.ASCII.GetString(written!).Contains("webm"), Is.False, "not a WebM DocType");
        if (dump is not null) File.WriteAllBytes(Path.Combine(dump, $"savevideo_{codec}.mkv"), written!);
        // Codecs 1.1.19+ loads AV1 too (key and motion frames), so both codecs load back here
        using var loader = new VideoLoaderGpu(acc);
        var video = await loader.LoadAsync(written!);
        Assert.That((video.Width, video.Height, video.Frames.Count, video.FrameRate), Is.EqualTo((width, 64, 3, 24.0)), codec == "auto" ? "auto at 96x64 is VP9" : "AV1");
    }

    /// <summary>
    /// AV1 from Save Video has motion frames since Codecs 1.1.20 (much smaller files): 24 changing frames in MP4 and MKV load back through
    /// Codecs' loader, every frame close to what went in. SPAWNGEN_DUMP_DIR keeps the files, for a check in other players (ffmpeg, the OS).
    /// </summary>
    [TestCase("mp4")]
    [TestCase("mkv")]
    public async Task Save_Video_AV1_with_motion_frames_loads_back(string container)
    {
        using var ilgpu = ILGPU.Context.Create(b => b.CPU());
        using var acc = ilgpu.CreateCPUAccelerator(0);
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath()), acc);
        var store = new MemoryResultStore();
        var services = new Services(store, runtime);
        var frames = Frames(24, 128, 64);
        var encoding = new DynamicChoice("re-encode", new Dictionary<string, object?> { ["crf"] = 20.0 });
        var format = new DynamicChoice(container, new Dictionary<string, object?> { ["codec"] = new DynamicChoice("av1", new Dictionary<string, object?> { ["encoding"] = encoding }) });

        var (_, ui) = await new SaveVideo().ExecuteAsync(new VideoClip(frames, 24.0), NodeCtx(services), services, "video/motion", format);

        var file = (ResultFile)((object[])ui["images"]!)[0];
        var written = store.Get(file.Type, file.Filename, file.Subfolder)!;
        var dump = Environment.GetEnvironmentVariable("SPAWNGEN_DUMP_DIR");
        if (dump is not null) File.WriteAllBytes(Path.Combine(dump, $"savevideo_av1_motion.{container}"), written);
        using var loader = new VideoLoaderGpu(acc);
        var video = await loader.LoadAsync(written);
        Assert.That((video.Width, video.Height, video.Frames.Count), Is.EqualTo((128, 64, 24)));
        double worst = 0;
        for (int f = 0; f < 24; f++)
        {
            double err = 0;
            for (int i = 0; i < video.Frames[f].Length; i++) err += Math.Abs(video.Frames[f][i] - frames.Data[f * 128 * 64 * 3 + i]);
            worst = Math.Max(worst, err / video.Frames[f].Length);
        }
        Assert.That(worst, Is.LessThan(0.03), $"every frame comes back (worst mean error {worst:F4}; {written.Length} bytes)");
        TestContext.Out.WriteLine($"{container}: {written.Length} bytes for 24 frames 128x64, worst frame mean error {worst:F4}");
    }

    [Test]
    public async Task Save_Video_auto_writes_any_picture_size_as_VP9()
    {
        // 70x50: not a multiple of 8 or 64, so auto picks VP9 and Codecs codes the right-edge and corner partitions (local.18 on).
        using var ilgpu = ILGPU.Context.Create(b => b.CPU());
        using var acc = ilgpu.CreateCPUAccelerator(0);
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath()), acc);
        var store = new MemoryResultStore();
        var services = new Services(store, runtime);
        var frames = Frames(3, 70, 50);
        var encoding = new DynamicChoice("re-encode", new Dictionary<string, object?> { ["crf"] = 4.0 });
        var format = new DynamicChoice("webm", new Dictionary<string, object?> { ["codec"] = new DynamicChoice("auto", new Dictionary<string, object?> { ["encoding"] = encoding }) });

        var (_, ui) = await new SaveVideo().ExecuteAsync(new VideoClip(frames, 24.0), NodeCtx(services), services, "video/odd", format);

        var file = (ResultFile)((object[])ui["images"]!)[0];
        var written = store.Get(file.Type, file.Filename, file.Subfolder);
        Assert.That((file.Filename, file.Metadata!.Width, file.Metadata.Height), Is.EqualTo(("odd_00001_.webm", 70, 50)));
        var video = await new WebMVideoLoaderGpu(acc).LoadAsync(written!);
        Assert.That((video.Width, video.Height, video.Frames.Count), Is.EqualTo((70, 50, 3)));
        double err = 0, rightEdge = 0;
        int edgeCount = 0;
        for (int f = 0; f < 3; f++)
            for (int i = 0; i < video.Frames[f].Length; i++)
            {
                double d = Math.Abs(video.Frames[f][i] - frames.Data[f * 70 * 50 * 3 + i]);
                err += d;
                if ((i / 3) % 70 >= 64) { rightEdge += d; edgeCount++; }
            }
        Assert.That(err / frames.Data.Length, Is.LessThan(0.02), "the frames come back");
        Assert.That(rightEdge / edgeCount, Is.LessThan(0.02), "including the columns right of the last full 64-pixel block");
    }

    sealed class Services(IResultStore store, MlRuntime runtime) : IServiceProvider
    {
        public object? GetService(Type t) => t == typeof(IResultStore) ? store : t == typeof(MlRuntime) ? runtime : null;
    }

    static NodeContext NodeCtx(IServiceProvider services) =>
        (NodeContext)Activator.CreateInstance(typeof(NodeContext), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance, null,
            ["1", "SaveVideo", services, CancellationToken.None, null, new Lazy<string>(() => "{}"), new Dictionary<string, string>(), null, null, 0], null)!;

    static class VideoFilesAccess
    {
        static readonly Type T = typeof(SaveVideo).Assembly.GetType("SpawnGen.Nodes.ML.VideoFiles")!;
        public static int QIndexFromCrf(double crf) => (int)T.GetMethod("QIndexFromCrf")!.Invoke(null, [crf])!;
        public static (int, int) Rational(double fps) => ((int, int))T.GetMethod("Rational")!.Invoke(null, [fps])!;
        public static Task<byte[]> EncodeAsync(ImageBatch frames, double fps, AudioClip? audio, VideoContainer container, VideoCodec codec, int? qindex, ILGPU.Runtime.Accelerator acc) =>
            (Task<byte[]>)T.GetMethod("EncodeAsync")!.Invoke(null, [frames, fps, audio, container, codec, qindex, acc])!;
    }
}
