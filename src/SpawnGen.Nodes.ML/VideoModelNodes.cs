using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.ILGPU.ML.Wan;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// Wan 2.2 TI2V 5B (Alibaba, Apache-2.0) from the library's 8-bit export: a video from a prompt, or from a start picture and a prompt. One node for
/// the whole model, like FLUX.2 Klein: the library runs its text encoder (UMT5-XXL), flow transformer and video VAE in turn. Gives the frames (an
/// image batch, for Create Video / Save Animated WEBP) and the model's frame rate (24). The defaults are ComfyUI's Wan 2.2 5B template's
/// (1280x704, 121 frames, 20 steps, cfg 5, shift 8, UniPC); sides are multiples of 32 and the length is 4n+1 frames. Below its 1280x704 training
/// size the model degrades (checked against the official implementation at 640x352). "5B Turbo" is the distilled transformer: 4 steps, cfg 1,
/// few_step. Tiled decode keeps 720p within an 8 GB card.
/// </summary>
[Node(Category = "video", DisplayName = "Wan 2.2 Video (TI2V 5B)", OutputNames = ["images", "fps"])]
public sealed class Wan22Video
{
    /// <summary>Wan 2.2 5B makes 24 frames a second.</summary>
    public const double FrameRate = 24.0;

    public static string[] Samplers() => ["uni_pc", "few_step"];
    public static string[] Models() => ["5B", "5B Turbo"];

    sealed class Loaded(Wan22Pipeline pipeline) : IDisposable
    {
        public Wan22Pipeline Pipeline { get; } = pipeline;
        public void Dispose() { }
    }

    public async Task<(ImageBatch Images, double Fps)> ExecuteAsync(NodeContext context, IServiceProvider services,
        [Input(Multiline = true)] string prompt = "",
        [Input(Multiline = true, Tooltip = "The default is the Wan authors' own list, in Chinese, as the model was trained with it. In English: oversaturated colors, overexposed, static, blurry details, subtitles, style, artwork, painting, frame, still, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, malformed limbs, fused fingers, motionless frame, cluttered background, three legs, many people in the background, walking backwards. Typing that English list in its place made the video much worse (measured 2026-11-19); a short English negative works.")] string negativePrompt = Wan22Pipeline.DefaultNegativePrompt,
        [Input(Min = 32, Max = 2048, Step = 32, Tooltip = "Wan 2.2 5B was trained at 1280x704 and 704x1280; well below that it degrades (posterised, over-saturated: the reference does too).")] int width = 1280,
        [Input(Min = 32, Max = 2048, Step = 32, Tooltip = "Wan 2.2 5B was trained at 1280x704 and 704x1280; well below that it degrades (posterised, over-saturated: the reference does too).")] int height = 704,
        [Input(Min = 1, Max = 481, Step = 4, Tooltip = "Frames (4n+1). Wan 2.2 5B was trained on 121-frame clips; very short clips are fragile: at 9 frames (3 latent frames) many seeds come out speckled, the official implementation included (Tuvok, RTX 4070, 2026-11-19), while 33 frames is clean. Use 33 or more.")] int length = 121,
        [Input(Min = 1, Max = 100)] int steps = 20,
        [Input(Min = 0.0, Max = 30.0, Step = 0.1)] double cfg = 5.0,
        [Input(Min = 0.0, Max = 100.0, Step = 0.01)] double shift = 8.0,
        long seed = 0,
        [Input(OptionsProvider = nameof(Samplers))] string sampler = "uni_pc",
        ImageBatch? startImage = null,
        [Input(OptionsProvider = nameof(Models), Tooltip = "5B: the model as released (20-50 steps, cfg 5). 5B Turbo: the distilled transformer, 4 steps with cfg 1 and the few_step sampler, far faster.")] string model = "5B",
        [Input(Tooltip = "Decode the video in tiles: much less GPU memory, nearly the same pictures, but slower (measured about 5x on an RX 590). Leave it off unless the decode runs out of memory.")] bool tiledDecode = false)
    {
        if (string.IsNullOrWhiteSpace(prompt)) throw new ArgumentException("The prompt is empty.", nameof(prompt));
        if (width % 32 != 0 || height % 32 != 0) throw new ArgumentException($"Wan 2.2 needs sides that are multiples of 32, got {width}x{height}.");
        if ((length - 1) % 4 != 0) throw new ArgumentException($"Wan 2.2 makes 4n+1 frames (1, 5, 9 ... 121), got {length}.");
        var runtime = await GpuHelpers.RuntimeAsync(services);
        var dit = Wan22Paths.DitFile(model == "5B Turbo" ? "turbo_q8" : "q8");
        var loaded = await runtime.GetOrLoadPipelineAsync($"wan22:{Wan22Pipeline.DefaultRepo}:{dit}", () => Task.FromResult(new Loaded(
            new Wan22Pipeline(runtime.Accelerator, runtime.ModelSource, Wan22Pipeline.DefaultRepo, Wan22Paths.InRepo(dit)))));

        var rgb = startImage is null ? null : VideoFrames.Rgb(startImage);
        var request = new WanRequest
        {
            Prompt = prompt, NegativePrompt = negativePrompt, Width = width, Height = height, Frames = length, Steps = steps,
            GuidanceScale = cfg, Shift = shift, Seed = seed, Sampler = sampler == "few_step" ? WanSampler.FewStep : WanSampler.UniPC, DeviceFrames = true, TiledDecode = tiledDecode,
            ImageRgb = rgb, ImageWidth = startImage?.Width ?? 0, ImageHeight = startImage?.Height ?? 0,
        };
        var progress = new Progress<WanProgress>(p =>
        {
            context.Progress(p.Fraction, 1, $"Wan 2.2: {p.Stage}{(string.IsNullOrEmpty(p.Message) ? "" : " " + p.Message)}");
        });
        var video = await loaded.Pipeline.GenerateAsync(request, progress, context.CancellationToken);
        return (VideoFrames.Images(video), FrameRate);
    }
}

/// <summary>Between the library's video results and SpawnGen's IMAGE batches.</summary>
/// <summary>Disposes a list of buffers (a node's temporaries that must outlive an awaited pipeline run).</summary>
sealed class DisposeAll(List<IDisposable> items) : IDisposable
{
    public void Dispose() { foreach (var i in items) i.Dispose(); items.Clear(); }
}

static class VideoFrames
{
    /// <summary>The nodes that read a packed RGBA IMAGE as it is (its bytes are what they save); any other node needs the float values.</summary>
    static readonly HashSet<string> PackedReaders = ["SaveAnimatedWEBP", "SaveImage", "PreviewImage"];

    /// <summary>
    /// Whether every node in the prompt that takes this node's first output (its frames) is a saver that reads packed RGBA8 as it is, and
    /// there is at least one. Unknown prompt text answers false (float frames, always right).
    /// </summary>
    public static bool OnlySaversRead(NodeContext context)
    {
        try
        {
            using var prompt = System.Text.Json.JsonDocument.Parse(context.PromptJson);
            int readers = 0;
            foreach (var node in prompt.RootElement.EnumerateObject())
            {
                if (!node.Value.TryGetProperty("inputs", out var inputs) || inputs.ValueKind != System.Text.Json.JsonValueKind.Object) continue;
                foreach (var input in inputs.EnumerateObject())
                {
                    var v = input.Value;
                    if (v.ValueKind != System.Text.Json.JsonValueKind.Array || v.GetArrayLength() != 2) continue;
                    var from = v[0].ValueKind == System.Text.Json.JsonValueKind.String ? v[0].GetString() : v[0].ToString();
                    if (from != context.NodeId || v[1].ValueKind != System.Text.Json.JsonValueKind.Number || v[1].GetInt32() != 0) continue;
                    var type = node.Value.TryGetProperty("class_type", out var t) ? t.GetString() : null;
                    if (type is null || !PackedReaders.Contains(type)) return false;
                    readers++;
                }
            }
            return readers > 0;
        }
        catch (System.Text.Json.JsonException) { return false; }
    }

    /// <summary>A picture of a batch as packed 8-bit RGB (how the library's pipelines take a start picture).</summary>
    public static byte[] Rgb(ImageBatch image, int index = 0)
    {
        var packed = Rgba.Pack(image, index);
        var rgb = new byte[packed.Length * 3];
        for (int i = 0; i < packed.Length; i++) { rgb[i * 3] = (byte)packed[i]; rgb[i * 3 + 1] = (byte)(packed[i] >> 8); rgb[i * 3 + 2] = (byte)(packed[i] >> 16); }
        return rgb;
    }

    /// <summary>
    /// A generated clip's frames as an IMAGE batch on the GPU (AGENTS.md rule 4): the pipeline was asked for DeviceFrames, ComfyUI's
    /// clamp((x + 1) / 2, 0, 1) in NHWC [F, H, W, 3], so nothing comes to the host and the values are ComfyUI's floats (the old path rebuilt
    /// them from 8-bit RGBA / 255). The IMAGE takes the buffer over (TakeDeviceFrames) and the video is disposed.
    /// </summary>
    public static ImageBatch Images(WanVideo video)
    {
        using (video)
        {
            // packed RGBA8 frames (LTX's DeviceRgbaFrames): the IMAGE takes the parts over; savers read them as they are
            if (video.DeviceRgbaParts is { Count: > 0 })
                return ImageBatch.FromDeviceRgbaParts(video.Height, video.Width, video.TakeDeviceRgbaParts()!);
            // a clip larger than one GPU buffer comes in parts of whole frames (ML 5.8.59: DeviceFrameParts; 2026-12-07, TJ's 1344x960 x 185)
            if (video.DeviceFrameParts is { Count: > 1 })
                return ImageBatch.FromDeviceParts(video.Height, video.Width, 3, video.TakeDeviceFrameParts()!);
            return ImageBatch.FromDevice(video.Frames, video.Height, video.Width, 3,
                video.TakeDeviceFrames() ?? throw new InvalidOperationException("The pipeline returned no device frames (DeviceFrames was not set)."));
        }
    }

    /// <summary>
    /// The first picture of <paramref name="image"/> on the device as the library's LTX condition input, [1, H, W, 3] floats in 0..1 (ML 5.8.59:
    /// LtxCondition.Device; nothing crosses to the host). An RGBA or grey picture becomes RGB in a kernel into a buffer the caller disposes after
    /// the pipeline has run (<paramref name="owned"/>).
    /// </summary>
    public static async Task<LtxCondition> LtxConditionAsync(ImageBatch image, Accelerator accelerator, int frameIndex, float strength, int compression, List<IDisposable> owned)
    {
        var parts = await image.DevicePartsAsync(accelerator);
        long pixels = (long)image.Width * image.Height;
        var first = parts[0].View.SubView(0, pixels * image.Channels);
        if (image.Channels != 3)
        {
            var rgb = accelerator.Allocate1D<float>(pixels * 3);
            owned.Add(rgb);
            ImageKernels.ToRgb(accelerator, first, image.Channels, rgb.View);
            first = rgb.View;
        }
        return new LtxCondition { Images01 = first, Width = image.Width, Height = image.Height, Frames = 1, FrameIndex = frameIndex, Strength = strength, Compression = compression };
    }
}

/// <summary>
/// LTX-Video 2B 0.9.8 distilled (Lightricks, LTXV Open Weights License) from the library's export: a video from a prompt, from a start picture and a
/// prompt, or between a start and an end picture (keyframes). One node for the whole model, like Wan 2.2: the library runs its T5-XXL text encoder,
/// the 7-step distilled transformer (guidance 1, so no negative prompt) and the video VAE in turn. Sides are multiples of 32 and the length is 8n+1
/// frames; 704x480 is the model's native size. "upscale" runs the 0.9.8 two-pass recipe: a first pass at 2/3 of the size, the x2 latent upscaler
/// and a short second pass, then (as the official script) the frames are resized to the size asked for (ML 5.8.67 LtxRequest.ResizeToRequest;
/// before it, 1024x768 came out 1344x960: TJ 2026-12-13). Gives the frames and the frame rate.
/// </summary>
[Node(Category = "video", DisplayName = "LTX-Video 2B (0.9.8 distilled)", OutputNames = ["images", "fps"])]
public sealed class LtxVideo
{
    public static string[] Precisions() => ["q8", "bf16"];

    sealed class Loaded(LtxPipeline pipeline) : IDisposable
    {
        public LtxPipeline Pipeline { get; } = pipeline;
        public void Dispose() => Pipeline.Dispose();
    }

    public async Task<(ImageBatch Images, double Fps)> ExecuteAsync(NodeContext context, IServiceProvider services,
        [Input(Multiline = true)] string prompt = "",
        [Input(Min = 32, Max = 2048, Step = 32, Tooltip = "704x480 is the model's native size.")] int width = 704,
        [Input(Min = 32, Max = 2048, Step = 32, Tooltip = "704x480 is the model's native size.")] int height = 480,
        [Input(Min = 1, Max = 257, Step = 8, Tooltip = "8n+1 frames: 121 is five seconds at 24 fps.")] int length = 121,
        [Input(Min = 1.0, Max = 60.0, Step = 1.0, Tooltip = "The rate the clip plays at; the model was trained on 24 to 30.")] double frameRate = 24.0,
        long seed = 42,
        [Input(Tooltip = "Optional: the first frame (image to video).")] ImageBatch? startImage = null,
        [Input(Min = 0.0, Max = 1.0, Step = 0.01, Tooltip = "How firmly the video keeps the start picture (1: exactly).")] double startStrength = 1.0,
        [Input(Tooltip = "Optional: the last frame (a keyframe the video moves towards).")] ImageBatch? endImage = null,
        [Input(Min = 0.0, Max = 1.0, Step = 0.01)] double endStrength = 1.0,
        [Input(Tooltip = "The 0.9.8 two-pass recipe: a first pass at 2/3 of the size, the x2 latent upscaler, a short second pass. Sharper; the clip comes out at the width and height set here.")] bool upscale = false,
        [Input(OptionsProvider = nameof(Precisions), Tooltip = "The transformer's weights: q8 (2.0 GB, fits an 8 GB card) or bf16 (3.6 GB).")] string precision = "q8",
        [Input(Min = 0, Max = 99, Tooltip = "How much the start and end pictures are roughened first, like a frame of compressed video: the model learned from such video, and a flawless picture hardly moves. 50 as Lightricks' own code does it, 0 leaves them as they are.")] int pictureCompression = 50)
    {
        if (string.IsNullOrWhiteSpace(prompt)) throw new ArgumentException("The prompt is empty.", nameof(prompt));
        if (width % 32 != 0 || height % 32 != 0) throw new ArgumentException($"LTX-Video needs sides that are multiples of 32, got {width}x{height}.");
        if ((length - 1) % 8 != 0) throw new ArgumentException($"LTX-Video makes 8n+1 frames (1, 9, 17 ... 121), got {length}.");
        var runtime = await GpuHelpers.RuntimeAsync(services);
        var paths = LtxPaths.InRepo(LtxPaths.DitFile(precision == "bf16" ? "bf16" : "q8"));
        var loaded = await runtime.GetOrLoadPipelineAsync($"ltx:{LtxPipeline.DefaultRepo}:{paths.Dit}", () => Task.FromResult(new Loaded(
            new LtxPipeline(runtime.Accelerator, runtime.ModelSource, LtxPipeline.DefaultRepo, paths))));

        // the start / end pictures stay on the device (ML 5.8.59 resizes and crops them there); RGB copies made for them live until the run ends
        var conditions = new List<LtxCondition>();
        var owned = new List<IDisposable>();
        using var release = new DisposeAll(owned);
        if (startImage is not null)
            conditions.Add(await VideoFrames.LtxConditionAsync(startImage, runtime.Accelerator, 0, (float)startStrength, pictureCompression, owned));
        if (endImage is not null)
            conditions.Add(await VideoFrames.LtxConditionAsync(endImage, runtime.Accelerator, length - 1, (float)endStrength, pictureCompression, owned));
        var request = new LtxRequest
        {
            Prompt = prompt, Width = width, Height = height, Frames = length, FrameRate = (float)frameRate, Seed = seed, Upscale = upscale, DeviceFrames = true,
            Conditions = conditions.Count > 0 ? conditions : null,
            // packed RGBA8 frames on the device when every node that reads the frames saves them as they are: a quarter of the float frames'
            // memory, so a big clip's decode plans far fewer tiles (Tuvok 2026-12-10: 1344x960 x 257 from 3,080 tiles to 108). Truncate01 is
            // ComfyUI's bytes exactly (trunc(255 * clamp((v + 1) / 2, 0, 1)), what the savers make of the float frames). Any other reader keeps
            // the float frames' full precision. ?ltxrgba=0 / 1 forces either way.
            DeviceRgbaFrames = MlDiagnostics.LtxRgba ?? VideoFrames.OnlySaversRead(context),
            RgbaRounding = RgbaRounding.Truncate01,
        };
        loaded.Pipeline.LatentFrameStats = MlDiagnostics.LtxStats || Environment.GetEnvironmentVariable("LTX_FRAME_STATS") == "1";
        if (MlDiagnostics.DeviceBudgetBytes is long budget)
        {
            runtime.Accelerator.DeviceMemoryBudgetBytes = budget;
            Console.WriteLine($"[ltx] DeviceMemoryBudgetBytes = {budget / 1048576} MiB");
        }
        string? lastStage = null;
        MlDiagnostics.TimestampCollector? decodeTimes = null;
        var progress = new StampedProgress(p =>
        {
            // ?nodetimes=1 (MlDiagnostics.StageLog): each new stage is printed with the wall clock AT the report, so a stage that holds the
            // page's thread is visible by its start time even though the line reaches the console after the block (TJ 2026-12-10: a 156 s
            // main-thread block inside this node at 1024x768 x 257, upscale, bf16)
            if (MlDiagnostics.StageLog && p.Stage != lastStage)
            {
                lastStage = p.Stage;
                Console.WriteLine($"[ltx] {DateTime.Now:HH:mm:ss.fff} {p.Stage} ({p.Fraction:P0})");
                // the decode plan depends on the memory the device reports at this moment (Tuvok 2026-12-10: 24 tiles at a 6 GiB budget, 5148
                // at 4 GiB for 1024x768 x 257)
                if (p.Stage == "decode") Console.WriteLine($"[ltx] decode start memory: {MlDiagnostics.MemoryReport(runtime.Accelerator)}");
                if (p.Stage == "decode" && MlDiagnostics.DecodeTimestamps && decodeTimes is null)
                    decodeTimes = MlDiagnostics.TimestampCollector.Start(runtime.Accelerator, $"LTX decode {width}x{height} x {length}");
            }
            if (MlDiagnostics.StageLog && p.Stage == "decode" && p.Message?.Contains("plan", StringComparison.OrdinalIgnoreCase) == true)
                Console.WriteLine($"[ltx] {DateTime.Now:HH:mm:ss.fff} decode: {p.Message}");
            context.Progress(p.Fraction, 1, $"LTX-Video: {p.Stage}{(string.IsNullOrEmpty(p.Message) ? "" : " " + p.Message)}");
        });
        var video = await loaded.Pipeline.GenerateAsync(request, progress, context.CancellationToken);
        if (MlDiagnostics.StageLog) Console.WriteLine($"[ltx] {DateTime.Now:HH:mm:ss.fff} pipeline returned");
        if (decodeTimes is not null) await decodeTimes.StopAsync();
        await runtime.Accelerator.SynchronizeAsync();   // the condition copies are disposed on return: nothing queued may still read them
        if (MlDiagnostics.StageLog) Console.WriteLine($"[ltx] {DateTime.Now:HH:mm:ss.fff} synchronized");
        var images = VideoFrames.Images(video);
        if (MlDiagnostics.StageLog) Console.WriteLine($"[ltx] {DateTime.Now:HH:mm:ss.fff} frames handed on");
        return (images, frameRate);
    }
}

/// <summary>
/// An IProgress that runs its handler at the report (Progress&lt;T&gt; posts it to the synchronization context, which on the browser's one
/// thread runs only once the thread is free: a report made during a long block would arrive after it, with the wrong time).
/// </summary>
sealed class StampedProgress(Action<WanProgress> handler) : IProgress<WanProgress>
{
    public void Report(WanProgress value) => handler(value);
}
