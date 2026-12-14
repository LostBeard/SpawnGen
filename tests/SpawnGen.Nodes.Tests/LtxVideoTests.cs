using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>The LTX-Video 2B node: its schema, its input checks, and (explicit) a real clip on the GPU.</summary>
public class LtxVideoTests
{
    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    /// <summary>Reports on the caller's thread, so each stage is timed when it happens (Progress posts later).</summary>
    sealed class SyncProgress(Action<SpawnDev.ILGPU.ML.Wan.WanProgress> report) : IProgress<SpawnDev.ILGPU.ML.Wan.WanProgress>
    {
        public void Report(SpawnDev.ILGPU.ML.Wan.WanProgress value) => report(value);
    }

    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(LtxVideo).Assembly);

    [Test]
    public void The_node_takes_a_prompt_and_optional_start_and_end_pictures()
    {
        var schema = Registry().GetSchema("LtxVideo")!;
        Assert.That(schema.DisplayName, Is.EqualTo("LTX-Video 2B (0.9.8 distilled)"));
        Assert.That(schema.Outputs.Select(o => (o.Name, o.Type.Name)), Is.EqualTo(new[] { ("images", "IMAGE"), ("fps", "FLOAT") }));
        Assert.That(schema.FindInput("start_image")!.Required, Is.False);
        Assert.That(schema.FindInput("end_image")!.Required, Is.False);
        Assert.That(schema.FindInput("length")!.Widget!.Default, Is.EqualTo(121L));
        Assert.That(schema.FindInput("precision")!.Widget!.ResolveOptions(), Is.EqualTo(new[] { "q8", "bf16" }));
    }

    [TestCase(700, 480, 121, "multiples of 32")]
    [TestCase(704, 480, 120, "8n+1")]
    public void Sizes_and_lengths_the_model_cannot_make_are_refused(int width, int height, int length, string reason)
    {
        var error = Assert.ThrowsAsync<ArgumentException>(() => new LtxVideo().ExecuteAsync(null!, new Services(), "a cat", width, height, length));
        Assert.That(error!.Message, Does.Contain(reason));
    }

    sealed class Messages : IExecutionObserver
    {
        public readonly List<string> Lines = [];
        public void OnNodeProgress(string nodeId, double value, double max, string? message) { if (message is not null) lock (Lines) Lines.Add(message); }
    }

    /// <summary>
    /// TJ's 2026-12-07 settings, which failed in the browser with a 7.6 GB buffer: 1024x768, 185 frames, upscale (second pass 1344x960), bf16,
    /// into Save Animated WEBP. The library plans the decode from the device's limits (ML 5.8.59: one pass or exact tiles) and returns the clip in
    /// parts when it passes the largest single buffer. Writes ltx_tj_run.txt (the decode plan, the parts, the time) and the WebP under ltx_tj_out.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU with ~12 GB and the LTX-Video bf16 files (~7 GB, downloaded on first use); about 10 minutes.")]
    public async Task TJs_settings_1024x768_185_frames_upscale_bf16_make_a_clip()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_tj_out");
        if (Directory.Exists(outDir)) Directory.Delete(outDir, true);
        Directory.CreateDirectory(outDir);
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
        var g = new PromptGraph();
        g.Add("1", "LtxVideo", ("prompt", "an adult zombie and 3 tired zombies sitting at a kitchen table in a 1950s themed kitchen eating cereal out of cereal bowls"),
            ("width", 1024L), ("height", 768L), ("length", 185L), ("frame_rate", 24.0), ("seed", 42L), ("upscale", true), ("precision", "bf16"));
        g.Add("2", "SaveAnimatedWEBP", ("images", PromptInput.Link("1")), ("fps", 24.0), ("filename_prefix", "ltx_tj"), ("lossless", false),
            ("quality", 90L), ("method", "default"));
        var messages = new Messages();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var run = await executor.ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["2"] }, messages);
        var images = (SpawnGen.Engine.Types.ImageBatch)run.Outputs["2"].Values[0]!;
        var plan = messages.Lines.LastOrDefault(l => l.Contains("decode")) ?? "(no decode line)";
        var report = $"{runtime.Accelerator.Name} ({runtime.Accelerator.AcceleratorType}), largest buffer {runtime.Accelerator.MaxBufferLengthInBytes / (1 << 20)} MiB: "
            + $"{images.Batch} frames {images.Width}x{images.Height}, {(images.IsSplit ? "split" : "one buffer")}, {clock.Elapsed.TotalSeconds:F0} s" + Environment.NewLine + plan;
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_tj_run.txt"), report);
        TestContext.Out.WriteLine(report + Environment.NewLine + outDir);
        Assert.That((images.Batch, images.Width, images.Height), Is.EqualTo((185, 1024, 768)), "185 frames at the size set (ResizeToRequest, ML 5.8.67)");
        Assert.That(Directory.GetFiles(outDir, "ltx_tj_*.webp"), Has.Length.EqualTo(1));
    }

    /// <summary>
    /// The grid detector on TJ's real 2026-12-13 clip (640x448 crops of its frames 0, 100 and 172): a good frame passes, a grid frame and a frame
    /// blending into the grid fail. Measured: good 0.01, grid 0.9, blend ~0.6 at 64 px.
    /// </summary>
    [TestCase("ltx257_frame000.png", false)]
    [TestCase("ltx257_frame100.png", true)]
    [TestCase("ltx257_frame172.png", true)]
    // the same frames resized to 1024x768 first (what ResizeToRequest makes of them, ML 5.8.67): the period is 48.8 px, only the scan sees it
    [TestCase("ltx257_frame000_1024.png", false)]
    [TestCase("ltx257_frame100_1024.png", true)]
    [TestCase("ltx257_frame172_1024.png", true)]
    public void The_grid_detector_tells_TJs_grid_frames_from_good_ones(string file, bool grid)
    {
        var image = PngReader.Decode(File.ReadAllBytes(Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "video_quality", file)));
        double g32 = VideoQuality.GridScore(image.Data, image.Width, image.Height, 32), g64 = VideoQuality.GridScore(image.Data, image.Width, image.Height, 64);
        var (period, scan) = VideoQuality.ScanGridScore(image.Data, image.Width, image.Height);
        TestContext.Out.WriteLine($"{file}: grid32 {g32:F3} grid64 {g64:F3} scan {scan:F3} at {period:F1} px");
        Assert.That(Math.Max(g32, g64) > VideoQuality.GridLimit || scan > VideoQuality.ScanLimit, Is.EqualTo(grid));
        if (file.Contains("_1024")) Assert.That(Math.Max(g32, g64) > VideoQuality.GridLimit, Is.False, "the fixed folds miss a resized grid; the scan must carry it");
    }

    /// <summary>
    /// TJ's 2026-12-13 run, exactly (his prompt, seed, 1024x768, 257 frames, upscale, bf16, Save Animated WEBP quality 90): on the Space (WebGPU,
    /// ML 5.8.66) it saved a clip whose frames 56-168 and 208-256 are a flat latent grid. This checks what the clip SHOWS: every 8th frame of the
    /// saved file is decoded and must not be a grid (VideoQuality). Writes ltx_tj257_run.txt (the per-frame scores) and the WebP under ltx_tj257_out.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU with ~12 GB and the LTX-Video bf16 files (~7 GB, downloaded on first use); about 20 minutes.")]
    public async Task TJs_settings_1024x768_257_frames_upscale_bf16_make_a_clip_without_grid_frames()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_tj257_out");
        if (Directory.Exists(outDir)) Directory.Delete(outDir, true);
        Directory.CreateDirectory(outDir);
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
        var g = new PromptGraph();
        g.Add("1", "LtxVideo", ("prompt", TjsLibraryPrompt), ("width", 1024L), ("height", 768L), ("length", 257L), ("frame_rate", 24.0),
            ("seed", 5257720602220788L), ("start_strength", 1.0), ("end_strength", 1.0), ("upscale", true), ("precision", "bf16"));
        g.Add("2", "SaveAnimatedWEBP", ("images", PromptInput.Link("1")), ("fps", 24.0), ("filename_prefix", "ltx_tj257"), ("lossless", false),
            ("quality", 90L), ("method", "default"));
        var messages = new Messages();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var run = await executor.ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["2"] }, messages);
        var seconds = clock.Elapsed.TotalSeconds;
        var images = (SpawnGen.Engine.Types.ImageBatch)run.Outputs["2"].Values[0]!;
        var file = Directory.GetFiles(outDir, "ltx_tj257_*.webp").Single();
        using var scorer = await SpawnDev.ILGPU.ML.Assets.PromptMatchScorer.CreateAsync(runtime.Accelerator, runtime.ModelSource);
        var scores = await VideoQuality.ScoreWebPAsync(runtime.Accelerator, file, 8, scorer, TjsLibraryPrompt);
        var report = $"{runtime.Accelerator.Name} ({runtime.Accelerator.AcceleratorType}): {images.Batch} frames {images.Width}x{images.Height}, {seconds:F0} s"
            + Environment.NewLine + string.Join(Environment.NewLine, messages.Lines.Where(l => l.Contains("decode") || l.Contains("[Ltx")))
            + Environment.NewLine + string.Join(Environment.NewLine, scores) + Environment.NewLine + file;
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_tj257_run.txt"), report);
        TestContext.Out.WriteLine(report);
        Assert.That((images.Batch, images.Width, images.Height), Is.EqualTo((257, 1024, 768)), "257 frames at the size set (TJ 2026-12-13: it came out 1344x960)");
        Assert.That(scores.Where(s => s.IsBad).Select(s => s.Frame), Is.Empty, "frames showing the latent grid or not matching the prompt");
    }

    /// <summary>
    /// The prompt-match check's calibration (TJ 2026-12-13: "a picture, but the wrong one" must fail too): SpawnDev.ILGPU.ML's
    /// PromptMatchScorer (CLIP ViT-B/32 cosine) on TJ's real frames (good 000, grid 100, blend 172) against his prompt and unrelated captions.
    /// Writes prompt_match_calibration.txt; asserts only what calibration must show: the good frame matches its prompt best, the grid frame does not.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT and a GPU; downloads CLIP ViT-B/32 (~600 MB) on first use.")]
    public async Task Prompt_match_tells_TJs_good_frame_from_his_grid_frame()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        using var scorer = await SpawnDev.ILGPU.ML.Assets.PromptMatchScorer.CreateAsync(runtime.Accelerator, runtime.ModelSource);
        string[] captions = [TjsLibraryPrompt, "a grid of brown squares", "a blurry abstract pattern", "a city street at night", "a bowl of fruit on a table", "a photo of a dog"];
        var report = new System.Text.StringBuilder();
        var best = new Dictionary<string, int>();
        foreach (var file in new[] { "ltx257_frame000.png", "ltx257_frame100.png", "ltx257_frame172.png", "ltx257_frame000_1024.png", "ltx257_frame100_1024.png" })
        {
            var image = PngReader.Decode(File.ReadAllBytes(Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "video_quality", file)));
            var rgba = new byte[image.Width * image.Height * 4];
            for (int i = 0; i < image.Width * image.Height; i++)
                for (int c = 0; c < 4; c++) rgba[i * 4 + c] = c == 3 ? (byte)255 : (byte)Math.Clamp((int)(image.Data[i * 3 + c] * 255 + 0.5f), 0, 255);
            var scores = new float[captions.Length];
            for (int k = 0; k < captions.Length; k++) scores[k] = await scorer.ScoreAsync(rgba, image.Width, image.Height, captions[k]);
            best[file] = Array.IndexOf(scores, scores.Max());
            report.AppendLine($"{file}: prompt {scores[0]:F3} | " + string.Join(" | ", captions.Skip(1).Select((c, k) => $"{c} {scores[k + 1]:F3}")) + $" -> best: {captions[best[file]][..Math.Min(40, captions[best[file]].Length)]}");
        }
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "prompt_match_calibration.txt"), report.ToString());
        TestContext.Out.WriteLine(report);
        Assert.That(best["ltx257_frame000.png"], Is.EqualTo(0), "the good frame matches its own prompt best");
        Assert.That(best["ltx257_frame100.png"], Is.Not.EqualTo(0), "the grid frame does not match the prompt best");
    }

    /// <summary>
    /// The clip check end to end on saved clips (env PROMPT_MATCH_CLIPS = file paths separated by ';', each optionally followed by '|bad' when
    /// it must fail): every 8th frame is grid-scored and every 4th of those matched against TJ's prompt. Red-check 2026-12-14: TJ's grid clip
    /// must fail (grid and off-prompt), the fixed WebGPU clip and the CUDA clip must pass.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU, CLIP ViT-B/32 and PROMPT_MATCH_CLIPS (saved clips of TJ's library prompt).")]
    public async Task Saved_clips_pass_or_fail_the_clip_check_as_labelled()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        var clips = Environment.GetEnvironmentVariable("PROMPT_MATCH_CLIPS");
        if (string.IsNullOrEmpty(root) || string.IsNullOrEmpty(clips)) Assert.Ignore("SPAWNGEN_MODELS_ROOT or PROMPT_MATCH_CLIPS is not set.");
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        using var scorer = await SpawnDev.ILGPU.ML.Assets.PromptMatchScorer.CreateAsync(runtime.Accelerator, runtime.ModelSource);
        var report = new System.Text.StringBuilder(); var wrong = new List<string>();
        foreach (var item in clips!.Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            var parts = item.Split('|'); bool mustFail = parts.Length > 1 && parts[1] == "bad";
            var scores = await VideoQuality.ScoreWebPAsync(runtime.Accelerator, parts[0], 8, scorer, TjsLibraryPrompt);
            int grid = scores.Count(s => s.IsGrid), off = scores.Count(s => s.Match is { Matches: false }), matched = scores.Count(s => s.Match is not null);
            bool failed = scores.Any(s => s.IsBad);
            report.AppendLine($"{parts[0]} ({(mustFail ? "must fail" : "must pass")}): {(failed ? "FAILS" : "passes")}: {grid}/{scores.Count} grid, {off}/{matched} off-prompt");
            foreach (var s in scores.Where(s => s.Match is not null)) report.AppendLine("  " + s);
            if (failed != mustFail) wrong.Add(parts[0]);
        }
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "clip_check_redcheck.txt"), report.ToString());
        TestContext.Out.WriteLine(report);
        Assert.That(wrong, Is.Empty, "clips the check judged against their label");
    }

    /// <summary>
    /// Codecs 1.1.16's one-pass WebPDecoderGpu.DecodeFramesAsync (used by VideoQuality.ScoreWebPAsync) gives the same canvas, byte for byte,
    /// as DecodeFrameAsync (which re-composites from frame 0 for each frame) at every 8th frame of real clips (env CLIP_CHECK_FILES, ';'
    /// separated), and how much faster it is. Writes decode_frames_check.txt.
    /// </summary>
    [Test, Explicit("Needs a GPU and CLIP_CHECK_FILES (saved animated WebPs).")]
    public async Task One_pass_frame_decode_matches_per_frame_decode_on_real_clips()
    {
        var files = Environment.GetEnvironmentVariable("CLIP_CHECK_FILES");
        if (string.IsNullOrEmpty(files)) Assert.Ignore("CLIP_CHECK_FILES is not set.");
        using var runtime = new MlRuntime(new DesktopModelSource(Path.GetTempPath(), MlRuntime.RepoFolders));
        using var decoder = new SpawnDev.Codecs.Images.WebP.WebPDecoderGpu(runtime.Accelerator);
        var report = new System.Text.StringBuilder(); int mismatches = 0;
        foreach (var path in files!.Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            var file = await File.ReadAllBytesAsync(path);
            int frames = (await decoder.ReadFramesAsync(file)).Length;
            var picks = new HashSet<int>(Enumerable.Range(0, frames).Where(f => f % 8 == 0 || f == frames - 1));
            var onePass = new Dictionary<int, byte[]>();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            await decoder.DecodeFramesAsync(file, (info, image) => { onePass[info.Index] = image.Pixels; return Task.CompletedTask; }, picks.Contains);
            double oneSeconds = clock.Elapsed.TotalSeconds;
            clock.Restart();
            int bad = 0;
            foreach (var f in picks.Order())
            {
                var single = await decoder.DecodeFrameAsync(file, f);
                if (!onePass.TryGetValue(f, out var px) || !px.AsSpan().SequenceEqual(single.Pixels)) bad++;
            }
            double perFrameSeconds = clock.Elapsed.TotalSeconds;
            mismatches += bad;
            report.AppendLine($"{Path.GetFileName(path)}: {frames} frames, {picks.Count} compared, {onePass.Count} delivered, {bad} differ; one pass {oneSeconds:F1} s vs per frame {perFrameSeconds:F1} s");
        }
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "decode_frames_check.txt"), report.ToString());
        TestContext.Out.WriteLine(report);
        Assert.That(mismatches, Is.Zero, "frames where the one-pass canvas differs from DecodeFrameAsync's");
    }

    const string TjsLibraryPrompt ="A whimsical, brightly lit storybook library rendered in a lush 3D animated film style. Diverse woodland animals dressed "
        + "in miniature vintage clothing sit on oversized cushions and wooden stools reading glowing picture books. A bespectacled badger flips a page as a "
        + "tiny mouse perched on a teacup points at the text, and an owl on a high chandelier watches from above. Warm lantern light mixes with soft window "
        + "light. Smooth, gentle panning shot from left to right, vibrant colors, soft shadows, expressive character animations, and rich atmospheric depth.";

    /// <summary>A short clip through a real prompt (LTX-Video -> Save Animated WEBP); look at the saved file. Writes ltx_run.txt (timings).</summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT (the models folder), a GPU and the LTX-Video files (~8 GB, downloaded on first use).")]
    public async Task A_clip_is_made_on_the_GPU()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_out");
        if (Directory.Exists(outDir)) Directory.Delete(outDir, true); // an earlier run's frames would be counted (100 for 50, 2026-11-20)
        Directory.CreateDirectory(outDir);
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
        var g = new PromptGraph();
        g.Add("1", "LtxVideo", ("prompt", "A red apple slowly rotates on a wooden table, soft morning light, the camera stays still"),
            ("width", 512L), ("height", 352L), ("length", 25L), ("frame_rate", 24.0), ("seed", 42L), ("upscale", false), ("precision", "q8"));
        g.Add("2", "SaveAnimatedWEBP", ("images", PromptInput.Link("1")), ("fps", 24.0), ("filename_prefix", "ltx"), ("lossless", true),
            ("quality", 80L), ("method", "default"));
        g.Add("3", "SaveImage", ("images", PromptInput.Link("1")), ("filename_prefix", "ltx_frame"));
        var clock = System.Diagnostics.Stopwatch.StartNew();
        await executor.ExecuteAsync(g);
        var cold = clock.Elapsed.TotalSeconds;
        g.Add("1", "LtxVideo", ("prompt", "A red apple slowly rotates on a wooden table, soft morning light, the camera stays still"),
            ("width", 512L), ("height", 352L), ("length", 25L), ("frame_rate", 24.0), ("seed", 43L), ("upscale", false), ("precision", "q8"));
        clock.Restart();
        await executor.ExecuteAsync(g);
        var warm = clock.Elapsed.TotalSeconds;
        var report = $"device {runtime.Accelerator.Name} ({runtime.Accelerator.AcceleratorType}); 512x352, 25 frames, q8: cold {cold:F1} s, warm (another seed) {warm:F1} s";
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_run.txt"), report);
        TestContext.Out.WriteLine(report + "\n" + outDir);
        Assert.That(Directory.GetFiles(outDir, "ltx_*.webp"), Is.Not.Empty);
        Assert.That(Directory.GetFiles(outDir, "ltx_frame_*.png"), Has.Length.EqualTo(50), "25 frames, two runs");
    }

    /// <summary>
    /// Picture to video (the Studio's "Picture to video" example): the example picture as the start frame at strength 1 must come back as the
    /// clip's first frame (centre-cropped to the output), portrait and landscape. Writes ltx_i2v.txt (the mean absolute difference per size)
    /// and the frames under ltx_i2v_out. Found 2026-11-19: the example's clip did not start from the picture.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU and the LTX-Video files (~8 GB, downloaded on first use).")]
    [TestCase(352, 512)]
    [TestCase(512, 352)]
    public async Task Picture_to_video_starts_from_the_picture(int width, int height)
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        var repo = new DirectoryInfo(AppContext.BaseDirectory);
        while (repo is not null && !File.Exists(Path.Combine(repo.FullName, "SpawnGen.slnx"))) repo = repo.Parent;
        var pictureBytes = File.ReadAllBytes(Path.Combine(repo!.FullName, "src", "SpawnGen.Studio", "wwwroot", "examples", "example.png"));
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_i2v_out", $"{width}x{height}");
        if (Directory.Exists(outDir)) Directory.Delete(outDir, true); // only this run's frames
        Directory.CreateDirectory(outDir);
        var inputs = new MemoryInputStore();
        await inputs.SaveAsync("example.png", pictureBytes);
        var previous = InputFiles.Store;
        InputFiles.Store = inputs;
        try
        {
            using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
            var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
            var g = new PromptGraph();
            g.Add("1", "LoadImage", ("image", "example.png"));
            g.Add("2", "LtxVideo", ("prompt", "The woman in the red coat smiles and waves at the camera, plain light grey studio background, steady camera"),
                ("width", (long)width), ("height", (long)height), ("length", 9L), ("frame_rate", 24.0), ("seed", 42L), ("start_image", PromptInput.Link("1")),
                ("start_strength", 1.0), ("upscale", false), ("precision", "q8"));
            g.Add("3", "SaveImage", ("images", PromptInput.Link("2")), ("filename_prefix", "frame"));
            await executor.ExecuteAsync(g);
        }
        finally { InputFiles.Store = previous; }

        var first = ImageDecoder.Decode(File.ReadAllBytes(Directory.GetFiles(outDir, "frame_*.png").Order().First()));
        var picture = ImageDecoder.Decode(pictureBytes);
        // The picture scaled to cover the output, centre-cropped (what LtxCondition.Image documents), sampled at each output pixel's centre.
        double scale = Math.Max(width / (double)picture.Width, height / (double)picture.Height);
        double ox = (picture.Width * scale - width) / 2, oy = (picture.Height * scale - height) / 2, diff = 0;
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int sx = Math.Clamp((int)((x + 0.5 + ox) / scale), 0, picture.Width - 1), sy = Math.Clamp((int)((y + 0.5 + oy) / scale), 0, picture.Height - 1);
                for (int c = 0; c < 3; c++)
                    diff += Math.Abs(first.Data[(y * width + x) * 3 + c] - picture.Data[(sy * picture.Width + sx) * 3 + c]);
            }
        diff /= width * height * 3;
        var line = $"{width}x{height}: first frame vs the start picture, mean |difference| {diff:F4}";
        File.AppendAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_i2v.txt"), line + Environment.NewLine);
        TestContext.Out.WriteLine(line + Environment.NewLine + outDir);
        Assert.That(diff, Is.LessThan(0.08), "the clip starts from the picture (an unrelated frame differs by about 0.2 or more)");
    }

    /// <summary>Per-stage timing of the library's LTX pipeline on this device, twice in one process (the second without downloads or first compiles). Writes ltx_stages.txt.</summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU and the LTX-Video files (~8 GB, downloaded on first use).")]
    public async Task Stage_timing_at_512x352()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var paths = SpawnDev.ILGPU.ML.Ltx.LtxPaths.InRepo(SpawnDev.ILGPU.ML.Ltx.LtxPaths.DitFile("q8"));
        using var pipeline = new SpawnDev.ILGPU.ML.Ltx.LtxPipeline(runtime.Accelerator, runtime.ModelSource, SpawnDev.ILGPU.ML.Ltx.LtxPipeline.DefaultRepo, paths);
        var report = new System.Text.StringBuilder();
        report.AppendLine($"device: {runtime.Accelerator.Name} ({runtime.Accelerator.AcceleratorType})");
        for (int run = 1; run <= 2; run++)
        {
            report.AppendLine($"run {run}: 512x352, 25 frames, q8 DiT + q8 T5, 7-step distilled, no upscale, seed {41 + run}");
            var clock = System.Diagnostics.Stopwatch.StartNew();
            double last = 0;
            var progress = new SyncProgress(p =>
            {
                double now = clock.Elapsed.TotalSeconds;
                report.AppendLine($"  {now,8:F1} s (+{now - last,7:F1})  {p.Stage} {p.Fraction:F3} {p.Message}");
                last = now;
            });
            var video = await pipeline.GenerateAsync(new SpawnDev.ILGPU.ML.Ltx.LtxRequest
            {
                Prompt = "A red apple slowly rotates on a wooden table, soft morning light, the camera stays still",
                Width = 512, Height = 352, Frames = 25, Seed = 41 + run, RgbaFrames = true,
            }, progress);
            report.AppendLine($"  total {clock.Elapsed.TotalSeconds:F1} s, {video.Frames} frames");
        }
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "ltx_stages.txt"), report.ToString());
        TestContext.Out.WriteLine(report.ToString());
    }
}
