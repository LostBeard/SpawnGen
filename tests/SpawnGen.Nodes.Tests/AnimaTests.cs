using ILGPU;
using ILGPU.Runtime;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// ComfyUI's Anima preview template graph (image_anima_preview) against ComfyUI (CPU float32, 2026-11-27, run 1: Fixtures/anima, made by
/// queue_run1.py there): the model's schedule, the Qwen3 + T5 conditioning, two model calls (batch rows [negative, positive]) and the graph at
/// 512 x 512, 4 steps, cfg 4, er_sde / simple, seed 42.
/// </summary>
public class AnimaTests
{
    static string Dir => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "anima");

    static float[] Raw(string name)
    {
        var b = File.ReadAllBytes(Path.Combine(Dir, name));
        var d = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, d, 0, b.Length);
        return d;
    }

    /// <summary>The T5 ids ComfyUI's encoder put in the conditioning (the probe wrote the int32 ids as float32).</summary>
    static int[] T5Ids(string name) => Raw(name).Select(v => (int)v).ToArray();

    static double RelRms(float[] ours, float[] theirs)
    {
        double num = 0, den = 0;
        for (int i = 0; i < ours.Length; i++) { double d = ours[i] - theirs[i]; num += d * d; den += (double)theirs[i] * theirs[i]; }
        return Math.Sqrt(num / den);
    }

    sealed class Capture : IExecutionObserver
    {
        public Dictionary<string, NodeOutputs> Outputs { get; } = [];
        public void OnNodeExecuted(string nodeId, NodeOutputs outputs) => Outputs[nodeId] = outputs;
    }

    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly);

    const string Positive = "masterpiece, best quality, score_7, safe, anime, a girl with a red umbrella standing in the rain";
    const string Negative = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts";

    [Test]
    public void The_models_schedule_and_first_timestep_are_ComfyUIs()
    {
        var model = new ModelHandle(new AnimaDiffusionModel(null!, "anima-preview3-base.safetensors", "", ""));
        // simple, 4 steps: the shift-3 flow (ComfyUI's sample_sigmas in the call dumps)
        Assert.That(new BasicScheduler().Execute(model, "simple", 4, 1.0).Values, Is.EqualTo(Raw("call_0_c_transformer_options_sample_sigmas_f32_5.raw")).Within(2e-6));
        // The DiT's timestep is sigma itself. Run 6 (ManualSigmas 1, 0.99999, 0.99997, 0.99996, 0.9999, 0.999, 0.99, 0.5 with euler) passed
        // exactly those; run 1's first call at 0.9999667 under sigma 1 is er_sde's own first evaluation point, not the model's mapping.
        foreach (var sigma in new[] { 1.0, 0.99999, 0.9999, 0.999, 0.99, 0.9, 0.5 })
            Assert.That(model.Model.Sampling.Timestep(sigma), Is.EqualTo(sigma).Within(1e-7), $"sigma {sigma}");
        Assert.That(model.LatentFormat.Channels, Is.EqualTo(16));
    }

    /// <summary>
    /// Run 7 (every sampler on sigmas 1, 0.5, 0, cfg 1, Anima at shift 3) and run 8 (er_sde at shifts 1 and 6): 15 samplers call a flow model first at
    /// the sigma for percent 1e-4, the other 30 at 1. A stand-in model records the sigma of each sampler's first call.
    /// </summary>
    [TestCase(3.0, 0.99996668f)]
    [TestCase(1.0, 0.9999f)]
    [TestCase(6.0, 0.99998333f)]
    public async Task Fifteen_samplers_start_a_flow_model_at_percent_1e_4(double shift, float expected)
    {
        var sampling = new ModelSampling(ModelSigmas.Flow(ModelSigmas.Sd3Shift(shift), 1), PredictionType.Const);
        foreach (var sampler in Samplers.Names)
        {
            float? first = null;
            Samplers.DenoiseFn model = (x, sigma) => { first ??= sigma; return Task.FromResult(new float[x.Length]); };
            await Samplers.RunAsync(sampler, new float[16], [1f, 0.5f, 0f], model, new Samplers.NoiseSource(1, 1, 4, 4), sampling: sampling);
            float want = Samplers.OffsetsFirstSigma.Contains(sampler) ? expected : 1f;
            Assert.That(first, Is.EqualTo(want).Within(2e-7), $"{sampler} at shift {shift}");
        }
        // exactly ComfyUI's 15 (run 7)
        Assert.That(Samplers.OffsetsFirstSigma, Has.Count.EqualTo(15));
    }

    /// <summary>
    /// One er_sde step on ComfyUI's own first prediction (call_0's outputs, rows [negative, positive], cfg 4) from ComfyUI's noise (seed 42): the
    /// latent the sampler hands the model next must be ComfyUI's call_1 input. Localizes the sampler from the model.
    /// </summary>
    [Test]
    public async Task One_er_sde_step_lands_where_ComfyUIs_did()
    {
        var sampling = new ModelSampling(ModelSigmas.Flow(ModelSigmas.Sd3Shift(3.0), 1), PredictionType.Const);
        const int n = 16 * 64 * 64;
        const float cfg = 4f;
        var out0 = Raw("call_0_output_f32_2x16x1x64x64.raw");
        var guided = new float[n];
        for (int i = 0; i < n; i++) guided[i] = out0[i] + cfg * (out0[n + i] - out0[i]);
        var x0 = Raw("call_0_input_f32_2x16x1x64x64.raw")[..n];
        float[]? second = null;
        float firstSigma = 0, secondSigma = 0;
        int calls = 0;
        Samplers.DenoiseFn model = (x, sigma) =>
        {
            if (++calls == 1) { firstSigma = sigma; return Task.FromResult(guided); }
            if (second is null) { second = (float[])x.Clone(); secondSigma = sigma; }
            return Task.FromResult(new float[n]);
        };
        // the sampler's own noise is the seed + 1 stream (KSampler does that: SamplingCore; run 9)
        await Samplers.RunAsync("er_sde", x0, Raw("call_0_c_transformer_options_sample_sigmas_f32_5.raw"), model, new Samplers.NoiseSource(42 + 1, 16, 64, 64), sampling: sampling);
        var want = Raw("call_1_input_f32_2x16x1x64x64.raw")[..n];
        double err = RelRms(second!, want);
        TestContext.Out.WriteLine($"first call sigma {firstSigma:F7}, second {secondSigma:F7}; second input vs ComfyUI's call_1 input: {err:E2} relative RMS");
        Assert.That(firstSigma, Is.EqualTo(Raw("call_0_timestep_f32_2.raw")[0]).Within(2e-7));
        Assert.That(err, Is.LessThan(1e-5));
    }

    /// <summary>
    /// Run 9 (Fixtures/anima/noise, queue_run9.py): 21 noise-adding samplers, seed 7, sigmas 1, 0.5, 0, cfg 1, Anima at 128 x 128. Each sampler runs on
    /// ComfyUI's first prediction; the latent it hands the model next must be ComfyUI's second call's input. Which seed's stream gives it shows which
    /// noise stream ComfyUI's sampler drew from.
    /// </summary>
    /// <summary>
    /// dpmpp_2s_ancestral from sigma 1 on a flow model (run 12: Fixtures/anima/twos, queue_run12.py; seed 7, sigmas 1, 0.5, 0, cfg 1, Anima at
    /// 128 x 128, at the model's shift 3 and through ModelSamplingSD3 shift 6): replayed on ComfyUI's predictions, all three model calls get
    /// ComfyUI's sigma and input. ComfyUI's midpoint from sigma 1 is 0.9999 at either shift.
    /// </summary>
    [TestCase("s3", 3.0)]
    [TestCase("s6", 6.0)]
    public async Task Dpmpp_2s_ancestral_from_sigma_1_on_a_flow_model_is_ComfyUIs(string tag, double shift)
    {
        var sampling = new ModelSampling(ModelSigmas.Flow(ModelSigmas.Sd3Shift(shift), 1), PredictionType.Const);
        string dir = Path.Combine(Dir, "twos");
        float[] Load(string pattern) { var b = File.ReadAllBytes(Directory.GetFiles(dir, pattern).Single()); var d = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, d, 0, b.Length); return d; }
        string p = $"{tag}_dpmpp_2s_ancestral";
        var report = new List<string>();
        int calls = 0;
        Samplers.DenoiseFn model = (x, sigma) =>
        {
            int c = calls++;
            float wantSigma = Load($"{p}_{c}_timestep_*.raw")[0];
            double err = RelRms(x, Load($"{p}_{c}_input_*.raw"));
            report.Add($"call {c}: sigma {sigma} (ComfyUI {wantSigma}), input {err:E1}");
            Assert.That(sigma, Is.EqualTo(wantSigma).Within(1e-6), $"call {c} sigma");
            Assert.That(err, Is.LessThan(1e-5), $"call {c} input");
            return Task.FromResult(Load($"{p}_{c}_output_*.raw"));
        };
        var result = await Samplers.RunAsync("dpmpp_2s_ancestral", Load($"{p}_0_input_*.raw"), [1f, 0.5f, 0f], model, new Samplers.NoiseSource(7 + 1, 16, 16, 16), sampling: sampling);
        // The last step (0.5 -> 0) ends on its prediction; out_*_samples is in the VAE's units (process_out), so compare in the model's.
        double final = RelRms(result, Load($"{p}_2_output_*.raw"));
        TestContext.Out.WriteLine($"{tag}: {string.Join("; ", report)}; result {final:E1}");
        Assert.That(calls, Is.EqualTo(3));
        Assert.That(final, Is.LessThan(1e-5));
    }

    [Test]
    public async Task Each_noisy_samplers_second_call_is_ComfyUIs()
    {
        var sampling = new ModelSampling(ModelSigmas.Flow(ModelSigmas.Sd3Shift(3.0), 1), PredictionType.Const);
        string dir = Path.Combine(Dir, "noise");
        float[] Load(string pattern) { var b = File.ReadAllBytes(Directory.GetFiles(dir, pattern).Single()); var d = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, d, 0, b.Length); return d; }
        var samplers = Directory.GetFiles(dir, "s_*_0_input_*.raw").Select(f => Path.GetFileName(f)[2..^"_0_input_f32_1x16x1x16x16.raw".Length]).Order().ToList();
        var report = new List<string>();
        foreach (var sampler in samplers)
        {
            var x0 = Load($"s_{sampler}_0_input_*.raw");
            var out0 = Load($"s_{sampler}_0_output_*.raw");
            var want = Load($"s_{sampler}_1_input_*.raw");
            var found = new List<string>();
            foreach (int offset in new[] { 0, 1 })
            {
                float[]? second = null;
                int calls = 0;
                Samplers.DenoiseFn model = (x, sigma) =>
                {
                    if (++calls == 1) return Task.FromResult(out0);
                    second ??= (float[])x.Clone();
                    return Task.FromResult(new float[x.Length]);
                };
                try
                {
                    await Samplers.RunAsync(sampler, x0, [1f, 0.5f, 0f], model, new Samplers.NoiseSource(7 + offset, 16, 16, 16), sampling: sampling);
                    double err = second is null ? double.NaN : RelRms(second, want);
                    found.Add($"seed+{offset}: {err:E1}");
                }
                catch (Exception e) { found.Add($"seed+{offset}: {e.GetType().Name} {e.StackTrace?.Split('\n').FirstOrDefault()?.Trim()}"); }
            }
            report.Add($"{sampler}: {string.Join(", ", found)}");
        }
        TestContext.Out.WriteLine(string.Join("\n", report));
        // Settled: these draw from seed + 1 and land on ComfyUI's input (~1.5e-7). Not settled here: dpm_2_ancestral (its second call is a stage
        // before any noise), the cfg_pp variants (they need the unconditional estimate, which this replay does not give), dpmpp_2s_ancestral (its second call
        // is the midpoint, before any noise: Dpmpp_2s_ancestral_from_sigma_1_on_a_flow_model_is_ComfyUIs checks its third), and nothing else: the Brownian-tree samplers are asserted above.
        // The Brownian-tree samplers (torchsde's tree, seeded with the NOISE seed: "seed+0" here) are settled too (2026-11-29).
        foreach (var b in (string[])["dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun", "dpmpp_3m_sde"])
        {
            var line = report.Single(r => r.StartsWith(b + ":", StringComparison.Ordinal));
            var plus0 = double.Parse(line.Split("seed+0: ")[1].Split(',')[0], System.Globalization.CultureInfo.InvariantCulture);
            Assert.That(plus0, Is.LessThan(5e-5), b);
        }
        string[] settled = ["ddpm", "er_sde", "euler_ancestral", "exp_heun_2_x0_sde", "lcm", "res_multistep_ancestral", "sa_solver", "sa_solver_pece", "seeds_2", "seeds_3"];
        foreach (var s in settled)
        {
            var line = report.Single(r => r.StartsWith(s + ":", StringComparison.Ordinal));
            var plus1 = double.Parse(line.Split("seed+1: ")[1].Split(',')[0], System.Globalization.CultureInfo.InvariantCulture);
            Assert.That(plus1, Is.LessThan(1e-5), s);
        }
    }

    static string? Root()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        ModelFolders.Scan(root!);
        return root;
    }

    const string Needs = "Needs SPAWNGEN_MODELS_ROOT with diffusion_models/anima-preview3-base.safetensors, text_encoders/qwen_3_06b_base.safetensors, vae/qwen_image_vae.safetensors and a GPU.";

    [Test, Explicit(Needs)]
    public async Task The_conditioning_is_ComfyUIs()
    {
        var root = Root();
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var executor = new PromptExecutor(Registry(), new Services(runtime));
        var g = new PromptGraph();
        g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
        g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
        g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Negative));
        g.Add("z", "ConditioningCombine", ("conditioning_1", PromptInput.Link("pos")), ("conditioning_2", PromptInput.Link("neg")));
        g.Add("show", "PreviewAny", ("source", PromptInput.Link("z")));
        var capture = new Capture();
        await executor.ExecuteAsync(g, null, capture);
        var pos = ((Conditioning)capture.Outputs["pos"].Values[0]!).Entries[0];
        var neg = ((Conditioning)capture.Outputs["neg"].Values[0]!).Entries[0];
        Assert.That(pos.Shape, Is.EqualTo(new[] { 1, 24, 1024 }));
        Assert.That(neg.Shape, Is.EqualTo(new[] { 1, 23, 1024 }));
        Assert.That(pos.T5Ids, Is.EqualTo(T5Ids("pos_0_t5xxl_ids_f32_26.raw")));
        Assert.That(neg.T5Ids, Is.EqualTo(T5Ids("neg_0_t5xxl_ids_f32_27.raw")));
        double ePos = RelRms(pos.Embeddings, Raw("pos_0_cond_f32_1x24x1024.raw")), eNeg = RelRms(neg.Embeddings, Raw("neg_0_cond_f32_1x23x1024.raw"));
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: positive {ePos:E2}, negative {eNeg:E2} relative RMS vs ComfyUI");
        Assert.That(ePos, Is.LessThan(1e-3));
        Assert.That(eNeg, Is.LessThan(1e-3));
    }

    [Test, Explicit(Needs)]
    public async Task Both_model_calls_give_ComfyUIs_denoised_estimate()
    {
        var root = Root();
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var services = new Services(runtime);
        var context = (NodeContext)Activator.CreateInstance(typeof(NodeContext), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance, null,
            ["1", "UNETLoader", services, CancellationToken.None, null, new Lazy<string>(() => "{}"), new Dictionary<string, string>(), null, null, 0], null)!;
        var handle = await new UNETLoader().ExecuteAsync("anima-preview3-base.safetensors", "default", context, services);
        Assert.That(handle.Model, Is.InstanceOf<AnimaDiffusionModel>());
        using var run = handle.Model.BeginRun(runtime.Accelerator);
        // ComfyUI's batch rows: 0 = the negative, 1 = the positive (measured: c_crossattn row 1 is the positive's adapter output)
        var entries = new[]
        {
            new CondEntry(Raw("neg_0_cond_f32_1x23x1024.raw"), [1, 23, 1024]) { T5Ids = T5Ids("neg_0_t5xxl_ids_f32_27.raw") },
            new CondEntry(Raw("pos_0_cond_f32_1x24x1024.raw"), [1, 24, 1024]) { T5Ids = T5Ids("pos_0_t5xxl_ids_f32_26.raw") },
        };
        const int n = 16 * 64 * 64;
        var report = new List<string>();
        for (int call = 0; call < 2; call++)
        {
            var x = Raw($"call_{call}_input_f32_2x16x1x64x64.raw");
            var want = Raw($"call_{call}_output_f32_2x16x1x64x64.raw");
            var t = Raw($"call_{call}_timestep_f32_2.raw");
            for (int row = 0; row < 2; row++)
            {
                var xr = x[(row * n)..((row + 1) * n)];
                var clock = System.Diagnostics.Stopwatch.StartNew();
                var v = await run.PredictAsync(xr, 64, 64, t[row], entries[row], null, UNetOptions.None, null, CancellationToken.None);
                var denoised = xr.Select((xi, i) => xi - t[row] * v[i]).ToArray();
                double err = RelRms(denoised, want[(row * n)..((row + 1) * n)]);
                report.Add($"call {call} row {row} (sigma {t[row]:F7}): {err:E2} in {clock.Elapsed.TotalSeconds:F2} s");
                Assert.That(err, Is.LessThan(1e-3), $"call {call} row {row}");
            }
        }
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name} ({runtime.Accelerator.MemorySize >> 20} MB): " + string.Join("; ", report));
    }

    const string NeedsLLLite = "Needs SPAWNGEN_MODELS_ROOT with diffusion_models/anima-base-v1.0.safetensors, model_patches/anima-lllite-inpainting-v2.safetensors and a GPU.";

    /// <summary>
    /// Apply Anima LLLite against ComfyUI (runs 4 / 5: Fixtures/anima/lllite, queue_run4.py / queue_run5.py): anima-base-v1.0 with
    /// anima-lllite-inpainting-v2 on compositor-a.png and a Painter rectangle mask, cfg 1; both model calls through Load Model Patch -> Apply Anima
    /// LLLite -> the Anima run, and the same calls WITHOUT the patch against run 5 (the control, which also shows the patch matters).
    /// </summary>
    [Test, Explicit(NeedsLLLite)]
    public async Task Apply_Anima_LLLite_gives_ComfyUIs_model_calls()
    {
        var root = Root();
        string dir = Path.Combine(Dir, "lllite");
        float[] L(string pattern) { var b = File.ReadAllBytes(Directory.GetFiles(dir, pattern).Single()); var d = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, d, 0, b.Length); return d; }
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var services = new Services(runtime);
        var context = (NodeContext)Activator.CreateInstance(typeof(NodeContext), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance, null,
            ["1", "UNETLoader", services, CancellationToken.None, null, new Lazy<string>(() => "{}"), new Dictionary<string, string>(), null, null, 0], null)!;
        var model = await new UNETLoader().ExecuteAsync("anima-base-v1.0.safetensors", "default", context, services);
        var patch = new ModelPatchLoader().Execute("anima-lllite-inpainting-v2.safetensors");
        var picture = ImageDecoder.Decode(File.ReadAllBytes(Path.Combine(dir, "compositor-a.png")));
        ImageDecoder.Decode(File.ReadAllBytes(Path.Combine(dir, "painter-lllite-rect.png")), out var alpha);
        var mask = new MaskBatch(1, 512, 512, alpha);   // Painter's MASK is the painting's alpha (PainterTests)
        var patched = new AnimaLLLiteApply().Execute(model, patch, picture, 1.0, 0.0, 1.0, mask);
        var entry = new CondEntry(L("with_pos_0_cond_*.raw"), [1, 4, 1024]) { T5Ids = L("with_pos_0_t5xxl_ids_*.raw").Select(v => (int)v).ToArray() };
        using var run = model.Model.BeginRun(runtime.Accelerator);
        var report = new List<string>();
        foreach (var (tag, handle, limit) in new[] { ("with", patched, 1e-3), ("without", model, 1e-3) })
            for (int call = 0; call < 2; call++)
            {
                var x = L($"{tag}_call_{call}_input_*.raw");
                float sigma = L($"{tag}_call_{call}_timestep_*.raw")[0];
                var options = (handle.Patches.UNet ?? UNetOptions.None).At(sigma);
                var v = await run.PredictAsync(x, 64, 64, sigma, entry, null, options, null, CancellationToken.None);
                var denoised = x.Select((xi, i) => xi - sigma * v[i]).ToArray();
                double err = RelRms(denoised, L($"{tag}_call_{call}_output_*.raw"));
                report.Add($"{tag} LLLite call {call} (sigma {sigma:F5}): {err:E2}");
                Assert.That(err, Is.LessThan(limit), $"{tag} call {call}");
            }
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: " + string.Join("; ", report));
    }

    /// <summary>
    /// The image_anima_lllite_image_inpainting template graph as the template wires it (Load Image -> Painter -> Preview Mask -> Apply Anima LLLite;
    /// the If/Else switches on its turbo toggle; Compare Images at the end) at 512 x 512, as ComfyUI ran it: turbo OFF (run 11, Fixtures/anima/inpaint:
    /// the base branch, 30 steps cut to 4, cfg 4; the lazy switch never runs Load LoRA) and turbo ON, the template's default (run 13,
    /// Fixtures/anima/inpaint_turbo: the turbo LoRA, 8 steps, cfg 1). The final latent and the picture.
    /// </summary>
    [TestCase(false, "inpaint", "anima_run11"), TestCase(true, "inpaint_turbo", "anima_run13"), Explicit(NeedsLLLite)]
    public async Task The_LLLite_inpainting_template_graph_matches_ComfyUI(bool turbo, string fixtures, string prefix)
    {
        var root = Root();
        string dir = Path.Combine(Dir, fixtures), lllite = Path.Combine(Dir, "lllite");
        CheckpointCatalog.ScanLoraFiles(root!);   // the template lists the turbo LoRA (its branch is not taken)
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "anima_out", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        var store = new MemoryInputStore();
        foreach (var f in (string[])["compositor-a.png", "painter-lllite-rect.png"]) await store.SaveAsync(f, File.ReadAllBytes(Path.Combine(lllite, f)));
        var saved = InputFiles.Store;
        InputFiles.Store = store;
        try
        {
            using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
            var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
            var g = new PromptGraph();
            PromptInput L(string id) => PromptInput.Link(id);
            g.Add("91", "LoadImage", ("image", "compositor-a.png"));
            g.Add("694", "Painter", ("mask", "painter-lllite-rect.png [input]"), ("width", 512L), ("height", 512L), ("bg_color", "#000000"), ("image", L("91")));
            g.Add("695", "MaskPreview", ("mask", PromptInput.Link("694", 1)));
            g.Add("78", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("79", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
            g.Add("81", "EmptyLatentImage", ("width", 512L), ("height", 512L), ("batch_size", 1L));
            g.Add("82", "CLIPTextEncode", ("clip", L("78")), ("text", "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"));
            g.Add("84", "CLIPTextEncode", ("clip", L("78")), ("text", "girl with red eyes"));
            g.Add("85", "UNETLoader", ("unet_name", "anima-base-v1.0.safetensors"), ("weight_dtype", "default"));
            g.Add("86", "ModelPatchLoader", ("name", "anima-lllite-inpainting-v2.safetensors"));
            g.Add("87", "AnimaLLLiteApply", ("model", L("85")), ("model_patch", L("86")), ("image", L("694")), ("mask", L("695")),
                ("strength", 1.0), ("start_percent", 0.0), ("end_percent", 1.0));
            g.Add("109", "LoraLoaderModelOnly", ("model", L("87")), ("lora_name", "anima-turbo-lora-v0.2.safetensors"), ("strength_model", 1.0));
            g.Add("115", "PrimitiveBoolean", ("value", turbo));
            g.Add("107", "PrimitiveInt", ("value", 4L));
            g.Add("108", "PrimitiveInt", ("value", 8L));
            g.Add("112", "PrimitiveFloat", ("value", 4.0));
            g.Add("114", "PrimitiveFloat", ("value", 1.0));
            g.Add("110", "ComfySwitchNode", ("switch", L("115")), ("on_false", L("87")), ("on_true", L("109")));
            g.Add("111", "ComfySwitchNode", ("switch", L("115")), ("on_false", L("107")), ("on_true", L("108")));
            g.Add("113", "ComfySwitchNode", ("switch", L("115")), ("on_false", L("112")), ("on_true", L("114")));
            g.Add("106", "KSampler", ("model", L("110")), ("positive", L("84")), ("negative", L("82")), ("latent_image", L("81")), ("seed", 42L),
                ("steps", L("111")), ("cfg", L("113")), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("105", "VAEDecode", ("samples", L("106")), ("vae", L("79")));
            g.Add("46", "SaveImage", ("images", L("105")), ("filename_prefix", prefix));
            g.Add("77", "ImageCompare", ("compare_view", new DictValue()), ("image_a", L("91")), ("image_b", L("46")));   // ComfyUI refuses it missing too
            var capture = new Capture();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            await executor.ExecuteAsync(g, null, capture);
            var seconds = clock.Elapsed.TotalSeconds;
            Assert.That(capture.Outputs.ContainsKey("109"), Is.EqualTo(turbo), "the lazy switch runs Load LoRA only when the turbo branch is taken");
            var latent = (LatentBatch)capture.Outputs["106"].Values[0]!;
            float[] R(string pattern) { var b = File.ReadAllBytes(Directory.GetFiles(dir, pattern).Single()); var d = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, d, 0, b.Length); return d; }
            double latentErr = RelRms(latent.Data, R("out_samples_*.raw"));
            var ours = PngReader.Decode(File.ReadAllBytes(Directory.GetFiles(outDir, prefix + "_*.png").Single()));
            var theirs = PngReader.Decode(File.ReadAllBytes(Directory.GetFiles(dir, prefix + "_*.png").Single()));
            double mse = 0;
            for (int i = 0; i < ours.Data.Length; i++) { double d = ours.Data[i] - theirs.Data[i]; mse += d * d; }
            double psnr = 10 * Math.Log10(ours.Data.Length / mse);
            TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: {seconds:F1} s; final latent {latentErr:E2} relative RMS vs ComfyUI's; picture {psnr:F1} dB; {outDir}");
            Assert.That(latentErr, Is.LessThan(1e-2));
            Assert.That(psnr, Is.GreaterThan(35));
        }
        finally { InputFiles.Store = saved; }
    }

    const string NeedsLora = "Needs SPAWNGEN_MODELS_ROOT with diffusion_models/anima-base-v1.0.safetensors, loras/anima-turbo-lora-v0.2.safetensors and a GPU.";

    /// <summary>
    /// Load LoRA (model only) on Anima against ComfyUI (run 10: Fixtures/anima/lora, queue_run10.py): anima-base-v1.0 + anima-turbo-lora-v0.2 at
    /// strength 1.0 and 0.5, and the base model without it (the control), 512 x 512, KSampler 8 steps euler / simple cfg 1 seed 42: the final
    /// latents, all three from one loaded model (the handles share it, so each run must put on or take off the LoRA it asks for).
    /// </summary>
    [Test, Explicit(NeedsLora)]
    public async Task Load_LoRA_on_Anima_gives_ComfyUIs_final_latents()
    {
        var root = Root();
        CheckpointCatalog.ScanLoraFiles(root!);
        string dir = Path.Combine(Dir, "lora");
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "anima_out", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
        var g = new PromptGraph();
        g.Add("unet", "UNETLoader", ("unet_name", "anima-base-v1.0.safetensors"), ("weight_dtype", "default"));
        g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
        g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
        g.Add("latent", "EmptyLatentImage", ("width", 512L), ("height", 512L), ("batch_size", 1L));
        // the order a stale LoRA would show in: with, half, without
        foreach (var (tag, strength) in new[] { ("lora100", 1.0), ("lora050", 0.5), ("nolora", 0.0) })
        {
            string model = "unet";
            if (strength != 0)
            {
                g.Add($"l_{tag}", "LoraLoaderModelOnly", ("model", PromptInput.Link("unet")), ("lora_name", "anima-turbo-lora-v0.2.safetensors"), ("strength_model", strength));
                model = $"l_{tag}";
            }
            g.Add($"k_{tag}", "KSampler", ("model", PromptInput.Link(model)), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("pos")),
                ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 8L), ("cfg", 1.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
            g.Add($"s_{tag}", "PreviewAny", ("source", PromptInput.Link($"k_{tag}")));   // an output node (Save Latent refuses a video-shaped latent yet)
        }
        var capture = new Capture();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        await executor.ExecuteAsync(g, null, capture);
        var report = new List<string>();
        var errs = new Dictionary<string, double>();
        foreach (var tag in (string[])["lora100", "lora050", "nolora"])
        {
            var latent = (LatentBatch)capture.Outputs[$"k_{tag}"].Values[0]!;
            var b = File.ReadAllBytes(Directory.GetFiles(dir, $"{tag}_out_samples_*.raw").Single());
            var theirs = new float[b.Length / 4];
            Buffer.BlockCopy(b, 0, theirs, 0, b.Length);
            errs[tag] = RelRms(latent.Data, theirs);
            report.Add($"{tag} {errs[tag]:E2}");
        }
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: {clock.Elapsed.TotalSeconds:F1} s; final latent vs ComfyUI's: " + string.Join("; ", report));
        foreach (var (tag, err) in errs) Assert.That(err, Is.LessThan(1e-2), tag);
    }

    /// <summary>
    /// The determinism gate for remoting a subgraph (docs/PLANS.md, the subgraph slicer for SpawnDev.Hive): the same sampler graph run on two
    /// executors with separate caches over one loaded model, and again on a fresh runtime that loads the model anew, gives the same bytes, so a
    /// slice run elsewhere on the same backend can be compared byte for byte. Anima at 256 x 256, 4 steps er_sde (step noise on the way), cfg 4.
    /// </summary>
    [Test, Explicit(Needs)]
    public async Task The_same_sampler_graph_gives_the_same_bytes_every_run()
    {
        var root = Root();
        PromptGraph Graph()
        {
            var g = new PromptGraph();
            g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
            g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
            g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Negative));
            g.Add("latent", "EmptyLatentImage", ("width", 256L), ("height", 256L), ("batch_size", 1L));
            g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
                ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 4L), ("cfg", 4.0), ("sampler_name", "er_sde"),
                ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("ks")));
            return g;
        }
        async Task<byte[]> RunAsync(MlRuntime runtime)
        {
            var capture = new Capture();
            await new PromptExecutor(Registry(), new Services(runtime)).ExecuteAsync(Graph(), null, capture);
            var latent = (LatentBatch)capture.Outputs["ks"].Values[0]!;
            await latent.ToHostAsync();
            var bytes = new byte[latent.Data.Length * 4];
            Buffer.BlockCopy(latent.Data, 0, bytes, 0, bytes.Length);
            return bytes;
        }
        byte[] first, second, third;
        string device;
        using (var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders)))
        {
            device = runtime.Accelerator.Name;
            first = await RunAsync(runtime);
            second = await RunAsync(runtime);   // a second executor: nothing from the first one's cache, the same loaded model
        }
        using (var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders)))
            third = await RunAsync(runtime);    // a fresh runtime: the model and its kernels loaded again
        int Diff(byte[] a, byte[] b) => Enumerable.Range(0, a.Length).Count(i => a[i] != b[i]);
        TestContext.Out.WriteLine($"{device}: {first.Length} bytes; second run differs in {Diff(first, second)}, fresh runtime in {Diff(first, third)}");
        Assert.That(second, Is.EqualTo(first), "two executors over one loaded model");
        Assert.That(third, Is.EqualTo(first), "a fresh runtime");
    }

    /// <summary>
    /// Gate 2 of the Hive slicer (docs/PLANS.md): the KSampler of an Anima graph cut out with its upstream (PromptSlicer), sent as JSON to a
    /// second executor on a FRESH runtime (as another device would load the model itself), and its LATENT spliced back into the whole graph
    /// (ExecutionOptions.ProvidedOutputs): the decoded picture is the plain run's byte for byte, and the spliced run neither loads the DiT nor
    /// encodes the prompt.
    /// </summary>
    [Test, Explicit(Needs)]
    public async Task A_sampler_slice_run_on_another_executor_gives_the_whole_graphs_bytes()
    {
        var root = Root();
        PromptGraph Whole()
        {
            var g = new PromptGraph();
            g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
            g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("vae", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
            g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
            g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Negative));
            g.Add("latent", "EmptyLatentImage", ("width", 256L), ("height", 256L), ("batch_size", 1L));
            g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
                ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 4L), ("cfg", 4.0), ("sampler_name", "er_sde"),
                ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("dec", "VAEDecode", ("samples", PromptInput.Link("ks")), ("vae", PromptInput.Link("vae")));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("dec")));
            return g;
        }
        static async Task<float[]> Picture(ExecutionResult r) { var p = (ImageBatch)r.Outputs["dec"].Values[0]!; await p.ToHostAsync(); return p.Data; }
        string[] outs = ["out", "dec"];
        float[] plain;
        using (var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders)))
            plain = await Picture(await new PromptExecutor(Registry(), new Services(runtime)).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = outs }));

        // The slice: the sampler and what it reads, as text, run on a second executor with its own runtime.
        string json = PromptJson.ToJson(PromptSlicer.Upstream(Whole(), "ks"));
        LatentBatch remote;
        using (var other = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders)))
        {
            var r = await new PromptExecutor(Registry(), new Services(other)).ExecuteAsync(PromptJson.Parse(json), new ExecutionOptions { OutputNodeIds = ["ks"] });
            remote = (LatentBatch)r.Outputs["ks"].Values[0]!;
            await remote.ToHostAsync();
            remote = new LatentBatch([.. remote.Shape], (float[])remote.Data.Clone());   // what crosses the wire: the values, off that device
        }

        // The whole graph again on a third executor, the sampler's LATENT provided.
        float[] spliced;
        ExecutionResult run;
        using (var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders)))
        {
            run = await new PromptExecutor(Registry(), new Services(runtime)).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = outs,
                ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["ks"] = new NodeOutputs([remote], null) },
            });
            spliced = await Picture(run);
            // In the browser the hive uploads the received bytes straight to the GPU (no .NET float[]): a device-backed LATENT provided the same way.
            var buffer = runtime.Accelerator.Allocate1D<float>(remote.Data.Length);
            buffer.View.CopyFromCPU(remote.Data);
            using var onDevice = LatentBatch.FromDevice([.. remote.Shape], buffer);
            var deviceRun = await new PromptExecutor(Registry(), new Services(runtime)).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = outs,
                ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["ks"] = new NodeOutputs([onDevice], null) },
            });
            var fromDevice = await Picture(deviceRun);
            int deviceDiffer = Enumerable.Range(0, plain.Length).Count(i => BitConverter.SingleToInt32Bits(plain[i]) != BitConverter.SingleToInt32Bits(fromDevice[i]));
            TestContext.Out.WriteLine($"device-backed provided LATENT: picture values differing {deviceDiffer}; executed {string.Join(", ", deviceRun.Executed)}");
            Assert.That(deviceDiffer, Is.EqualTo(0), "a device-backed provided LATENT gives the same picture");
            Assert.That(deviceRun.Executed, Does.Not.Contain("ks"));
        }
        int differ = Enumerable.Range(0, plain.Length).Count(i => BitConverter.SingleToInt32Bits(plain[i]) != BitConverter.SingleToInt32Bits(spliced[i]));
        TestContext.Out.WriteLine($"slice: {json.Length} chars of JSON, {PromptSlicer.Upstream(Whole(), "ks").Nodes.Count} nodes; spliced run executed {string.Join(", ", run.Executed)}; picture values differing: {differ} of {plain.Length}");
        Assert.That(differ, Is.EqualTo(0), "the spliced picture is the plain run's, bit for bit");
        Assert.That(run.Executed, Does.Not.Contain("ks").And.Not.Contain("unet").And.Not.Contain("pos").And.Not.Contain("clip"), "the spliced run does not sample or encode");
    }

    /// <summary>
    /// The Brownian-tree samplers through SamplerCustom as ComfyUI ran them (run 9: Fixtures/anima/noise, queue_run9.py: Anima at 128 x 128, "a cat",
    /// cfg 1, seed 7, sigmas 1, 0.5, 0): the final latent, so the production seeding (the tree on the noise seed, the step noise on seed + 1) and
    /// the tree's span (the schedule as given, before the first-sigma offset) are both checked.
    /// </summary>
    [TestCase("dpmpp_sde"), TestCase("dpmpp_2m_sde"), TestCase("dpmpp_2m_sde_heun"), TestCase("dpmpp_3m_sde"), Explicit(Needs)]
    public async Task A_Brownian_tree_sampler_gives_ComfyUIs_final_latent(string sampler)
    {
        var root = Root();
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var g = new PromptGraph();
        g.Add("1", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
        g.Add("3", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
        g.Add("4", "CLIPTextEncode", ("clip", PromptInput.Link("3")), ("text", "a cat"));
        g.Add("5", "EmptyLatentImage", ("width", 128L), ("height", 128L), ("batch_size", 1L));
        g.Add("6", "ManualSigmas", ("sigmas", "1.0, 0.5, 0"));
        g.Add("k", "KSamplerSelect", ("sampler_name", sampler));
        g.Add("c", "SamplerCustom", ("model", PromptInput.Link("1")), ("add_noise", true), ("noise_seed", 7L), ("cfg", 1.0), ("positive", PromptInput.Link("4")),
            ("negative", PromptInput.Link("4")), ("sampler", PromptInput.Link("k")), ("sigmas", PromptInput.Link("6")), ("latent_image", PromptInput.Link("5")));
        g.Add("o", "PreviewAny", ("source", PromptInput.Link("c")));
        var capture = new Capture();
        await new PromptExecutor(Registry(), new Services(runtime)).ExecuteAsync(g, null, capture);
        var latent = (LatentBatch)capture.Outputs["c"].Values[0]!;
        await latent.ToHostAsync();
        var b = File.ReadAllBytes(Directory.GetFiles(Path.Combine(Dir, "noise"), $"out_{sampler}_samples_*.raw").Single());
        var theirs = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, theirs, 0, b.Length);
        double err = RelRms(latent.Data, theirs);
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: {sampler} final latent {err:E2} relative RMS vs ComfyUI's");
        Assert.That(err, Is.LessThan(1e-3));
    }

    /// <summary>
    /// The CFG++ samplers (and dpm_2_ancestral) on a flow model through SamplerCustom as ComfyUI ran them (run 14: Fixtures/anima/cfgpp,
    /// queue_run14.py: Anima at 128 x 128, "a cat" / "blurry, low quality", cfg 4, seed 7, sigmas 1, 0.5, 0): the final latent. euler is the
    /// control. Reported for every sampler; the bound is the same as the other samplers'.
    /// </summary>
    [TestCase("euler"), TestCase("euler_cfg_pp"), TestCase("euler_ancestral_cfg_pp"), TestCase("dpmpp_2m_cfg_pp"), TestCase("dpmpp_2s_ancestral_cfg_pp"),
     TestCase("res_multistep_cfg_pp"), TestCase("res_multistep_ancestral_cfg_pp"), TestCase("gradient_estimation_cfg_pp"), TestCase("dpm_2_ancestral"),
     // run 15 (Fixtures/anima/cfgpp_mid): the same graph on sigmas 0.9, 0.6, 0.3, 0, below 1 where the steps take their general form
     TestCase("euler_cfg_pp", "cfgpp_mid", "0.9, 0.6, 0.3, 0"), TestCase("euler_ancestral_cfg_pp", "cfgpp_mid", "0.9, 0.6, 0.3, 0"),
     TestCase("dpmpp_2s_ancestral_cfg_pp", "cfgpp_mid", "0.9, 0.6, 0.3, 0"), TestCase("euler_ancestral", "cfgpp_mid", "0.9, 0.6, 0.3, 0"), Explicit(Needs)]
    public async Task A_CFGpp_sampler_on_a_flow_model_gives_ComfyUIs_final_latent(string sampler, string fixtures = "cfgpp", string sigmas = "1.0, 0.5, 0")
    {
        var root = Root();
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var g = new PromptGraph();
        g.Add("1", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
        g.Add("3", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
        g.Add("4", "CLIPTextEncode", ("clip", PromptInput.Link("3")), ("text", "a cat"));
        g.Add("4n", "CLIPTextEncode", ("clip", PromptInput.Link("3")), ("text", "blurry, low quality"));
        g.Add("5", "EmptyLatentImage", ("width", 128L), ("height", 128L), ("batch_size", 1L));
        g.Add("6", "ManualSigmas", ("sigmas", sigmas));
        g.Add("k", "KSamplerSelect", ("sampler_name", sampler));
        g.Add("c", "SamplerCustom", ("model", PromptInput.Link("1")), ("add_noise", true), ("noise_seed", 7L), ("cfg", 4.0), ("positive", PromptInput.Link("4")),
            ("negative", PromptInput.Link("4n")), ("sampler", PromptInput.Link("k")), ("sigmas", PromptInput.Link("6")), ("latent_image", PromptInput.Link("5")));
        g.Add("o", "PreviewAny", ("source", PromptInput.Link("c")));
        var capture = new Capture();
        await new PromptExecutor(Registry(), new Services(runtime)).ExecuteAsync(g, null, capture);
        var latent = (LatentBatch)capture.Outputs["c"].Values[0]!;
        await latent.ToHostAsync();
        var b = File.ReadAllBytes(Directory.GetFiles(Path.Combine(Dir, fixtures), $"out_{sampler}_samples_*.raw").Single());
        var theirs = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, theirs, 0, b.Length);
        double err = RelRms(latent.Data, theirs);
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: {sampler} on {sigmas}: final latent {err:E2} relative RMS vs ComfyUI's");
        Assert.That(err, Is.LessThan(1e-3));
    }

    const string NeedsAnyControl = "Needs SPAWNGEN_MODELS_ROOT with diffusion_models/anima-base-v1.0.safetensors, model_patches/anima-lllite-any-test-like-v2.safetensors and a GPU.";

    /// <summary>
    /// The image_anima_lllite_any_control_to_image template graph as the template wires it (Load Image -> Canny 0.17 / 0.45 -> Image Invert -> Preview
    /// Image -> Resize Image/Mask "scale total pixels" -> Get Image Size -> Apply Anima LLLite with the 3-channel any-test-like-v2 and no mask, the
    /// latent the picture's size), turbo off, at 0.25 megapixels (the template's 1), 4 steps cfg 4 seed 42, as ComfyUI ran it (run 16,
    /// Fixtures/anima/anycontrol): the control picture, the final latent and the picture.
    /// </summary>
    [Test, Explicit(NeedsAnyControl)]
    public async Task The_LLLite_any_control_template_graph_matches_ComfyUI()
    {
        var root = Root();
        string dir = Path.Combine(Dir, "anycontrol"), lllite = Path.Combine(Dir, "lllite");
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "anima_out", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        var store = new MemoryInputStore();
        await store.SaveAsync("compositor-a.png", File.ReadAllBytes(Path.Combine(lllite, "compositor-a.png")));
        var saved = InputFiles.Store;
        InputFiles.Store = store;
        try
        {
            using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
            var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
            var g = new PromptGraph();
            PromptInput L(string id, int slot = 0) => PromptInput.Link(id, slot);
            g.Add("91", "LoadImage", ("image", "compositor-a.png"));
            g.Add("90", "Canny", ("image", L("91")), ("low_threshold", 0.17), ("high_threshold", 0.45));
            g.Add("93", "ImageInvert", ("image", L("90")));
            g.Add("92", "PreviewImage", ("images", L("93")));
            g.Add("75", "ResizeImageMaskNode", ("input", L("92")), ("resize_type", "scale total pixels"), ("resize_type.megapixels", 0.25), ("scale_method", "lanczos"));
            g.Add("76", "GetImageSize", ("image", L("75")));
            g.Add("78", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("79", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
            g.Add("81", "EmptyLatentImage", ("width", L("76")), ("height", L("76", 1)), ("batch_size", 1L));
            g.Add("82", "CLIPTextEncode", ("clip", L("78")), ("text", "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"));
            g.Add("84", "CLIPTextEncode", ("clip", L("78")), ("text", "a girl with red eyes, anime"));
            g.Add("85", "UNETLoader", ("unet_name", "anima-base-v1.0.safetensors"), ("weight_dtype", "default"));
            g.Add("86", "ModelPatchLoader", ("name", "anima-lllite-any-test-like-v2.safetensors"));
            g.Add("87", "AnimaLLLiteApply", ("model", L("85")), ("model_patch", L("86")), ("image", L("75")), ("strength", 1.0), ("start_percent", 0.0), ("end_percent", 1.0));
            g.Add("106", "KSampler", ("model", L("87")), ("positive", L("84")), ("negative", L("82")), ("latent_image", L("81")), ("seed", 42L), ("steps", 4L),
                ("cfg", 4.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("105", "VAEDecode", ("samples", L("106")), ("vae", L("79")));
            g.Add("46", "SaveImage", ("images", L("105")), ("filename_prefix", "anima_run16"));
            g.Add("95", "SaveImage", ("images", L("75")), ("filename_prefix", "anima_run16_control"));
            var capture = new Capture();
            var clock = System.Diagnostics.Stopwatch.StartNew();
            await executor.ExecuteAsync(g, null, capture);
            double PsnrOf(string prefix)
            {
                var ours = PngReader.Decode(File.ReadAllBytes(Directory.GetFiles(outDir, prefix + "_0*.png").Single()));
                var theirs = PngReader.Decode(File.ReadAllBytes(Directory.GetFiles(dir, prefix + "_0*.png").Single()));
                double mse = 0;
                for (int i = 0; i < ours.Data.Length; i++) { double d = ours.Data[i] - theirs.Data[i]; mse += d * d; }
                return mse == 0 ? double.PositiveInfinity : 10 * Math.Log10(ours.Data.Length / mse);
            }
            double control = PsnrOf("anima_run16_control");
            // Each of ComfyUI's four model calls (run 16b, Fixtures/anima/anycontrol/calls: the same graph with every call dumped) replayed on
            // its own input through this graph's patched model and conditionings, both cfg rows (row 0 is the negative): the patch is ComfyUI's
            // per call. The final latent then drifts to ~3e-3 because cfg 4's 4 C - 3 U cancels hard under this control (C and U 0.8 apart at
            // the first call) and the trajectory carries the per-call float differences, not because a call is wrong.
            var model = (ModelHandle)capture.Outputs["87"].Values[0]!;
            var pos = ((Conditioning)capture.Outputs["84"].Values[0]!).Entries[0];
            var neg = ((Conditioning)capture.Outputs["82"].Values[0]!).Entries[0];
            string calls = Path.Combine(dir, "calls");
            float[] R(string pat) { var bb = File.ReadAllBytes(Directory.GetFiles(calls, pat).Single()); var dd = new float[bb.Length / 4]; Buffer.BlockCopy(bb, 0, dd, 0, bb.Length); return dd; }
            var perCall = new List<string>();
            double worstCall = 0;
            using (var urun = model.Model.BeginRun(runtime.Accelerator))
                for (int call = 0; call < 4; call++)
                {
                    var xin = R($"call_{call}_input_*.raw"); var xout = R($"call_{call}_output_*.raw"); float sg = R($"call_{call}_timestep_*.raw")[0];
                    int n = xin.Length / 2;
                    var x0 = xin[..n];
                    var opts = (model.Patches.UNet ?? UNetOptions.None).At(sg);
                    foreach (var (name, e, row) in new[] { ("neg", neg, 0), ("pos", pos, 1) })
                    {
                        var v = await urun.PredictAsync(x0, 64, 64, sg, e, null, opts, null, CancellationToken.None);
                        var den = x0.Select((xi, i) => xi - sg * v[i]).ToArray();
                        double err = RelRms(den, xout[(row * n)..((row + 1) * n)]);
                        worstCall = Math.Max(worstCall, err);
                        perCall.Add($"{call}{name[0]} {err:E1}");
                    }
                }
            TestContext.Out.WriteLine("calls vs ComfyUI's: " + string.Join(", ", perCall));
            Assert.That(worstCall, Is.LessThan(1e-4), "each model call is ComfyUI's");
            var latent = (LatentBatch)capture.Outputs["106"].Values[0]!;
            await latent.ToHostAsync();
            var b = File.ReadAllBytes(Directory.GetFiles(dir, "out_samples_*.raw").Single());
            var theirsLatent = new float[b.Length / 4];
            Buffer.BlockCopy(b, 0, theirsLatent, 0, b.Length);
            double latentErr = RelRms(latent.Data, theirsLatent);
            double picture = PsnrOf("anima_run16");
            TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: {clock.Elapsed.TotalSeconds:F1} s; control picture {control:F1} dB; final latent {latentErr:E2} relative RMS vs ComfyUI's; picture {picture:F1} dB");
            Assert.That(control, Is.GreaterThan(60), "the control picture (Canny, invert, resize) is ComfyUI's");
            Assert.That(latentErr, Is.LessThan(1e-2));
            Assert.That(picture, Is.GreaterThan(35));
        }
        finally { InputFiles.Store = saved; }
    }

    const string NeedsDepth = "Needs SPAWNGEN_MODELS_ROOT with anima-base-v1.0, model_patches/anima-lllite-depth-1, geometry_estimation/depth_anything_3_mono_large and a GPU.";

    /// <summary>
    /// The image_anima_lllite_depth_control_to_image template graph as the template wires it (Load Image -> Resize "scale total pixels" -> Run / Render
    /// Depth Anything 3 (depth, v2_style) -> Preview Image -> Get Image Size -> Apply Anima LLLite with anima-lllite-depth-1, no mask), turbo off, 0.25 MP,
    /// 4 steps cfg 4 seed 42, as ComfyUI ran it (run 20, Fixtures/anima/depth). ComfyUI's v2_style bounds are sampled at random, so the graph runs twice:
    /// with ComfyUI's own render PROVIDED (ExecutionOptions.ProvidedOutputs) the rest is checked call by call and end to end; with SpawnGen's render the
    /// picture is reported against ComfyUI's (the sampling noise of the depth picture carried through).
    /// </summary>
    [Test, Explicit(NeedsDepth)]
    public async Task The_LLLite_depth_template_graph_matches_ComfyUI()
    {
        var root = Root();
        string dir = Path.Combine(Dir, "depth"), lllite = Path.Combine(Dir, "lllite");
        var store = new MemoryInputStore();
        await store.SaveAsync("compositor-a.png", File.ReadAllBytes(Path.Combine(lllite, "compositor-a.png")));
        var saved = InputFiles.Store;
        InputFiles.Store = store;
        float[] R(string pat) { var bb = File.ReadAllBytes(Directory.GetFiles(dir, pat).Single()); var dd = new float[bb.Length / 4]; Buffer.BlockCopy(bb, 0, dd, 0, bb.Length); return dd; }
        try
        {
            PromptGraph Graph(string prefix)
            {
                var g = new PromptGraph();
                PromptInput L(string id, int slot = 0) => PromptInput.Link(id, slot);
                g.Add("91", "LoadImage", ("image", "compositor-a.png"));
                g.Add("693", "ResizeImageMaskNode", ("input", L("91")), ("resize_type", "scale total pixels"), ("resize_type.megapixels", 0.25), ("scale_method", "lanczos"));
                g.Add("m", "LoadDA3Model", ("model_name", "depth_anything_3_mono_large.safetensors"), ("weight_dtype", "default"));
                g.Add("688", "DA3Inference", ("da3_model", L("m")), ("image", L("693")), ("resolution", 504L), ("resize_method", "upper_bound_resize"), ("mode", "mono"));
                g.Add("687", "DA3Render", ("da3_geometry", L("688")), ("output", "depth"), ("output.normalization", "v2_style"), ("output.apply_sky_clip", false));
                g.Add("92", "PreviewImage", ("images", L("687")));
                g.Add("76", "GetImageSize", ("image", L("92")));
                g.Add("78", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
                g.Add("79", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
                g.Add("81", "EmptyLatentImage", ("width", L("76")), ("height", L("76", 1)), ("batch_size", 1L));
                g.Add("82", "CLIPTextEncode", ("clip", L("78")), ("text", "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"));
                g.Add("84", "CLIPTextEncode", ("clip", L("78")), ("text", "a girl with red eyes, anime"));
                g.Add("85", "UNETLoader", ("unet_name", "anima-base-v1.0.safetensors"), ("weight_dtype", "default"));
                g.Add("86", "ModelPatchLoader", ("name", "anima-lllite-depth-1.safetensors"));
                g.Add("87", "AnimaLLLiteApply", ("model", L("85")), ("model_patch", L("86")), ("image", L("92")), ("strength", 1.0), ("start_percent", 0.0), ("end_percent", 1.0));
                g.Add("106", "KSampler", ("model", L("87")), ("positive", L("84")), ("negative", L("82")), ("latent_image", L("81")), ("seed", 42L), ("steps", 4L),
                    ("cfg", 4.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
                g.Add("105", "VAEDecode", ("samples", L("106")), ("vae", L("79")));
                g.Add("46", "SaveImage", ("images", L("105")), ("filename_prefix", prefix));
                return g;
            }
            double Psnr(string outDir, string prefix)
            {
                var ours = PngReader.Decode(File.ReadAllBytes(Directory.GetFiles(outDir, prefix + "_*.png").Single()));
                var theirs = PngReader.Decode(File.ReadAllBytes(Directory.GetFiles(dir, "anima_run20_*.png").Single()));
                double mse = 0;
                for (int i = 0; i < ours.Data.Length; i++) { double d = ours.Data[i] - theirs.Data[i]; mse += d * d; }
                return 10 * Math.Log10(ours.Data.Length / mse);
            }
            var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "anima_out", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(outDir);
            ModelFolders.Scan(root!);
            using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
            var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));

            // 1. ComfyUI's own depth picture provided: the LLLite, the sampler and the decode checked exactly
            var comfyRender = new ImageBatch(1, 512, 512, 3, R("render_value_*.raw"));
            var capture = new Capture();
            await executor.ExecuteAsync(Graph("depth_provided"), new ExecutionOptions { ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["687"] = new NodeOutputs([comfyRender], null) } }, capture);
            var model = (ModelHandle)capture.Outputs["87"].Values[0]!;
            var pos = ((Conditioning)capture.Outputs["84"].Values[0]!).Entries[0];
            var neg = ((Conditioning)capture.Outputs["82"].Values[0]!).Entries[0];
            double worstCall = 0;
            var perCall = new List<string>();
            using (var urun = model.Model.BeginRun(runtime.Accelerator))
                for (int call = 0; call < 4; call++)
                {
                    var xin = R($"call_{call}_input_*.raw"); var xout = R($"call_{call}_output_*.raw"); float sg = R($"call_{call}_timestep_*.raw")[0];
                    int n = xin.Length / 2;
                    var x0 = xin[..n];
                    var opts = (model.Patches.UNet ?? UNetOptions.None).At(sg);
                    foreach (var (name, e, row) in new[] { ("n", neg, 0), ("p", pos, 1) })
                    {
                        var v = await urun.PredictAsync(x0, 64, 64, sg, e, null, opts, null, CancellationToken.None);
                        var den = x0.Select((xi, i) => xi - sg * v[i]).ToArray();
                        double err = RelRms(den, xout[(row * n)..((row + 1) * n)]);
                        worstCall = Math.Max(worstCall, err);
                        perCall.Add($"{call}{name} {err:E1}");
                    }
                }
            var latent = (LatentBatch)capture.Outputs["106"].Values[0]!;
            await latent.ToHostAsync();
            double latentErr = RelRms(latent.Data, R("out_samples_*.raw"));
            double providedPsnr = Psnr(outDir, "depth_provided");

            // 2. SpawnGen's own depth picture (its exact quantiles against ComfyUI's sampled ones)
            var own = await executor.ExecuteAsync(Graph("depth_own"), null, new Capture());
            double ownPsnr = Psnr(outDir, "depth_own");
            // the same executor ran the provided picture first: this run must sample its own depth picture, not reuse that run's cache
            // (before the 2026-11-30 provided-signature fix it did, and reported the provided run's 74.5 dB here)
            Assert.That(own.Executed, Does.Contain("106").And.Contain("687"), "the own depth picture is rendered and sampled, not taken from the provided run's cache");
            TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: ComfyUI's depth picture provided: calls {string.Join(", ", perCall)}; final latent {latentErr:E2}, picture {providedPsnr:F1} dB; SpawnGen's own depth picture: {ownPsnr:F1} dB");
            Assert.That(worstCall, Is.LessThan(1e-4), "each model call is ComfyUI's");
            Assert.That(latentErr, Is.LessThan(1e-2));
            Assert.That(providedPsnr, Is.GreaterThan(35));
            Assert.That(ownPsnr, Is.GreaterThan(30), "with SpawnGen's own depth picture (ComfyUI's is sampled)");
        }
        finally { InputFiles.Store = saved; }
    }

    /// <summary>The preview template graph (its 1024 x 1024 and 30 steps cut to 512 x 512 and 4) as ComfyUI ran it: the final latent and the picture.</summary>
    [Test, Explicit(Needs)]
    public async Task The_template_graph_matches_ComfyUI()
    {
        var root = Root();
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "anima_out", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(outDir);
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var executor = new PromptExecutor(Registry(), new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
        var g = new PromptGraph();
        g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
        g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
        g.Add("vae", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
        g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
        g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Negative));
        g.Add("latent", "EmptyLatentImage", ("width", 512L), ("height", 512L), ("batch_size", 1L));
        g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
            ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 4L), ("cfg", 4.0), ("sampler_name", "er_sde"),
            ("scheduler", "simple"), ("denoise", 1.0));
        g.Add("dec", "VAEDecode", ("samples", PromptInput.Link("ks")), ("vae", PromptInput.Link("vae")));
        g.Add("save", "SaveImage", ("images", PromptInput.Link("dec")), ("filename_prefix", "anima"));
        var capture = new Capture();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        await executor.ExecuteAsync(g, null, capture);
        var seconds = clock.Elapsed.TotalSeconds;
        var latent = (LatentBatch)capture.Outputs["ks"].Values[0]!;
        Assert.That(latent.Shape, Is.EqualTo(new[] { 1, 16, 1, 64, 64 }));
        double latentErr = RelRms(latent.Data, Raw("out_samples_f32_1x16x1x64x64.raw"));
        var ours = PngReader.Decode(File.ReadAllBytes(Directory.GetFiles(outDir, "anima_*.png").Single()));
        var theirs = PngReader.Decode(File.ReadAllBytes(Path.Combine(Dir, "comfyui_picture_512.png")));
        double mse = 0;
        for (int i = 0; i < ours.Data.Length; i++) { double d = ours.Data[i] - theirs.Data[i]; mse += d * d; }
        double psnr = 10 * Math.Log10(ours.Data.Length / mse);
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: {seconds:F1} s; final latent {latentErr:E2} relative RMS vs ComfyUI's; picture {psnr:F1} dB; {outDir}");
        Assert.That(latentErr, Is.LessThan(1e-2));
        Assert.That(psnr, Is.GreaterThan(35));
    }
}
