using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// Depth Anything 3 (Load Depth Anything 3 -> Run Depth Anything 3 -> Render Depth Anything 3) against ComfyUI, runs 17 / 18 / 19
/// (Fixtures/da3: queue_run17.py / 18 / 19; mono, 504, upper_bound_resize): the geometry (depth, sky) and every render branch. Grey renders are
/// stored as one channel; the 768 x 768 ones as rows 64..191 (48% sky). v2_style is bounded by ComfyUI's own sampling noise (its 1% / 99%
/// bounds come from a random sample: two of its renders of one depth differ by up to 7e-4); everything else is exact to float rounding.
/// </summary>
public class Da3Tests
{
    const string Needs = "Needs SPAWNGEN_MODELS_ROOT with geometry_estimation/depth_anything_3_mono_large.safetensors and a GPU.";
    static string Dir => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "da3");
    static string Lllite => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "anima", "lllite");

    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly);

    static float[] Fixture(string prefix)
    {
        var b = File.ReadAllBytes(Directory.GetFiles(Dir, prefix + "_f32_*.raw").Single());
        var d = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, d, 0, b.Length);
        return d;
    }

    static double RelRms(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    static double MaxAbs(float[] a, float[] b) => Enumerable.Range(0, a.Length).Max(i => Math.Abs(a[i] - b[i]));

    /// <summary>The render's channel 0 (a grey one), or all three, optionally rows [r0, r1).</summary>
    static float[] Take(ImageBatch img, bool grey, int r0 = 0, int r1 = -1)
    {
        if (r1 < 0) r1 = img.Height;
        var o = new List<float>();
        for (int y = r0; y < r1; y++)
            for (int x = 0; x < img.Width; x++)
                for (int c = 0; c < (grey ? 1 : 3); c++) o.Add(img.Data[(y * img.Width + x) * img.Channels + c]);
        return [.. o];
    }

    static async Task<Dictionary<string, object?>> RunAsync(string picture, (string Id, (string Name, object? Value)[] Inputs)[] renders, bool scaleTo600x392 = false)
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root) || !Directory.Exists(root)) Assert.Ignore(Needs);
        ModelFolders.Scan(root);
        var store = new MemoryInputStore();
        await store.SaveAsync(picture, File.ReadAllBytes(File.Exists(Path.Combine(Dir, picture)) ? Path.Combine(Dir, picture) : Path.Combine(Lllite, picture)));
        var saved = InputFiles.Store;
        InputFiles.Store = store;
        try
        {
            using var runtime = new MlRuntime(new DesktopModelSource(root, MlRuntime.RepoFolders));
            var g = new PromptGraph();
            g.Add("img", "LoadImage", ("image", picture));
            string src = "img";
            if (scaleTo600x392)
            {
                g.Add("scale", "ImageScale", ("image", PromptInput.Link("img")), ("upscale_method", "bilinear"), ("width", 600L), ("height", 392L), ("crop", "disabled"));
                src = "scale";
            }
            g.Add("m", "LoadDA3Model", ("model_name", "depth_anything_3_mono_large.safetensors"), ("weight_dtype", "default"));
            g.Add("inf", "DA3Inference", ("da3_model", PromptInput.Link("m")), ("image", PromptInput.Link(src)), ("resolution", 504L),
                ("resize_method", "upper_bound_resize"), ("mode", "mono"));
            foreach (var (id, inputs) in renders)
                g.Add(id, "DA3Render", [("da3_geometry", PromptInput.Link("inf")), .. inputs]);
            var result = await new PromptExecutor(Registry(), new Services(runtime))
                .ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["inf", .. renders.Select(r => r.Id)] });
            var outputs = new Dictionary<string, object?>();
            var geometry = (Da3Geometry)result.Outputs["inf"].Values[0]!;
            await geometry.Depth.ToHostAsync();
            await geometry.Sky.ToHostAsync();
            outputs["depth"] = geometry.Depth.Data;
            outputs["sky"] = geometry.Sky.Data;
            foreach (var (id, _) in renders)
            {
                var img = (ImageBatch)result.Outputs[id].Values[0]!;
                await img.ToHostAsync();
                outputs[id] = img;
            }
            return outputs;
        }
        finally { InputFiles.Store = saved; }
    }

    static (string, object?)[] Depth(string norm, bool clip, bool colored = false) =>
        [("output", colored ? "depth_colored" : "depth"), ("output.normalization", norm), ("output.apply_sky_clip", clip)];

    /// <summary>Run 17: compositor-a.png (512 x 512, no sky): depth, sky, depth v2_style (the depth template's render), depth_colored v2.</summary>
    [Test, Explicit(Needs)]
    public async Task Run_17_geometry_and_renders_are_ComfyUIs()
    {
        var o = await RunAsync("compositor-a.png", [("v2", Depth("v2_style", false)), ("col", Depth("v2_style", false, colored: true))]);
        double depth = RelRms((float[])o["depth"]!, Fixture("r17_depth"));
        double v2 = MaxAbs(Take((ImageBatch)o["v2"]!, true), Fixture("r17_depth_v2_grey"));
        double col = MaxAbs(Take((ImageBatch)o["col"]!, false, 192, 320), Fixture("r17_depth_colored_v2_rows192_320"));
        TestContext.Out.WriteLine($"run 17: depth {depth:E2} rel RMS; v2 grey max {v2:E2}; colored v2 max {col:E2}");
        Assert.That(depth, Is.LessThan(1e-4));
        Assert.That(MaxAbs((float[])o["sky"]!, Fixture("r17_sky")), Is.LessThan(1e-3), "sky");
        Assert.That(v2, Is.LessThan(5e-3), "v2_style: ComfyUI's bounds are sampled");
        Assert.That(col, Is.LessThan(1e-2), "Turbo of v2_style");
    }

    /// <summary>Run 18 B: a template thumbnail bilinear-scaled to 600 x 392 (not 8-bit, not square, 18% sky): geometry and the grey renders.</summary>
    [Test, Explicit(Needs)]
    public async Task Run_18_non_square_sky_picture_is_ComfyUIs()
    {
        var o = await RunAsync("sky_cand_kandinsky.png",
            [("v2", Depth("v2_style", false)), ("v2c", Depth("v2_style", true)), ("mm", Depth("min_max", false)), ("skymask", [("output", "sky_mask"), ("output.colored", false)])],
            scaleTo600x392: true);
        double depth = RelRms((float[])o["depth"]!, Fixture("r18B_depth")), sky = RelRms((float[])o["sky"]!, Fixture("r18B_sky"));
        double v2 = MaxAbs(Take((ImageBatch)o["v2"]!, true), Fixture("r18B_depth_v2_grey"));
        double v2c = MaxAbs(Take((ImageBatch)o["v2c"]!, true), Fixture("r18B_depth_v2_skyclip_grey"));
        double mm = MaxAbs(Take((ImageBatch)o["mm"]!, true), Fixture("r18B_depth_minmax_grey"));
        double skyMask = MaxAbs(Take((ImageBatch)o["skymask"]!, true), Fixture("r18B_sky_mask_grey"));
        TestContext.Out.WriteLine($"run 18 B: depth {depth:E2}, sky {sky:E2} rel RMS; v2 {v2:E2}, v2 + sky clip {v2c:E2}, min_max {mm:E2}, sky mask {skyMask:E2} max");
        Assert.That(depth, Is.LessThan(1e-4));
        Assert.That(sky, Is.LessThan(1e-4));
        Assert.That(v2, Is.LessThan(5e-3));
        Assert.That(v2c, Is.LessThan(5e-3));
        Assert.That(mm, Is.LessThan(1e-3));
        Assert.That(skyMask, Is.LessThan(1e-3));
    }

    /// <summary>Runs 18 / 19 A: example.png (768 x 768, 20% sky), rows 64..191: min_max with the sky clip, the coloured sky mask, Turbo of min_max (with and without the clip).</summary>
    [Test, Explicit(Needs)]
    public async Task Runs_18_and_19_sky_clip_and_colour_maps_are_ComfyUIs()
    {
        var o = await RunAsync("example.png",
            [("mmc", Depth("min_max", true)), ("skyc", [("output", "sky_mask"), ("output.colored", true)]), ("cmm", Depth("min_max", false, colored: true)), ("cmmc", Depth("min_max", true, colored: true))]);
        double mmc = MaxAbs(Take((ImageBatch)o["mmc"]!, true, 64, 192), Fixture("r18A_depth_minmax_skyclip_grey_rows64_192"));
        double skyc = MaxAbs(Take((ImageBatch)o["skyc"]!, false, 64, 192), Fixture("r18A_sky_mask_colored_rows64_192"));
        double cmm = MaxAbs(Take((ImageBatch)o["cmm"]!, false, 64, 192), Fixture("r19A_depth_colored_minmax_rows64_192"));
        // with the clip, ComfyUI fills the sky from a SAMPLED 0.99 quantile: off the sky it is exact, on it within the sampling noise
        double cmmc = MaxAbs(Take((ImageBatch)o["cmmc"]!, false, 64, 192), Fixture("r19A_depth_colored_minmax_skyclip_rows64_192"));
        TestContext.Out.WriteLine($"runs 18 / 19 A: min_max + sky clip {mmc:E2}, coloured sky mask {skyc:E2}, Turbo min_max {cmm:E2}, + sky clip {cmmc:E2} max");
        Assert.That(mmc, Is.LessThan(5e-3));
        Assert.That(skyc, Is.LessThan(1e-3));
        Assert.That(cmm, Is.LessThan(1e-3));
        Assert.That(cmmc, Is.LessThan(1e-2));
    }

    sealed class BrowserRuntime : IMlRuntimeProvider
    {
        public Task<MlRuntime> GetAsync() => throw new InvalidOperationException("the browser's runtime provider was asked");
    }

    /// <summary>
    /// The browser registers no MlRuntime, only an IMlRuntimeProvider: both nodes must ask it (the first deploy read the MlRuntime service
    /// directly and failed in the browser with a NullReferenceException, while every desktop test passed).
    /// </summary>
    [Test]
    public void The_nodes_reach_the_GPU_through_the_browsers_runtime_provider()
    {
        var services = new Services(new BrowserRuntime());
        var geometry = new Da3Geometry(new MaskBatch(1, 2, 2), new MaskBatch(1, 2, 2), new ImageBatch(1, 2, 2, 3));
        Assert.That(async () => await new DA3Inference().ExecuteAsync(new Da3ModelHandle("m", "repo", "file"), new ImageBatch(1, 2, 2, 3), services),
            Throws.InvalidOperationException.With.Message.EqualTo("the browser's runtime provider was asked"));
        Assert.That(async () => await new DA3Render().ExecuteAsync(geometry, services, new DynamicChoice("depth", new Dictionary<string, object?> { ["normalization"] = "v2_style" })),
            Throws.InvalidOperationException.With.Message.EqualTo("the browser's runtime provider was asked"));
    }

    /// <summary>What is not measured is refused, with ComfyUI's own message where it has one.</summary>
    [Test]
    public void Unmeasured_choices_are_refused()
    {
        var render = new DA3Render();
        var geometry = new Da3Geometry(new MaskBatch(1, 2, 2), new MaskBatch(1, 2, 2), new ImageBatch(1, 2, 2, 3));
        Assert.That(() => new LoadDA3Model().Execute("x.safetensors", "fp16"), Throws.TypeOf<NotSupportedException>());
        Assert.That(async () => await render.ExecuteAsync(geometry, new Services(), new DynamicChoice("confidence", new Dictionary<string, object?> { ["colored"] = false })),
            Throws.TypeOf<NotSupportedException>().With.Message.EqualTo("da3_geometry has no confidence output; run with Small/Base models."));
        Assert.That(async () => await render.ExecuteAsync(geometry, new Services(), new DynamicChoice("depth", new Dictionary<string, object?> { ["normalization"] = "raw" })),
            Throws.TypeOf<NotSupportedException>());
    }
}
