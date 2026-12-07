using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// FLUX.2 Klein's pictures stay on the device (ML 5.8.59: DeviceImage, Flux2ReferenceImage.FromDevice; TJ 2026-12-07: no bulk data through the
/// .NET heap). A batch of two comes out as one device buffer (merged on the device), its second picture equal bit for bit to a run of one with
/// that seed (the merge keeps the order); a reference picture with alpha goes in from the device (made RGB in a kernel) and gives a picture.
/// </summary>
public class FluxDevicePicturesTests
{
    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(LtxVideo).Assembly);

    static PromptGraph Flux(long seed, long batch, bool reference)
    {
        var g = new PromptGraph();
        var inputs = new List<(string, object?)> { ("prompt", "a red apple on a wooden table"), ("width", 256L), ("height", 256L), ("steps", 2L), ("seed", seed),
            ("batch_size", batch), ("weights", "4-bit") };
        if (reference)
        {
            g.Add("pic", "EmptyImage", ("width", 192L), ("height", 160L), ("batch_size", 1L), ("color", 0x3366CCL));
            g.Add("rgba", "JoinImageWithAlpha", ("image", PromptInput.Link("pic")), ("alpha", PromptInput.Link("mask")));
            g.Add("mask", "SolidMask", ("value", 0.5), ("width", 192L), ("height", 160L));
            inputs.Add(("reference_images", PromptInput.Link("rgba")));
        }
        g.Add("m", "Flux2Klein", [.. inputs]);
        return g;
    }

    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU and the FLUX.2 Klein 4-bit files (~4.6 GB, downloaded on first use).")]
    public async Task A_batch_comes_out_on_the_device_in_order_and_a_reference_goes_in_from_the_device()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var executor = new PromptExecutor(Registry(), new Services(runtime));
        async Task<ImageBatch> Run(PromptGraph g) => (ImageBatch)(await executor.ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["m"] })).Outputs["m"].Values[0]!;

        var two = await Run(Flux(7, 2, false));
        Assert.That((two.Batch, two.Height, two.Width, two.Channels), Is.EqualTo((2, 256, 256, 3)));
        Assert.That(two.OnDevice && !two.OnHost && !two.IsSplit, Is.True, "one device buffer, nothing on the host");
        var one = await Run(Flux(8, 1, false));
        await two.ToHostAsync(); await one.ToHostAsync();
        int n = 256 * 256 * 3;
        Assert.That(two.Data.AsSpan(n, n).SequenceEqual(one.Data), Is.True, "the batch's second picture is the seed + 1 picture, bit for bit");
        Assert.That(two.Data.Max(), Is.LessThanOrEqualTo(1f));
        Assert.That(two.Data.Min(), Is.GreaterThanOrEqualTo(0f));
        double mean = two.Data.Average(), sd = Math.Sqrt(two.Data.Average(v => (v - mean) * (v - mean)));
        Assert.That(sd, Is.GreaterThan(0.02), "a picture, not one colour");

        var edited = await Run(Flux(7, 1, true));
        Assert.That((edited.Batch, edited.Channels), Is.EqualTo((1, 3)), "an RGBA reference goes in and a picture comes out");
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: batch sd {sd:F3}; edited {edited.Width}x{edited.Height}");
    }
}
