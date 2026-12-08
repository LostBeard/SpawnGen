using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// The SD 1.5 Example at the settings harness's large case (768x768, batch 2, its 20 steps dpmpp_2m karras, cfg 7) on the desktop GPU, timed:
/// the comparison for the browser's 1193 s on the same RTX 2060 (2026-12-07). Writes sd15_large_run.txt.
/// </summary>
public class Sd15LargeTimingTests
{
    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU and the SD 1.5 ONNX files (~4.4 GB, downloaded on first use).")]
    public async Task The_sd15_example_at_768_batch_2_on_the_desktop_gpu()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        var repo = new DirectoryInfo(TestContext.CurrentContext.TestDirectory);
        while (!File.Exists(Path.Combine(repo.FullName, "SpawnGen.slnx"))) repo = repo.Parent!;
        var g = PromptJson.Parse(File.ReadAllText(Path.Combine(repo.FullName, "src", "SpawnGen.Studio", "wwwroot", "examples", "txt2img-sd15.json")));
        g.Add("4", "EmptyLatentImage", ("width", 768L), ("height", 768L), ("batch_size", 2L));
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var outDir = Path.Combine(TestContext.CurrentContext.WorkDirectory, "sd15_large_out");
        Directory.CreateDirectory(outDir);
        var executor = new PromptExecutor(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly),
            new Services(runtime, new OutputOptions { Directory = outDir, TempDirectory = outDir }));
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var run = await executor.ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["7", "6"] });
        var cold = clock.Elapsed.TotalSeconds;
        var images = (ImageBatch)run.Outputs["6"].Values[0]!;
        var report = $"{runtime.Accelerator.Name} ({runtime.Accelerator.AcceleratorType}): SD 1.5 768x768 batch 2, 20 steps: {cold:F0} s (incl. load), {images.Batch} pictures";
        File.WriteAllText(Path.Combine(TestContext.CurrentContext.WorkDirectory, "sd15_large_run.txt"), report);
        TestContext.Out.WriteLine(report);
        Assert.That((images.Batch, images.Width, images.Height), Is.EqualTo((2, 768, 768)));
    }
}
