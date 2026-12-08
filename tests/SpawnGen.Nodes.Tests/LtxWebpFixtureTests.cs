using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// Writes the first five frames of the LTX t2v Example's clip (512x352, seed 42, q8, CUDA) as little-endian float32 [5, 352, 512, 3], for the
/// real-clip Save Animated WEBP fixture (Fixtures/codecs/make_save_webp.py --frames): long clips with blended sub-frames carry ALPH chunks, which
/// the 48x32 fixture never exercised (Geordi, 2026-12-08).
/// </summary>
public class LtxWebpFixtureTests
{
    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    [Test, Explicit("Writes a fixture; needs SPAWNGEN_MODELS_ROOT, a GPU and the LTX-Video q8 files.")]
    public async Task Write_the_ltx_clips_first_frames()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        var repo = new DirectoryInfo(TestContext.CurrentContext.TestDirectory);
        while (!File.Exists(Path.Combine(repo.FullName, "SpawnGen.slnx"))) repo = repo.Parent!;
        var g = PromptJson.Parse(File.ReadAllText(Path.Combine(repo.FullName, "src", "SpawnGen.Studio", "wwwroot", "examples", "ltx-video-t2v.json")));
        using var runtime = new MlRuntime(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        var run = await new PromptExecutor(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(LtxVideo).Assembly), new Services(runtime))
            .ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["1"] });
        var clip = (ImageBatch)run.Outputs["1"].Values[0]!;
        await clip.ToHostAsync();
        // LTX_FRAMES_ALL=<file>: every frame to that file instead (for a library owner's measurements, not the fixture)
        var all = Environment.GetEnvironmentVariable("LTX_FRAMES_ALL");
        int n = string.IsNullOrEmpty(all) ? 5 : clip.Batch, item = clip.Height * clip.Width * 3;
        var bytes = new byte[n * item * 4];
        Buffer.BlockCopy(clip.Data, 0, bytes, 0, bytes.Length);
        var path = string.IsNullOrEmpty(all) ? Path.Combine(repo.FullName, "tests", "SpawnGen.Nodes.Tests", "Fixtures", "codecs", "save_webp", "ltx_frames.f32") : all;
        File.WriteAllBytes(path, bytes);
        TestContext.Out.WriteLine($"{clip.Batch} frames {clip.Width}x{clip.Height}; wrote the first {n} to {path}");
        Assert.That((clip.Width, clip.Height), Is.EqualTo((512, 352)));
    }
}
