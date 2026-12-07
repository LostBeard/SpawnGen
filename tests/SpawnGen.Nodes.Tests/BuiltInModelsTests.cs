using SpawnDev.ILGPU.ML.Hub;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// BuiltInModels' file lists (what the hive names a one-node model's slice by) against the files the library really opens: each node runs on
/// the GPU through a model source that records every file opened, and the two lists must be the same. A list that drifts from the library
/// would name a slice by the wrong weights.
/// </summary>
public class BuiltInModelsTests
{
    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    /// <summary>Forwards to <paramref name="inner"/> and records each (repo, file) opened or fetched.</summary>
    sealed class RecordingModelSource(IModelSource inner) : IModelSource
    {
        public HashSet<(string Repo, string File)> Opened { get; } = [];
        public Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        {
            lock (Opened) Opened.Add((repoId, filePath));
            return inner.OpenAsync(repoId, filePath, cancellationToken);
        }
        public Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        {
            lock (Opened) Opened.Add((repoId, filePath));
            return inner.FetchBytesAsync(repoId, filePath, cancellationToken);
        }
        public Task<long?> GetSizeAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => inner.GetSizeAsync(repoId, filePath, cancellationToken);
        public Task<string?> GetContentIdAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => inner.GetContentIdAsync(repoId, filePath, cancellationToken);
    }

    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(LtxVideo).Assembly);

    static IEnumerable<TestCaseData> Cases()
    {
        PromptGraph Ltx(bool upscale, bool start)
        {
            var g = new PromptGraph();
            if (start) g.Add("pic", "EmptyImage", ("width", 256L), ("height", 256L), ("batch_size", 1L), ("color", 0x886644L));
            var inputs = new List<(string, object?)> { ("prompt", "a red apple on a table"), ("width", 256L), ("height", 192L), ("length", 9L), ("frame_rate", 24.0),
                ("seed", 1L), ("upscale", upscale), ("precision", "q8") };
            if (start) inputs.Add(("start_image", PromptInput.Link("pic")));
            g.Add("m", "LtxVideo", [.. inputs]);
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("m")));
            return g;
        }
        PromptGraph Flux(string weights, bool reference)
        {
            var g = new PromptGraph();
            var inputs = new List<(string, object?)> { ("prompt", "a red apple on a table"), ("width", 256L), ("height", 256L), ("steps", 1L), ("seed", 1L),
                ("batch_size", 1L), ("weights", weights) };
            if (reference)
            {
                g.Add("pic", "EmptyImage", ("width", 256L), ("height", 256L), ("batch_size", 1L), ("color", 0x886644L));
                inputs.Add(("reference_images", PromptInput.Link("pic")));
            }
            g.Add("m", "Flux2Klein", [.. inputs]);
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("m")));
            return g;
        }
        yield return new TestCaseData((Func<PromptGraph>)(() => Ltx(false, false))).SetName("LtxVideo, text to video");
        yield return new TestCaseData((Func<PromptGraph>)(() => Ltx(true, true))).SetName("LtxVideo, start picture and upscale");
        yield return new TestCaseData((Func<PromptGraph>)(() => Flux("4-bit", false))).SetName("Flux2Klein, 4-bit");
        yield return new TestCaseData((Func<PromptGraph>)(() => Flux("4-bit", true))).SetName("Flux2Klein, 4-bit with a reference picture");
        yield return new TestCaseData((Func<PromptGraph>)(() => Flux("8-bit", false))).SetName("Flux2Klein, 8-bit");
    }

    [TestCaseSource(nameof(Cases)), Explicit("Needs SPAWNGEN_MODELS_ROOT, a GPU and each model's files (downloaded on first use).")]
    public async Task The_listed_files_are_the_files_the_library_opens(Func<PromptGraph> make)
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        var source = new RecordingModelSource(new DesktopModelSource(root!, MlRuntime.RepoFolders));
        using var runtime = new MlRuntime(source);
        var graph = make();
        await new PromptExecutor(Registry(), new Services(runtime)).ExecuteAsync(graph, new ExecutionOptions { OutputNodeIds = ["out"] });
        var listed = BuiltInModels.FilesOf(graph.Nodes["m"]).ToHashSet();
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name}: opened\n  " + string.Join("\n  ", source.Opened.OrderBy(f => f.File)));
        Assert.That(listed, Is.EquivalentTo(source.Opened), "BuiltInModels lists exactly the files the run opened");
    }
}
