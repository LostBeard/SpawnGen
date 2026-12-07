using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// 2026-12-07, the settings harness: Save Audio (advanced) after an mp3 run, with only the format changed to opus, ran nothing ("run: 1 ms") and
/// saved no file. A changed format must run the node again and save the new kind of file. Also times the encodes (the mp3 one took 55 s in the
/// browser for a few seconds of speech).
/// </summary>
public class SaveAudioFormatChangeTests
{
    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    [Test]
    public async Task Changing_only_the_format_runs_the_save_again_and_writes_that_format()
    {
        using var runtime = new SpawnGen.Nodes.ML.MlRuntime(new SpawnGen.Nodes.ML.FolderModelSource(Path.GetTempPath()));
        SpawnGen.Nodes.ML.CodecsAudio.Install(() => Task.FromResult(runtime.Accelerator));
        TestContext.Out.WriteLine(runtime.Accelerator.Name);
        var store = new MemoryResultStore();
        var executor = new PromptExecutor(new NodeRegistry().AddAssembly(typeof(SaveAudio).Assembly), new Services(store));
        PromptGraph Graph(string format)
        {
            var g = new PromptGraph();
            g.Add("1", "EmptyAudio", ("duration", 3.0), ("sample_rate", 24000L), ("channels", 1L));
            g.Add("2", "SaveAudioAdvanced", ("audio", PromptInput.Link("1")), ("filename_prefix", "speech"), ("format", format));
            return g;
        }
        var report = new List<string>();
        foreach (var format in new[] { "flac", "mp3", "opus" })
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var run = await executor.ExecuteAsync(Graph(format), new ExecutionOptions { OutputNodeIds = ["2"] });
            report.Add($"{format}: {clock.ElapsedMilliseconds} ms, ran {string.Join(",", run.Executed)}");
            Assert.That(run.Executed, Does.Contain("2"), $"{format}: the save ran again");
            var file = ((System.Collections.IEnumerable)run.Outputs["2"].Ui!["audio"]!).Cast<object>().Single();
            Assert.That(file.ToString(), Does.Contain("." + format), $"{format}: {file}");
        }
        TestContext.Out.WriteLine(string.Join("\n", report));
    }
}
