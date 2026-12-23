using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// An engine that keeps models by budget (the server, a page with a memory budget) drops every cached result that may hold a model at the start of each prompt
/// (<see cref="PromptExecutor.ReacquireModels"/>). Results that are only numbers stay: found 2026-12-23, a Curve Editor's histogram was gone after a second, cached
/// run on the server, because the engine took a curve and a histogram for possible models.
/// </summary>
public class CachedDataTests
{
    sealed class Ui : IExecutionObserver
    {
        public List<string> Shown { get; } = [];
        public void OnNodeCachedUi(string nodeId, NodeOutputs outputs) => Shown.Add(nodeId + ":" + string.Join(",", outputs.Ui!.Keys));
    }

    static PromptExecutor Executor() => new(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(MlRuntime).Assembly)) { ReacquireModels = () => true };

    static PromptInput L(string id, int output = 0) => PromptInput.Link(id, output);

    [Test]
    public async Task The_curve_editors_histogram_shows_again_after_a_cached_run()
    {
        PromptGraph Graph() => PromptJson.Parse("""
            { "1": { "class_type": "EmptyImage", "inputs": { "width": 16, "height": 16, "batch_size": 1, "color": 4227264 } },
              "2": { "class_type": "ImageHistogram", "inputs": { "image": ["1", 0] } },
              "3": { "class_type": "CurveEditor", "inputs": { "curve": { "points": [[0, 0], [1, 1]], "interpolation": "linear" }, "histogram": ["2", 0] } },
              "4": { "class_type": "PreviewAny", "inputs": { "source": ["3", 0] } } }
            """);
        var executor = Executor();
        Assert.That((await executor.ExecuteAsync(Graph())).Executed, Is.EquivalentTo(new[] { "1", "2", "3", "4" }));
        foreach (var run in new[] { "second", "third" })
        {
            var ui = new Ui();
            var r = await executor.ExecuteAsync(Graph(), observer: ui);
            Assert.That(r.Executed, Is.Empty, $"{run} run: everything is cached");
            Assert.That(ui.Shown, Is.EqualTo(new[] { "4:text", "3:histogram" }), $"{run} run: as ComfyUI sends them");
        }
    }

    [Test]
    public async Task Numbers_stay_cached_when_a_node_behind_them_changes()
    {
        PromptGraph Graph(long step)
        {
            var g = new PromptGraph();
            g.Add("1", "KarrasScheduler", ("steps", 8L), ("sigma_max", 14.6), ("sigma_min", 0.03), ("rho", 7.0));
            g.Add("2", "SplitSigmas", ("sigmas", L("1")), ("step", step));
            g.Add("3", "PreviewAny", ("source", L("2")));
            g.Add("11", "PrimitiveBoundingBox", ("x", 1L), ("y", 2L), ("width", 30L), ("height", 40L));
            g.Add("12", "PreviewAny", ("source", L("11")));
            g.Add("13", "ComfySwitchNode", ("switch", step == 2), ("on_true", L("11")), ("on_false", L("11")));
            g.Add("14", "PreviewAny", ("source", L("13")));
            return g;
        }
        var executor = Executor();
        await executor.ExecuteAsync(Graph(2));
        var r = await executor.ExecuteAsync(Graph(3));
        Assert.That(r.Executed, Is.EquivalentTo(new[] { "2", "3", "13", "14" }), "only what changed, not the sigmas or the box");
    }
}
