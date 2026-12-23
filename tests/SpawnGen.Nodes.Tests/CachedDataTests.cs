using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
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

    /// <summary>Stands for a node that works for minutes (a voice, a video, a 3D model) and counts how often it did.</summary>
    [Node("SlowResults", OutputTypes = ["AUDIO", "VIDEO", "FILE_3D"], OutputNames = ["audio", "video", "model"])]
    public sealed class SlowResults
    {
        public static int Runs;

        public (AudioClip, VideoClip, Model3D) Execute(long seed)
        {
            Runs++;
            var sound = AudioClip.Mono([0.1f, 0.2f, (float)seed], 48000);
            return (sound, new VideoClip(new ImageBatch(2, 4, 4), 24, sound), new Model3D([1, 2, 3]));
        }
    }

    /// <summary>Stands for a save node: the file name changes, nothing before it.</summary>
    [Node("NamesAFile")]
    public sealed class NamesAFile
    {
        public string Execute([Input(Type = "*")] object result, string name) => name + ":" + result switch
        {
            AudioClip a => $"{a.Length} samples",
            VideoClip v => $"{v.Frames.Batch} frames of {v.Frames.Data.Length} values",
            Model3D m => $"{m.Bytes.Length} bytes",
            _ => result.GetType().Name,
        };
    }

    [Test]
    public async Task A_voice_a_video_and_a_3D_model_are_not_made_again_for_a_new_file_name()
    {
        static PromptGraph Graph(string name, long seed = 7)
        {
            var g = new PromptGraph();
            g.Add("1", "SlowResults", ("seed", seed));
            for (int o = 0; o < 3; o++)
            {
                g.Add($"{2 + o}", "NamesAFile", ("result", L("1", o)), ("name", name));
                g.Add($"{12 + o}", "PreviewAny", ("source", L($"{2 + o}")));
            }
            return g;
        }
        static string Shown(ExecutionResult r, string id) => ((IEnumerable<string>)r.Outputs[id].Ui!["text"]!).Single();

        SlowResults.Runs = 0;
        var executor = new PromptExecutor(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).Add<SlowResults>().Add<NamesAFile>()) { ReacquireModels = () => true };
        await executor.ExecuteAsync(Graph("first"));
        var r = await executor.ExecuteAsync(Graph("second"));
        Assert.That(SlowResults.Runs, Is.EqualTo(1), "the slow node's results are still there");
        // and they are whole: the video's frames were not freed with the first run
        Assert.That(new[] { "12", "13", "14" }.Select(id => Shown(r, id)), Is.EqualTo(new[] { "second:3 samples", "second:2 frames of 96 values", "second:3 bytes" }));
        await executor.ExecuteAsync(Graph("second", seed: 8));
        Assert.That(SlowResults.Runs, Is.EqualTo(2), "another seed is another result");
    }
}
