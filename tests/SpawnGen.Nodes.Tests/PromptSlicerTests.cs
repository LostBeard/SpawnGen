using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// The subgraph slicer (docs/PLANS.md, SpawnDev.Hive): a node and its upstream cut out as a prompt of its own, run on a second executor, its
/// outputs handed back to the whole prompt as provided outputs. The whole prompt then gives the same bytes as a plain run, and nothing upstream
/// of the provided node runs there.
/// </summary>
public class PromptSlicerTests
{
    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);

    // color picture -> blur -> invert -> (blur again) -> preview as text; the slice point is the invert.
    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 24L), ("height", 16L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("blur", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.7));
        g.Add("inv", "ImageInvert", ("image", PromptInput.Link("blur")));
        g.Add("blur2", "ImageBlur", ("image", PromptInput.Link("inv")), ("blur_radius", 2L), ("sigma", 0.9));
        g.Add("side", "EmptyImage", ("width", 8L), ("height", 8L), ("batch_size", 1L), ("color", 0L));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("blur2")));
        return g;
    }

    [Test]
    public void The_slice_is_the_node_and_everything_it_reads_from()
    {
        var g = Whole();
        var slice = PromptSlicer.Upstream(g, "inv");
        Assert.That(slice.Nodes.Keys.Order(), Is.EqualTo(new[] { "blur", "inv", "pic" }), "downstream and unrelated nodes stay out");
        Assert.That(slice.Nodes["blur"].Inputs["blur_radius"].Literal, Is.EqualTo(3L));
        Assert.That(slice.Nodes["inv"].Inputs["image"].NodeId, Is.EqualTo("blur"), "links keep their ids");
        Assert.That(PromptSlicer.Readers(g, "inv"), Is.EqualTo(new[] { "blur2" }));
        Assert.That(() => PromptSlicer.Upstream(g, "nope"), Throws.ArgumentException);
        // The slice travels as ComfyUI API JSON and comes back the same.
        Assert.That(PromptJson.ToJson(PromptJson.Parse(PromptJson.ToJson(slice))), Is.EqualTo(PromptJson.ToJson(slice)));
    }

    [Test]
    public async Task A_slice_run_elsewhere_and_spliced_back_gives_the_whole_prompts_bytes()
    {
        var registry = Registry();
        var plain = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "blur2"] });

        // The slice on a second executor (another device, in the hive); only the cut node's outputs come back.
        var slice = PromptSlicer.Upstream(Whole(), "inv");
        var remote = await new PromptExecutor(registry).ExecuteAsync(PromptJson.Parse(PromptJson.ToJson(slice)), new ExecutionOptions { OutputNodeIds = ["inv"] });

        // The whole prompt on a third executor with the cut node's outputs provided.
        var spliced = await new PromptExecutor(registry).ExecuteAsync(Whole(),
            new ExecutionOptions { OutputNodeIds = ["out", "blur2"], ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["inv"] = remote.Outputs["inv"] } });

        var want = (ImageBatch)plain.Outputs["blur2"].Values[0]!;
        var got = (ImageBatch)spliced.Outputs["blur2"].Values[0]!;
        Assert.That(got.Data, Is.EqualTo(want.Data), "the same bytes as the plain run");
        Assert.That(spliced.Executed, Does.Not.Contain("inv").And.Not.Contain("blur").And.Not.Contain("pic"), "nothing upstream of the provided node runs");
        Assert.That(spliced.Executed, Does.Contain("blur2"));
        Assert.That(remote.Executed.Order(), Is.EqualTo(new[] { "blur", "inv", "pic" }));
    }

    [Test]
    public void Provided_outputs_for_a_node_not_in_the_prompt_are_refused()
    {
        var outputs = new PromptExecutor(Registry()).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["inv"] }).Result.Outputs["inv"];
        Assert.That(async () => await new PromptExecutor(Registry()).ExecuteAsync(Whole(),
            new ExecutionOptions { ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["ghost"] = outputs } }), Throws.ArgumentException);
    }
}
