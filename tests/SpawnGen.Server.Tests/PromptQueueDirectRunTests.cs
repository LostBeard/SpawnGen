using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Runtime;

namespace SpawnGen.Server.Tests;

/// <summary>
/// PromptQueue.RunAsync: a hive peer's slice runs in turn with the queue's prompts, with the same before / after hooks (an engine's model leases
/// begin and end as for any prompt), and comes back as the executor's result, not as websocket events or history.
/// </summary>
public class PromptQueueDirectRunTests
{
    sealed class Events : IRunEvents
    {
        public readonly List<string> Names = [];
        public void Publish(RunEvent e) { lock (Names) Names.Add(e.Type); }
    }

    sealed class Services : IServiceProvider { public object? GetService(Type serviceType) => null; }

    /// <summary>A direct run that is never routed must fail the test, not hang it.</summary>
    static readonly TimeSpan Bound = TimeSpan.FromSeconds(10);

    static PromptGraph Picture(long color)
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 8L), ("height", 4L), ("batch_size", 1L), ("color", color));
        g.Add("inv", "ImageInvert", ("image", PromptInput.Link("pic")));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("inv")));
        return g;
    }

    [Test, CancelAfter(30_000)]
    public async Task A_direct_run_comes_back_as_a_result_after_the_queues_hooks_and_leaves_no_history()
    {
        var events = new Events();
        using var queue = new PromptQueue(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly), new Services(), events);
        var hooks = new List<string>();
        queue.BeforeRun = () => { lock (hooks) hooks.Add("before"); return Task.CompletedTask; };
        queue.AfterRun = () => { lock (hooks) hooks.Add("after"); return Task.CompletedTask; };
        queue.RunModels = () => { lock (hooks) hooks.Add("models"); return ["anima:local/x.safetensors"]; };
        var given = new ImageBatch(1, 4, 8, 3, Enumerable.Repeat(0.25f, 96).ToArray());

        var (result, models) = await queue.RunAsync(Picture(0), new ExecutionOptions
        {
            OutputNodeIds = ["inv"],
            ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["pic"] = new NodeOutputs([given], null) },
        }).WaitAsync(Bound);
        var inv = (ImageBatch)result.Outputs["inv"].Values[0]!;
        Assert.That(inv.Data.All(v => Math.Abs(v - 0.75f) < 1e-6), Is.True, "the provided picture, inverted");
        Assert.That(result.Executed, Is.EqualTo(new[] { "inv" }));
        Assert.That(models, Is.EqualTo(new[] { "anima:local/x.safetensors" }), "the model keys the run used");
        Assert.That(hooks, Is.EqualTo(new[] { "before", "after", "models" }), "the queue's hooks, in order, the keys read after the leases end");
        Assert.That(queue.History, Is.Empty, "not a UI prompt: no history");
        Assert.That(events.Names, Has.None.EqualTo("executing").And.None.EqualTo("executed"), "and no node events for the UI");
    }

    [Test, CancelAfter(30_000)]
    public async Task Direct_runs_and_prompts_take_turns_and_a_failure_or_a_cancel_reaches_the_caller()
    {
        var events = new Events();
        using var queue = new PromptQueue(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly), new Services(), events);
        int running = 0, most = 0;
        queue.BeforeRun = () => { most = Math.Max(most, Interlocked.Increment(ref running)); return Task.CompletedTask; };
        queue.AfterRun = () => { Interlocked.Decrement(ref running); return Task.CompletedTask; };
        var prompt = queue.Enqueue(Picture(0x112233), "ui");
        var direct = Enumerable.Range(0, 3).Select(i => queue.RunAsync(Picture(i), new ExecutionOptions { OutputNodeIds = ["inv"] })).ToArray();
        await Task.WhenAll(direct).WaitAsync(Bound);
        while (queue.FindHistory(prompt.Id) is null) await Task.Delay(10);
        Assert.That(most, Is.EqualTo(1), "one run at a time");

        // a node that does not exist: the caller gets the failure
        var broken = new PromptGraph();
        broken.Add("x", "NoSuchNode");
        Assert.That(async () => await queue.RunAsync(broken, new ExecutionOptions { OutputNodeIds = ["x"] }), Throws.InstanceOf<Exception>());
        // cancelled by its caller before it runs: cancelled
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.That(async () => await queue.RunAsync(Picture(1), new ExecutionOptions { OutputNodeIds = ["inv"] }, cancellationToken: cts.Token),
            Throws.InstanceOf<OperationCanceledException>());
        // and the queue still runs
        var (after, _) = await queue.RunAsync(Picture(2), new ExecutionOptions { OutputNodeIds = ["inv"] }).WaitAsync(Bound);
        Assert.That(after.Outputs.ContainsKey("inv"), Is.True);
    }
}
