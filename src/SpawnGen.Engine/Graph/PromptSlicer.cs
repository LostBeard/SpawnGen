namespace SpawnGen.Engine.Graph;

/// <summary>
/// Cuts a slice out of a prompt to run somewhere else (another executor, another device: SpawnDev.Hive, docs/PLANS.md "the subgraph slicer"):
/// a node with everything upstream of it, as a prompt of its own. The slice is ComfyUI API JSON like any prompt, so it travels as text; model
/// handles, guidance patches, LoRA steps and the rest are rebuilt where it runs by the nodes that made them, never serialized. Its result goes
/// back into the whole prompt through <see cref="Execution.ExecutionOptions.ProvidedOutputs"/>.
/// </summary>
public static class PromptSlicer
{
    /// <summary>
    /// The nodes <paramref name="nodeIds"/> and every node they read from, directly or not, with their inputs as they are (ids kept, so the
    /// slice's results map back to the whole prompt's nodes). Throws for an id that is not in the prompt or a link to a node that is not.
    /// </summary>
    public static PromptGraph Upstream(PromptGraph graph, params string[] nodeIds)
    {
        var slice = new PromptGraph();
        var stack = new Stack<string>();
        foreach (var id in nodeIds)
        {
            if (!graph.Nodes.ContainsKey(id)) throw new ArgumentException($"Node {id} is not in the prompt.", nameof(nodeIds));
            stack.Push(id);
        }
        while (stack.Count > 0)
        {
            var id = stack.Pop();
            if (slice.Nodes.ContainsKey(id)) continue;
            var node = graph.Nodes[id];
            slice.Nodes[id] = new PromptNode { ClassType = node.ClassType, Inputs = new(node.Inputs, StringComparer.Ordinal), Title = node.Title };
            foreach (var input in node.Inputs.Values)
                if (input.IsLink)
                {
                    if (!graph.Nodes.ContainsKey(input.NodeId!)) throw new InvalidOperationException($"Node {id} reads from node {input.NodeId}, which is not in the prompt.");
                    stack.Push(input.NodeId!);
                }
        }
        return slice;
    }

    /// <summary>
    /// The nodes of <paramref name="graph"/> that run for <paramref name="outputNodeIds"/> when <paramref name="provided"/> nodes' outputs are handed
    /// in: everything upstream of the outputs, without going past a provided node (it is kept: its value is used; what only it reads is not).
    /// A slice whose conditioning is provided does not run its text encoder, so the encoder is no part of what a peer must hold (its hive skill).
    /// </summary>
    public static PromptGraph Runs(PromptGraph graph, IEnumerable<string> outputNodeIds, IEnumerable<string> provided)
    {
        var stop = new HashSet<string>(provided, StringComparer.Ordinal);
        var runs = new PromptGraph();
        var stack = new Stack<string>(outputNodeIds);
        while (stack.Count > 0)
        {
            var id = stack.Pop();
            if (runs.Nodes.ContainsKey(id) || !graph.Nodes.TryGetValue(id, out var node)) continue;
            runs.Nodes[id] = node;
            if (stop.Contains(id)) continue;
            foreach (var input in node.Inputs.Values)
                if (input.IsLink) stack.Push(input.NodeId!);
        }
        return runs;
    }

    /// <summary>The nodes of the whole prompt that read from <paramref name="nodeId"/>'s outputs: where a slice's result is spliced back in.</summary>
    public static IReadOnlyList<string> Readers(PromptGraph graph, string nodeId) =>
        [.. graph.Nodes.Where(n => n.Value.Inputs.Values.Any(i => i.IsLink && i.NodeId == nodeId)).Select(n => n.Key).Order(StringComparer.Ordinal)];
}
