using System.Diagnostics;
using System.Globalization;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;

namespace SpawnGen.Engine.Execution;

/// <summary>
/// Runs a <see cref="PromptGraph"/> the way ComfyUI's executor does: validate, then evaluate each output node, pulling in what it needs.
/// A node whose inputs have not changed is served from the cache without looking further upstream. Runs are serialized; a second call waits its turn.
/// </summary>
/// <remarks>
/// Values on a socket are lists, as in ComfyUI. A node runs once per item of its longest list input (shorter lists repeat their last item) and its
/// results are gathered into lists again; a node marked <see cref="NodeAttribute.InputIsList"/> runs once and sees the whole lists, and an output
/// marked <see cref="NodeAttribute.OutputIsList"/> contributes its items one by one. Lazy inputs are only evaluated when the node's
/// <c>CheckLazyStatus</c> asks for them, and an <see cref="ExecutionBlocker"/> arriving on any input stops the node from running.
/// </remarks>
public sealed class PromptExecutor
{
    /// <summary>
    /// When set, each node that brings tensors into managed memory says how much (a "[heap]" console line: read back from the device for a host
    /// node, or made on the host). In the browser that is the .NET heap, which bulk data must not enter (AGENTS.md rule 4; TJ 2026-12-07); the
    /// Studio sets it with ?heap=1, and drives count the lines.
    /// </summary>
    public static bool ReportHostTensors { get; set; }

    /// <summary>
    /// Awaited after each node runs, when set: a diagnostic host drains the GPU here so per-node times include the node's own GPU work (GPU work is
    /// queued and finishes later, so without it a node's time is when its dispatches returned, and the next node that waits pays for it: 2026-12-07,
    /// a VAE decode's ~7 s showed up as Save Image's).
    /// </summary>
    public Func<Task>? AfterEachNode { get; set; }

    static string Size(long bytes) => bytes >= 1 << 20 ? $"{bytes / 1048576.0:0.#} MB" : bytes >= 1 << 10 ? $"{bytes / 1024.0:0.#} KB" : $"{bytes} B";

    sealed class NoServices : IServiceProvider
    {
        public static readonly NoServices Instance = new();
        public object? GetService(Type serviceType) => null;
    }

    readonly NodeRegistry _registry;
    readonly IServiceProvider _services;
    readonly SemaphoreSlim _gate = new(1, 1);

    public PromptExecutor(NodeRegistry registry, IServiceProvider? services = null, ResultCache? cache = null)
    {
        _registry = registry;
        _services = services ?? NoServices.Instance;
        Cache = cache ?? new ResultCache();
    }

    public ResultCache Cache { get; }

    /// <summary>
    /// Called at the start of a prompt none of whose needed nodes has a cached result that may hold a model, after those cache entries were
    /// dropped and before any node runs: no node output refers to the models earlier prompts loaded, so the host may free them here. Not
    /// called while a prompt still reuses such a result (the same workflow queued again keeps its models). Null: models are never freed this way.
    /// </summary>
    public Func<Task>? UnrelatedPromptStarting { get; set; }

    /// <summary>
    /// Asked at the start of every prompt. True: the host keeps models by leases that end with each prompt (a model memory manager), so
    /// cached node outputs that may hold a model are dropped and the nodes that gave them run again, which leases each model for this
    /// prompt (a kept model comes back at once). <see cref="UnrelatedPromptStarting"/> is then not called: the manager decides what goes.
    /// </summary>
    public Func<bool>? ReacquireModels { get; set; }

    public ValidationResult Validate(PromptGraph graph, IReadOnlyList<string>? outputNodeIds = null) =>
        PromptValidator.Validate(_registry, graph, outputNodeIds);

    public async Task<ExecutionResult> ExecuteAsync(PromptGraph graph, ExecutionOptions? options = null,
        IExecutionObserver? observer = null, CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            PromptScope.Begin();
            var validation = PromptValidator.Validate(_registry, graph, options?.OutputNodeIds);
            if (!validation.IsValid)
            {
                var ex = new PromptValidationException(validation);
                observer?.OnError(null, ex);
                throw ex;
            }

            var promptId = options?.PromptId ?? Guid.NewGuid().ToString("N");
            var stopwatch = Stopwatch.StartNew();
            observer?.OnStart(promptId, validation.Plan);

            var run = new Run(this, graph, options, observer, cancellationToken, validation.Loops);
            // Outputs computed elsewhere (a slice run on another executor): the node's result, so it and what only it reads never run here.
            if (options?.ProvidedOutputs is { } provided)
                foreach (var (id, given) in provided)
                {
                    if (!graph.Nodes.ContainsKey(id)) throw new ArgumentException($"Provided outputs for node {id}, which is not in the prompt.", nameof(options));
                    run.Values[id] = given;
                }
            // Remote slices start now, all of them, and run while this executor works through the rest of the prompt.
            using var remoteCancel = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var deferredRemote = new List<(string Id, IRemoteSliceRunner Runner, IReadOnlyList<string> Here)>();
            if (options?.Remote is { } remote)
                foreach (var (id, runner) in remote)
                {
                    if (!graph.Nodes.ContainsKey(id)) throw new ArgumentException($"Remote node {id} is not in the prompt.", nameof(options));
                    if (options.ProvidedOutputs?.ContainsKey(id) == true) throw new ArgumentException($"Node {id} is both provided and remote.", nameof(options));
                    var here = options.RemoteComputeHere?.GetValueOrDefault(id) ?? [];
                    var slice = PromptSlicer.Upstream(graph, id);
                    foreach (var h in here)
                        if (!slice.Nodes.ContainsKey(h) || h == id) throw new ArgumentException($"Node {h}, to compute here for remote node {id}, is not upstream of it.", nameof(options));
                    var relay = run.RemoteRelays[id] = new RemoteRelay();
                    if (here.Count == 0) run.RemoteRuns[id] = runner.RunAsync(slice, [id], null, remoteCancel.Token, relay);
                    else deferredRemote.Add((id, runner, here));
                }
            // A prompt that reuses no cached model (a different workflow, or the same one with another checkpoint): nothing it will run needs
            // the models earlier prompts left loaded, so their cache entries go and the ML layer is told it may free them, BEFORE this prompt
            // loads its own. Without this a page that ran the Stable Diffusion examples kept both checkpoints on the GPU while FLUX.2 Klein
            // loaded beside them (2026-11-24, RX 590: device lost in the first denoise step; alone it ran 30 of 30).
            if (ReacquireModels?.Invoke() == true) Cache.DropModelEntries();
            else if (UnrelatedPromptStarting is { } unrelated && !run.ReusesModelEntries(validation.Plan))
            {
                Cache.DropModelEntries();
                await unrelated().ConfigureAwait(false);
            }
            observer?.OnCachedNodes(run.CachedUpFront(validation.Plan));
            // An output node inside a loop body runs once per iteration, through the loop (ComfyUI inhibits the original).
            var inLoops = validation.Loops.Values.SelectMany(l => l.Body).ToHashSet(StringComparer.Ordinal);
            try
            {
                // remote slices whose inputs are computed here: those nodes first, then the slice starts with them provided
                foreach (var (id, runner, here) in deferredRemote)
                {
                    var given = new Dictionary<string, NodeOutputs>(StringComparer.Ordinal);
                    foreach (var h in here) given[h] = await run.EvaluateAsync(h).ConfigureAwait(false);
                    run.RemoteRuns[id] = runner.RunAsync(PromptSlicer.Upstream(graph, id), [id], given, remoteCancel.Token, run.RemoteRelays[id]);
                }
                foreach (var id in validation.OutputNodeIds)
                    if (!inLoops.Contains(id)) await run.EvaluateAsync(id).ConfigureAwait(false);
                run.ResendIntermediateUi();
            }
            catch (Exception ex)
            {
                observer?.OnError(ex is NodeExecutionException nee ? nee.NodeId : run.Current, ex);
                await run.StopRemoteAsync(remoteCancel).ConfigureAwait(false);
                throw;
            }

            // a remote slice nothing ended up needing is stopped, not left running on the peer
            await run.StopRemoteAsync(remoteCancel).ConfigureAwait(false);
            Cache.Trim();
            var outputs = validation.OutputNodeIds.Distinct(StringComparer.Ordinal).Where(run.Values.ContainsKey)
                .ToDictionary(id => id, id => run.Values[id], StringComparer.Ordinal);
            // GPU memory of this run's tensors that no cache entry holds and no caller is handed back is freed now.
            // Provided outputs belong to the caller (the slice's run): never freed here.
            Cache.ReleaseUnheld(run.Values.Values, options?.ProvidedOutputs is { } handed ? [.. outputs.Values, .. handed.Values] : outputs.Values);
            var finished = new ExecutionResult
            {
                PromptId = promptId,
                Outputs = outputs,
                Executed = run.Executed,
                Cached = run.CachedIds,
                Remote = run.RemoteIds,
                Elapsed = stopwatch.Elapsed,
            };
            observer?.OnFinished(finished);
            return finished;
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// The state of one run: what has been evaluated, every node's cache signature, and what expansions added (ComfyUI's dynprompt: the added nodes, the node each
    /// shows as, the loops among them, and the results handed to End Loops).
    /// </summary>
    sealed class Run(PromptExecutor owner, PromptGraph graph, ExecutionOptions? options, IExecutionObserver? observer, CancellationToken cancellationToken,
        IReadOnlyDictionary<string, LoopScope> loops) : IExecutionScope
    {
        readonly Lazy<string> _promptJson = new(() => PromptJson.ToJson(graph)); // only built if a node asks for it (Save Image does)
        readonly Dictionary<string, string> _signatures = new(StringComparer.Ordinal);
        readonly HashSet<string> _evaluating = new(StringComparer.Ordinal);
        readonly Dictionary<string, PromptNode> _added = new(StringComparer.Ordinal);
        readonly Dictionary<string, string> _display = new(StringComparer.Ordinal);
        readonly Dictionary<string, LoopScope> _loops = new(loops, StringComparer.Ordinal);
        readonly Dictionary<string, string> _endToStart = loops.ToDictionary(l => l.Value.End, l => l.Key, StringComparer.Ordinal);
        readonly Dictionary<string, object?> _external = new(StringComparer.Ordinal);

        public PromptNode Node(string id) => _added.TryGetValue(id, out var added) ? added : graph.Nodes[id];
        bool Exists(string id) => _added.ContainsKey(id) || graph.Nodes.ContainsKey(id);
        public LoopScope? Loop(string startId) => _loops.GetValueOrDefault(startId);
        public void ReleaseExternalBlock(string nodeId, object? value) => _external[nodeId] = value;
        public object? ExternalBlockResult(string nodeId) => _external.GetValueOrDefault(nodeId);

        /// <summary>The node the editor shows an added node as (ComfyUI's get_display_node_id: followed to the original).</summary>
        string Display(string id)
        {
            while (_display.TryGetValue(id, out var shown)) id = shown;
            return id;
        }

        public Dictionary<string, NodeOutputs> Values { get; } = new(StringComparer.Ordinal);
        /// <summary>The remote slices of this run (<see cref="ExecutionOptions.Remote"/>), started when the run began.</summary>
        public Dictionary<string, Task<IReadOnlyDictionary<string, NodeOutputs>>> RemoteRuns { get; } = new(StringComparer.Ordinal);
        /// <summary>Each remote slice's progress and previews, replayed on this flow while its node is awaited.</summary>
        public Dictionary<string, RemoteRelay> RemoteRelays { get; } = new(StringComparer.Ordinal);
        public List<string> RemoteIds { get; } = [];

        /// <summary>Cancels the slices still running (the prompt failed) and waits for them to settle, so none is left unobserved.</summary>
        public async Task StopRemoteAsync(CancellationTokenSource cancel)
        {
            if (RemoteRuns.Count == 0) return;
            try { cancel.Cancel(); } catch (ObjectDisposedException) { }
            try { await Task.WhenAll(RemoteRuns.Values).ConfigureAwait(false); } catch { }
        }

        public List<string> Executed { get; } = [];
        public List<string> CachedIds { get; } = [];
        public string? Current { get; private set; }

        public async Task<NodeOutputs> EvaluateAsync(string id)
        {
            if (Values.TryGetValue(id, out var done)) return done;
            if (RemoteRuns.TryGetValue(id, out var remote))
            {
                Current = id;
                observer?.OnNodeExecuting(Display(id));
                if (RemoteRelays.TryGetValue(id, out var relay)) await relay.ReplayUntilAsync(remote, observer).ConfigureAwait(false);
                IReadOnlyDictionary<string, NodeOutputs> got;
                try { got = await remote.ConfigureAwait(false); }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested) { throw; }
                catch (Exception ex) { throw new NodeExecutionException(id, Node(id).ClassType, ex); }
                if (!got.TryGetValue(id, out var value)) throw new NodeExecutionException(id, Node(id).ClassType, new InvalidOperationException($"The remote slice gave no output for node {id}."));
                RemoteIds.Add(id);
                return Values[id] = value;
            }
            if (!_evaluating.Add(id)) throw new InvalidOperationException($"Node {id} is part of a cycle.");
            cancellationToken.ThrowIfCancellationRequested();

            var node = Node(id);
            if (!owner._registry.TryGet(node.ClassType, out var registered))
                throw new NodeExecutionException(id, node.ClassType, new InvalidOperationException($"Unknown node type '{node.ClassType}'."));
            var schema = registered.Schema;
            var signature = Signature(id);

            if (!AlwaysRuns(node, schema) && owner.Cache.TryGet(signature, out var hit))
            {
                ReportCachedUpstream(node);
                Values[id] = hit;
                CachedIds.Add(id);
                observer?.OnNodeCached(Display(id));
                ResendUi(id, hit);
                return hit;
            }

            // An End Loop takes its result from its loop: the Start Loop expands the body and the expansion's LoopResult hands the iterations' outputs over.
            // The body links themselves are not followed (ComfyUI overrides the End Loop's inputs without them).
            bool endLoop = schema.LoopBoundary == "end";
            if (endLoop)
            {
                if (!_endToStart.TryGetValue(id, out var startId))
                    throw new NodeExecutionException(id, node.ClassType, new InvalidOperationException("This End Loop has no Start Loop."));
                if (!_external.ContainsKey(id)) await EvaluateAsync(startId).ConfigureAwait(false);
            }

            // Every input as a list: a link brings the list its source made, a value is a list of one.
            var lists = new Dictionary<string, IReadOnlyList<object?>>(StringComparer.Ordinal);
            var unevaluated = new Dictionary<string, PromptInput>(StringComparer.Ordinal);
            foreach (var (name, input) in node.Inputs)
            {
                if (endLoop && (name is "output_value" or "next_iteration_value" || name.StartsWith("termination", StringComparison.Ordinal))) continue;
                var spec = schema.FindInput(name);
                if (spec is null && !schema.AcceptAllInputs) continue; // extra keys (e.g. editor-only) are ignored
                if (spec is null)
                {
                    lists[name] = input.IsLink ? (await EvaluateAsync(input.NodeId!).ConfigureAwait(false)).List(input.OutputIndex) : [input.Literal];
                    continue;
                }
                if (input.IsLink)
                {
                    if (spec.Lazy && registered.HasLazyCheck)
                    {
                        unevaluated[name] = input;
                        lists[name] = [null];
                    }
                    else lists[name] = (await EvaluateAsync(input.NodeId!).ConfigureAwait(false)).List(input.OutputIndex);
                }
                else if (input.Literal is { } literal) lists[name] = [Coerce(registered, name, literal)];
            }

            Current = id;
            // ComfyUI's _map_node_over_list: one call per item of the longest list; when every list is empty (or there are none) one call with no inputs.
            int Calls() => schema.InputIsList ? 1 : Math.Max(1, lists.Count == 0 ? 0 : lists.Values.Max(l => l.Count));
            int calls = Calls();
            if (!schema.InputIsList && lists.Values.Any(l => l.Count > 0) && lists.FirstOrDefault(kv => kv.Value.Count == 0) is { Key: { } emptyName })
                throw new NodeExecutionException(id, node.ClassType, new InvalidOperationException($"Input '{emptyName}' is an empty list, so there is nothing to run on."));

            // Lazy inputs: ask the node what it needs, evaluate that, and ask again until it needs nothing more.
            while (unevaluated.Count > 0)
            {
                var wanted = new HashSet<string>(StringComparer.Ordinal);
                for (int i = 0; i < calls; i++)
                {
                    var slice = Slice(schema, lists, i);
                    if (slice.Values.Any(v => v is ExecutionBlocker)) continue;
                    try
                    {
                        wanted.UnionWith(await registered.CheckLazyAsync(slice, Context(id, node, i)).ConfigureAwait(false));
                    }
                    catch (OperationCanceledException) { throw; }
                    catch (Exception ex) { throw new NodeExecutionException(id, node.ClassType, ex); }
                }
                var next = unevaluated.Keys.Where(wanted.Contains).ToList();
                if (next.Count == 0) break;
                foreach (var name in next)
                {
                    var input = unevaluated[name];
                    unevaluated.Remove(name);
                    lists[name] = (await EvaluateAsync(input.NodeId!).ConfigureAwait(false)).List(input.OutputIndex);
                }
                Current = id;
                calls = Calls();
            }

            observer?.OnNodeExecuting(Display(id));
            var results = new List<(NodeOutputs? Outputs, ExecutionBlocker? Blocked)>(calls);
            for (int i = 0; i < calls; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var slice = Slice(schema, lists, i);
                var blocker = slice.Values.SelectMany(v => schema.InputIsList && v is IReadOnlyList<object?> items ? items : [v]).OfType<ExecutionBlocker>().FirstOrDefault();
                if (blocker is not null)
                {
                    if (blocker.Message is not null) observer?.OnError(Display(id), new ExecutionBlockedException(Display(id), blocker.Message));
                    results.Add((null, new ExecutionBlocker())); // reported once here; what follows is blocked quietly
                    continue;
                }
                NodeOutputs one;
                try
                {
                    // A host node reads its tensors on the host: device tensors come down once here (awaited: WebGPU reads back asynchronously).
                    long readBack = ReportHostTensors && !registered.TakesDeviceTensors ? Tensors.DeviceOnlyBytes(slice.Values) : 0;
                    if (!registered.TakesDeviceTensors) await Tensors.ToHostAsync(slice.Values).ConfigureAwait(false);
                    one = await registered.InvokeAsync(slice, Context(id, node, i)).ConfigureAwait(false);
                    if (owner.AfterEachNode is { } afterNode) await afterNode().ConfigureAwait(false);
                    if (ReportHostTensors)
                    {
                        // an output that is one of the inputs (Save Image passes its pictures on) was not made here
                        long made = Tensors.HostOnlyBytes(one.Values.Where(o => !slice.Values.Any(v => ReferenceEquals(v, o))));
                        if (readBack > 0 || made > 0)
                            Console.WriteLine($"[heap] {node.ClassType} #{id}: read back {Size(readBack)}, made {Size(made)} in managed memory");
                    }
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex) { throw new NodeExecutionException(id, node.ClassType, ex); }
                if (one.Values.Length != schema.Outputs.Count)
                    throw new NodeExecutionException(id, node.ClassType,
                        new InvalidOperationException($"Produced {one.Values.Length} outputs; the schema declares {schema.Outputs.Count}."));
                results.Add((one, null));
            }

            var result = Merge(schema, results);
            var expansions = results.Select(r => r.Outputs?.Expansion).OfType<NodeExpansion>().ToList();
            if (expansions.Count > 0) result = await ExpandAsync(id, result, expansions).ConfigureAwait(false);
            Values[id] = result;
            _evaluating.Remove(id);
            if (!AlwaysRuns(node, schema) && expansions.Count == 0) owner.Cache.Set(signature, result);
            Executed.Add(id);
            observer?.OnNodeExecuted(Display(id), result);
            return result;
        }

        /// <summary>
        /// ComfyUI's expansion: the added nodes join the running prompt (each shown as its display node, or as the node that added it), their output nodes run
        /// (in the order they were added), and outputs that are links into them become the linked values.
        /// </summary>
        async Task<NodeOutputs> ExpandAsync(string id, NodeOutputs result, List<NodeExpansion> expansions)
        {
            foreach (var expansion in expansions)
            {
                foreach (var (addedId, added) in expansion.Nodes)
                {
                    if (Exists(addedId)) throw new NodeExecutionException(id, Node(id).ClassType, new InvalidOperationException($"Node {addedId} is added twice."));
                    _added[addedId] = added;
                    _display[addedId] = expansion.DisplayIds.GetValueOrDefault(addedId, id);
                }
                foreach (var (startId, scope) in expansion.Loops)
                {
                    _loops[startId] = scope;
                    _endToStart[scope.End] = startId;
                }
            }
            foreach (var expansion in expansions)
                foreach (var addedId in expansion.Nodes.Keys)
                    if (owner._registry.GetSchema(Node(addedId).ClassType)?.IsOutputNode == true) await EvaluateAsync(addedId).ConfigureAwait(false);

            int count = result.Values.Length;
            var lists = new List<object?>[count];
            bool linked = false;
            for (int o = 0; o < count; o++)
            {
                lists[o] = [];
                foreach (var value in result.List(o))
                {
                    if (value is PromptInput { IsLink: true } link)
                    {
                        linked = true;
                        lists[o].AddRange((await EvaluateAsync(link.NodeId!).ConfigureAwait(false)).List(link.OutputIndex));
                    }
                    else lists[o].Add(value);
                }
            }
            if (!linked) return result;
            return new NodeOutputs(lists.Select(l => l.Count > 0 ? l[0] : null).ToArray(), result.Ui) { Lists = lists.Any(l => l.Count != 1) ? lists : null };
        }

        /// <summary>Never served from the cache: an always-run node, or one whose cache switch (<see cref="NodeSchema.CacheWhen"/>) is not on.</summary>
        readonly HashSet<string> _uiResent = new(StringComparer.Ordinal);

        void ResendUi(string id, NodeOutputs cached)
        {
            if (cached.Ui is { Count: > 0 } && _uiResent.Add(id)) observer?.OnNodeCachedUi(Display(id), cached);
        }

        /// <summary>
        /// After the run (ComfyUI's execute loop's else branch): every node of the prompt with an intermediate output (Curve Editor's histogram, GLSL Shader's
        /// pictures) that did not run but has a cached result shows its ui again, so the page keeps it after a run that did not need it.
        /// </summary>
        public void ResendIntermediateUi()
        {
            if (observer is null) return;
            foreach (var (id, node) in graph.Nodes)
            {
                if (Executed.Contains(id) || _uiResent.Contains(id)) continue;
                if (!owner._registry.TryGet(node.ClassType, out var registered) || !registered.Schema.HasIntermediateOutput) continue;
                NodeOutputs? cached = Values.GetValueOrDefault(id);
                if (cached is null)
                {
                    try { if (!owner.Cache.TryGet(Signature(id), out cached)) continue; }
                    catch (Exception ex) when (ex is not OperationCanceledException) { continue; } // a node the run could not have reached (missing input)
                }
                ResendUi(id, cached!);
            }
        }

        /// <summary>
        /// The needed nodes whose results are in the cache, in the prompt's order: what ComfyUI lists in its one execution_cached message right after
        /// execution_start (measured). Signatures come from the graph alone, so this is known before anything runs.
        /// </summary>
        public List<string> CachedUpFront(IReadOnlyList<string> plan)
        {
            var needed = plan.ToHashSet(StringComparer.Ordinal);
            var cached = new List<string>();
            foreach (var (id, node) in graph.Nodes)
                if (needed.Contains(id) && owner._registry.TryGet(node.ClassType, out var reg) && !AlwaysRuns(node, reg.Schema)
                    && owner.Cache.TryGet(Signature(id), out _))
                    cached.Add(id);
            return cached;
        }

        /// <summary>Whether a needed node's cached result may hold a model (<see cref="ResultCache.MayHoldModels"/>): this prompt builds on an earlier one's models.</summary>
        public bool ReusesModelEntries(IReadOnlyList<string> plan)
        {
            var needed = plan.ToHashSet(StringComparer.Ordinal);
            foreach (var (id, node) in graph.Nodes)
                if (needed.Contains(id) && owner._registry.TryGet(node.ClassType, out var reg) && !AlwaysRuns(node, reg.Schema)
                    && owner.Cache.MayHoldModels(Signature(id)))
                    return true;
            return false;
        }

        internal static bool AlwaysRuns(PromptNode node, NodeSchema schema) =>
            schema.AlwaysExecute || schema.CacheWhen is { } input && !(node.Inputs.TryGetValue(input, out var given) && given.Literal is true);

        /// <summary>
        /// A cached node needs nothing upstream, but ComfyUI still reports every node of the prompt that is in the cache: walk up and report
        /// (and hold on to) those whose results are cached too, in dependency order. Nothing runs.
        /// </summary>
        void ReportCachedUpstream(PromptNode node)
        {
            foreach (var input in node.Inputs.Values.Where(i => i.IsLink))
            {
                var source = input.NodeId!;
                if (Values.ContainsKey(source) || !Exists(source)) continue;
                var upstream = Node(source);
                if (!owner._registry.TryGet(upstream.ClassType, out var upReg) || AlwaysRuns(upstream, upReg.Schema)) continue;
                if (!owner.Cache.TryGet(Signature(source), out var cachedUp)) continue;
                ReportCachedUpstream(upstream);
                Values[source] = cachedUp;
                CachedIds.Add(source);
                observer?.OnNodeCached(Display(source));
            }
        }

        NodeContext Context(string id, PromptNode node, int index) =>
            new(id, node.ClassType, owner._services, cancellationToken,
                (value, max, message) => observer?.OnNodeProgress(Display(id), value, max, message), _promptJson, options?.ExtraPngInfo,
                observer is null ? null : png => observer.OnNodePreview(Display(id), png),
                input => node.Inputs.TryGetValue(input, out var given) && (given.IsLink || given.Literal is not null), index) { Execution = this, PreviewMethod = options?.PreviewMethod, Settings = options?.Settings };

        /// <summary>The inputs of call <paramref name="index"/>: item index of each list, or its last item when it is shorter (ComfyUI's slice_dict).</summary>
        static Dictionary<string, object?> Slice(NodeSchema schema, Dictionary<string, IReadOnlyList<object?>> lists, int index)
        {
            var slice = new Dictionary<string, object?>(StringComparer.Ordinal);
            foreach (var (name, list) in lists)
                slice[name] = schema.InputIsList ? list : list.Count == 0 ? null : list[Math.Min(index, list.Count - 1)];
            return slice;
        }

        /// <summary>ComfyUI's merge_result_data: list outputs are concatenated, the others collect one value per call; previews are joined.</summary>
        static NodeOutputs Merge(NodeSchema schema, List<(NodeOutputs? Outputs, ExecutionBlocker? Blocked)> results)
        {
            int count = schema.Outputs.Count;
            var merged = new List<object?>[count];
            for (int o = 0; o < count; o++) merged[o] = [];
            UiOutput? ui = null;
            foreach (var (outputs, blocked) in results)
            {
                for (int o = 0; o < count; o++)
                {
                    if (outputs is null) { merged[o].Add(blocked); continue; }
                    var value = outputs.Values[o];
                    if (schema.Outputs[o].IsList && value is System.Collections.IEnumerable items and not string)
                        foreach (var item in items) merged[o].Add(item);
                    else merged[o].Add(value);
                }
                if (outputs?.Ui is { } part) ui = JoinUi(ui, part);
            }
            var first = merged.Select(l => l.Count > 0 ? l[0] : null).ToArray();
            return new NodeOutputs(first, ui) { Lists = merged.Any(l => l.Count != 1) ? merged : null };
        }

        /// <summary>Previews of several calls: lists under the same key are joined (ComfyUI concatenates its ui dicts the same way).</summary>
        static UiOutput JoinUi(UiOutput? joined, UiOutput part)
        {
            if (joined is null) return part;
            var result = new UiOutput();
            foreach (var (key, value) in joined) result[key] = value;
            foreach (var (key, value) in part)
                result[key] = result.TryGetValue(key, out var before) && before is System.Collections.IEnumerable a and not string && value is System.Collections.IEnumerable b and not string
                    ? a.Cast<object?>().Concat(b.Cast<object?>()).ToList()
                    : value;
            return result;
        }

        internal static object Coerce(RegisteredNode registered, string name, object literal)
        {
            var clr = registered.InputClrType(name);
            return clr is not null && ValueCoercion.TryCoerce(literal, clr, out var typed) ? typed! : literal;
        }

        /// <summary>
        /// What a node's result depends on: its type, its values and the signatures of what feeds it. Computed from the graph alone, so a node
        /// found in the cache never needs anything upstream of it to run.
        /// </summary>
        string Signature(string id)
        {
            if (_signatures.TryGetValue(id, out var known)) return known;
            // A provided output (a slice run elsewhere) is not what the graph would compute here: a unique signature, so nothing downstream of
            // it is taken from a cache entry made from this node's own run (2026-11-30: a warm executor handed back the old decode of a provided
            // LATENT, found by the M4 gate's red check).
            if (options?.ProvidedOutputs?.ContainsKey(id) == true || options?.Remote?.ContainsKey(id) == true)
                return _signatures[id] = "provided#" + owner.Cache.NextUnique();
            var node = Node(id);
            owner._registry.TryGet(node.ClassType, out var registered);
            var sig = new System.Text.StringBuilder(registered.Schema.Id).Append('(');
            foreach (var (name, input) in node.Inputs.OrderBy(kv => kv.Key, StringComparer.Ordinal))
            {
                if (registered.Schema.FindInput(name) is null && !registered.Schema.AcceptAllInputs) continue;
                if (input.IsLink)
                    sig.Append(name).Append("=@").Append(owner.Cache.Intern(Signature(input.NodeId!))).Append(':').Append(input.OutputIndex).Append(';');
                else if (input.Literal is { } literal)
                    sig.Append(name).Append('=').Append(Canonical(Coerce(registered, name, literal))).Append(';');
            }
            if (AlwaysRuns(node, registered.Schema)) sig.Append('#').Append(owner.Cache.NextUnique());
            // A run setting can change any model's result (LTX-2's fp8 LoRA rounding): with other settings nothing is taken from the cache.
            if (RunSettings.Canonical(options?.Settings) is { Length: > 0 } settings) sig.Append('|').Append(settings);
            sig.Append(')');
            return _signatures[id] = sig.ToString();
        }
    }

    /// <summary>
    /// A key for <paramref name="nodeId"/>'s result that another executor or device computes the same for the same work (SpawnDev.Hive's
    /// cross-peer cache, docs/PLANS.md): SHA-256 over the node's type, its values (coerced as the cache's signature does) and its upstream keys,
    /// never the node ids, so a renumbered prompt keys the same. <paramref name="identity"/> adds what a node's values do not say: which file a
    /// model name resolves to here (two peers can map one name to different files); <paramref name="backend"/> is mixed in at the root, since
    /// a result is only bit-exact on one backend (CUDA, OpenCL and WebGPU differ around 1e-6, and some graphs amplify that). The seed is a value
    /// like any other: a prompt as queued has it resolved. Null when the result cannot be shared: the node or one upstream always runs (marked to
    /// always execute, or its cache switch off), or holds a value with no text form. Output nodes are keyed like any other, as they are cached.
    /// </summary>
    public string? ContentKey(PromptGraph graph, string nodeId, string backend, Func<PromptNode, string?>? identity = null,
        IReadOnlyDictionary<string, string>? settings = null)
    {
        var memo = new Dictionary<string, string?>(StringComparer.Ordinal);
        var visiting = new HashSet<string>(StringComparer.Ordinal);
        string? Key(string id)
        {
            if (memo.TryGetValue(id, out var known)) return known;
            if (!visiting.Add(id)) throw new InvalidOperationException($"Node {id} is part of a cycle.");
            if (!graph.Nodes.TryGetValue(id, out var node)) throw new ArgumentException($"Node {id} is not in the prompt.", nameof(nodeId));
            if (!_registry.TryGet(node.ClassType, out var registered)) throw new InvalidOperationException($"Unknown node type '{node.ClassType}'.");
            string? key = null;
            if (!Run.AlwaysRuns(node, registered.Schema))
            {
                var sig = new System.Text.StringBuilder(registered.Schema.Id).Append('(');
                bool shareable = true;
                foreach (var (name, input) in node.Inputs.OrderBy(kv => kv.Key, StringComparer.Ordinal))
                {
                    if (registered.Schema.FindInput(name) is null && !registered.Schema.AcceptAllInputs) continue;
                    if (input.IsLink)
                    {
                        if (Key(input.NodeId!) is not { } up) { shareable = false; break; }
                        sig.Append(name).Append("=@").Append(up).Append(':').Append(input.OutputIndex).Append(';');
                    }
                    else if (input.Literal is { } literal)
                    {
                        var text = Canonical(Run.Coerce(registered, name, literal));
                        if (text.StartsWith('o')) { shareable = false; break; }   // known only by identity in this process
                        sig.Append(name).Append('=').Append(text).Append(';');
                    }
                }
                if (shareable)
                {
                    if (identity?.Invoke(node) is { Length: > 0 } extra) sig.Append('!').Append(extra.Length).Append(':').Append(extra);
                    if (RunSettings.Canonical(settings) is { Length: > 0 } s) sig.Append('|').Append(s);
                    sig.Append(')');
                    key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(sig.ToString())));
                }
            }
            visiting.Remove(id);
            return memo[id] = key;
        }
        return Key(nodeId) is { } k
            ? Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes($"{backend.Length}:{backend}|{k}")))
            : null;
    }

    /// <summary>A value with no text form of its own (a picture handed to an added node): known by identity, so two different ones never share a cache entry.</summary>
    static readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, string> Identities = new();
    static long _identityCounter;

    static string Canonical(object v) => v switch
    {
        string s => $"s{s.Length}:{s}",
        bool b => b ? "T" : "F",
        double d => "d" + d.ToString("R", CultureInfo.InvariantCulture),
        float f => "d" + ((double)f).ToString("R", CultureInfo.InvariantCulture),
        Enum e => "e" + e,
        IFormattable f => "n" + f.ToString(null, CultureInfo.InvariantCulture),
        Types.DictValue or Types.ArrayValue => "j" + Types.JsonLiteral.ToJson(v), // an object-valued widget: equal values share a cache entry
        _ => "o" + Identities.GetValue(v, _ => v.GetType().Name + "#" + Interlocked.Increment(ref _identityCounter)),
    };
}
