using System.Text.Json;
using System.Text.Json.Nodes;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;

namespace SpawnGen.Runtime;

public sealed record QueuedPrompt(int Number, string Id, PromptGraph Graph, string? ClientId, IReadOnlyDictionary<string, string>? ExtraPngInfo = null, string? PreviewMethod = null)
{
    /// <summary>A direct run (<see cref="PromptQueue.RunAsync"/>): another device's slice, not a UI prompt (no websocket events, no history).</summary>
    internal DirectRun? Direct { get; init; }

    /// <summary>The output nodes this run executes (the ones that validated, among the targets when some were given).</summary>
    public IReadOnlyList<string> Outputs { get; init; } = [];
    /// <summary>Output nodes left out because what they need does not validate, with their errors (reported as ComfyUI's node_errors).</summary>
    public IReadOnlyList<OutputFailure> Skipped { get; init; } = [];
    /// <summary>
    /// ComfyUI's extra_data as /queue and /history report it: what the request sent as extra_data, its top-level client_id, and create_time
    /// (Unix milliseconds), in that order (measured).
    /// </summary>
    public JsonObject ExtraData { get; init; } = [];
}

/// <summary>One finished (or failed) run, as <c>/history</c> reports it.</summary>
/// <summary>What a direct run brings: its options and observer, its caller's cancellation, and where its result goes.</summary>
internal sealed class DirectRun(ExecutionOptions options, IExecutionObserver? observer, CancellationToken cancellationToken)
{
    public ExecutionOptions Options { get; } = options;
    public IExecutionObserver? Observer { get; } = observer;
    public CancellationToken CancellationToken { get; } = cancellationToken;
    public TaskCompletionSource<(ExecutionResult Result, IReadOnlyList<string> Models)> Done { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
}

public sealed class HistoryEntry
{
    public required int Number { get; init; }
    public required string Id { get; init; }
    public required PromptGraph Graph { get; init; }
    public JsonObject ExtraData { get; init; } = [];
    /// <summary>The output nodes the run executed (ComfyUI's outputs_to_execute).</summary>
    public IReadOnlyList<string> OutputNodes { get; init; } = [];
    /// <summary>The run's status messages as ComfyUI keeps them: execution_start, execution_cached, then execution_success / _error / _interrupted, each with its timestamp.</summary>
    public IReadOnlyList<(string Event, JsonObject Data)> Messages { get; init; } = [];
    /// <summary>"success", "error" or "interrupted".</summary>
    public required string Status { get; init; }
    public string? ErrorMessage { get; init; }
    public string? ErrorNodeId { get; init; }
    public IReadOnlyDictionary<string, JsonObject> Outputs { get; init; } = new Dictionary<string, JsonObject>();
    public IReadOnlyList<string> Cached { get; init; } = [];
    public double Seconds { get; init; }
}

/// <summary>
/// Runs submitted prompts one at a time through the engine (a GPU can only do one job at once) and reports progress as <see cref="RunEvent"/>s
/// shaped like ComfyUI's. The executor is shared, so a re-run with a changed seed only recomputes what depends on it.
/// </summary>
public sealed class PromptQueue : IDisposable
{
    const int HistoryLimit = 200;

    readonly PromptExecutor _executor;
    readonly IRunEvents _events;
    /// <summary>One permit per queued prompt: the worker waits on it, then takes whatever is first in <see cref="_pending"/> (which a front-of-queue prompt jumps to).</summary>
    readonly SemaphoreSlim _signal = new(0);
    readonly List<QueuedPrompt> _pending = [];
    readonly List<HistoryEntry> _history = [];
    readonly object _gate = new();
    readonly CancellationTokenSource _stop = new();
    readonly Task _worker;
    QueuedPrompt? _running;
    CancellationTokenSource? _runCancel;
    int _number;

    public PromptQueue(NodeRegistry registry, IServiceProvider services, IRunEvents events)
    {
        Registry = registry;
        _events = events;
        _executor = new PromptExecutor(registry, services);
        _worker = Task.Run(RunLoopAsync);
    }

    public NodeRegistry Registry { get; }

    /// <summary>
    /// Validates and queues the prompt (at the front when <paramref name="front"/>, so it runs next). Each output node is checked on its own: the
    /// ones that validate run, the others are left out and listed in <see cref="QueuedPrompt.Skipped"/> (as ComfyUI does). <paramref name="targets"/>
    /// (ComfyUI's partial_execution_targets) runs only those output nodes. Throws <see cref="PromptValidationException"/> (nothing is queued)
    /// when no output node can run.
    /// </summary>
    public QueuedPrompt Enqueue(PromptGraph graph, string? clientId, IReadOnlyDictionary<string, string>? extraPngInfo = null, bool front = false, string? previewMethod = null,
        IReadOnlyList<string>? targets = null, JsonObject? extraData = null)
    {
        var admission = PromptAdmission.Check(Registry, graph, targets);
        if (admission.Refused) throw PromptAdmission.Refusal(admission);

        QueuedPrompt item;
        lock (_gate)
        {
            item = new QueuedPrompt(++_number, Guid.NewGuid().ToString("D"), graph, clientId, extraPngInfo, previewMethod)
            {
                Outputs = admission.Outputs, Skipped = admission.Failures, ExtraData = ExtraDataOf(extraData, clientId),
            };
            if (front) _pending.Insert(0, item); else _pending.Add(item);
        }
        _signal.Release();
        PublishStatus();
        return item;
    }

    /// <summary>
    /// Runs <paramref name="graph"/> in turn with the queue's prompts (one at a time, with the same before / after hooks, so the engine's model
    /// leases begin and end as for any prompt) and returns the executor's result with the model keys the run used (<see cref="RunModels"/>):
    /// for a hive peer's slices, whose outputs go back as tensors, not to a UI. No websocket events and no history entry.
    /// </summary>
    public Task<(ExecutionResult Result, IReadOnlyList<string> Models)> RunAsync(PromptGraph graph, ExecutionOptions options, IExecutionObserver? observer = null,
        CancellationToken cancellationToken = default)
    {
        var direct = new DirectRun(options, observer, cancellationToken);
        lock (_gate) _pending.Add(new QueuedPrompt(++_number, options.PromptId ?? Guid.NewGuid().ToString("D"), graph, null) { Direct = direct });
        _signal.Release();
        PublishStatus();
        return direct.Done.Task;
    }

    /// <summary>Asked after a direct run's <see cref="AfterRun"/>: the model keys the run leased (the engine's runtime knows them).</summary>
    public Func<IReadOnlyList<string>>? RunModels { get; set; }

    /// <summary>The request's extra_data (copied), its top-level client_id when it sent one, and the time it was queued.</summary>
    static JsonObject ExtraDataOf(JsonObject? extraData, string? clientId)
    {
        var r = extraData?.DeepClone() as JsonObject ?? [];
        if (clientId is not null) r["client_id"] = clientId;
        r["create_time"] = Now();
        return r;
    }

    /// <summary>ComfyUI's message timestamps: Unix time in milliseconds.</summary>
    internal static long Now() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

    public (QueuedPrompt? Running, IReadOnlyList<QueuedPrompt> Pending) Snapshot()
    {
        lock (_gate) return (_running, [.. _pending]);
    }

    public int Remaining
    {
        get { lock (_gate) return _pending.Count + (_running is null ? 0 : 1); }
    }

    public IReadOnlyList<HistoryEntry> History
    {
        get { lock (_gate) return [.. _history]; }
    }

    public HistoryEntry? FindHistory(string id)
    {
        lock (_gate) return _history.FirstOrDefault(h => h.Id == id);
    }

    public void ClearHistory()
    {
        lock (_gate) _history.Clear();
    }

    /// <summary>Stops the run in progress (the next queued prompt then starts).</summary>
    public bool Interrupt()
    {
        lock (_gate)
        {
            if (_running is null) return false;
            _runCancel?.Cancel();
            return true;
        }
    }

    /// <summary>Removes waiting prompts (not the running one). Returns how many were removed.</summary>
    public int Remove(Func<QueuedPrompt, bool> predicate)
    {
        int removed;
        lock (_gate) removed = _pending.RemoveAll(p => predicate(p));
        if (removed > 0) PublishStatus();
        return removed;
    }

    public void Dispose()
    {
        _stop.Cancel();
        try { _worker.Wait(TimeSpan.FromSeconds(10)); } catch (AggregateException) { }
        _stop.Dispose();
        _signal.Dispose();
    }

    public RunEvent StatusEvent() =>
        new("status", new JsonObject { ["status"] = new JsonObject { ["exec_info"] = new JsonObject { ["queue_remaining"] = Remaining } } });

    void PublishStatus() => _events.Publish(StatusEvent());

    async Task RunLoopAsync()
    {
        try
        {
            while (true)
            {
                await _signal.WaitAsync(_stop.Token);
                QueuedPrompt item;
                lock (_gate)
                {
                    if (_pending.Count == 0) continue; // its prompt was removed from the queue while waiting
                    item = _pending[0];
                    _pending.RemoveAt(0);
                    _running = item;
                    _runCancel = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token);
                }
                PublishStatus();
                await RunOneAsync(item, _runCancel.Token);
                lock (_gate)
                {
                    _running = null;
                    _runCancel.Dispose();
                    _runCancel = null;
                }
                PublishStatus();
            }
        }
        catch (OperationCanceledException) { }
    }

    /// <summary>
    /// Runs before each prompt: an engine checks its device here (the browser engine opens a new GPU device after the old one was lost, and calls
    /// <see cref="ClearResults"/> since cached outputs may hold models on the lost device).
    /// </summary>
    public Func<Task>? BeforeRun { get; set; }

    /// <summary>
    /// Asked before each QUEUED prompt runs (not direct runs: a slice served for another device is never sent on): the nodes to run on other
    /// devices, with their runners (SpawnGen.Hive.HiveOffload), or null for none. Its placements go out as a <see cref="PlacementEvent"/> event
    /// before the prompt starts, so the UI labels every node with the device it runs on.
    /// </summary>
    public Func<PromptGraph, CancellationToken, Task<RemotePlan?>>? PlanRemote { get; set; }

    /// <summary>
    /// The event a hive plan is published as (SpawnGen's own, not ComfyUI's): data { prompt_id, nodes: [{ node, device, here, reason }], note }.
    /// Published before "execution_start" of the prompt it is for.
    /// </summary>
    public const string PlacementEvent = "spawngen.placement";

    /// <summary>
    /// The event for a slice this device served for another member of the hive (SpawnGen's own): data { request, requester, nodes, seconds, error };
    /// seconds is null while it runs. Published by the host's hive member (<see cref="Announce"/>), so the Studio of the device doing the work shows it.
    /// </summary>
    public const string ServedEvent = "spawngen.served";

    /// <summary>Publishes an event of the host's own (the hive's) on this queue's event stream, where the Studio listens.</summary>
    public void Announce(string type, JsonObject data) => _events.Publish(new RunEvent(type, data));

    /// <summary>
    /// Runs at the start of a prompt that reuses no cached model (<see cref="PromptExecutor.UnrelatedPromptStarting"/>): an engine frees the
    /// models of earlier workflows here, before this one loads its own.
    /// </summary>
    public Func<Task>? UnrelatedPromptStarting { get => _executor.UnrelatedPromptStarting; set => _executor.UnrelatedPromptStarting = value; }

    /// <summary><see cref="PromptExecutor.AfterEachNode"/> (a diagnostic: drain the GPU after each node so node times are GPU-honest).</summary>
    public Func<Task>? AfterEachNode { get => _executor.AfterEachNode; set => _executor.AfterEachNode = value; }

    /// <summary><see cref="PromptExecutor.ReacquireModels"/>: true while the engine keeps models by per-prompt leases.</summary>
    public Func<bool>? ReacquireModels { get => _executor.ReacquireModels; set => _executor.ReacquireModels = value; }

    /// <summary>The <c>extra_data</c> key of the workflow (the Studio's tab) a prompt belongs to: models are tagged with it, and a closed tab releases its own.</summary>
    public const string WorkflowKey = "spawngen_workflow";

    /// <summary>The workflow of the prompt that is running (<see cref="WorkflowKey"/>), or null.</summary>
    public string? RunningWorkflow
    {
        get { lock (_gate) return _running?.ExtraData[WorkflowKey] is JsonValue v && v.TryGetValue<string>(out var text) && text.Length > 0 ? text : null; }
    }

    /// <summary>Runs after every prompt, however it ended (the engines end the prompt's model leases here).</summary>
    public Func<Task>? AfterRun { get; set; }

    /// <summary>Forgets the cached node outputs that may hold a model (a model manager dropped one): the nodes that gave them run again.</summary>
    public void DropModelResults() => _executor.Cache.DropModelEntries();

    /// <summary>Runs after every prompt that ran to the end (the engines tell the ML runtime its newly loaded models are warm).</summary>
    public Action? RunSucceeded { get; set; }

    /// <summary>Told of every failed prompt's error (the browser engine looks for a lost GPU device in it).</summary>
    public Action<Exception>? RunFailed { get; set; }

    /// <summary>Forgets every cached node output: the next prompt runs every node.</summary>
    public void ClearResults() => _executor.Cache.Clear();

    static JsonObject PlacementData(string promptId, RemotePlan plan) => new()
    {
        ["prompt_id"] = promptId,
        ["nodes"] = new JsonArray([.. plan.Placements.Select(p => (JsonNode)new JsonObject
        {
            ["node"] = p.NodeId, ["device"] = p.Device, ["here"] = p.Here, ["reason"] = p.Reason,
        })]),
        ["note"] = plan.Note,
    };

    async Task RunDirectAsync(QueuedPrompt item, DirectRun direct, CancellationToken ct)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, direct.CancellationToken);
        ExecutionResult? result = null;
        Exception? failure = null;
        try
        {
            if (BeforeRun is { } before) await before();
            result = await _executor.ExecuteAsync(item.Graph, direct.Options, direct.Observer, linked.Token);
        }
        catch (Exception ex) { failure = ex; if (ex is not OperationCanceledException) RunFailed?.Invoke(ex); }
        if (AfterRun is { } after)
        {
            try { await after(); }
            catch (Exception ex) { Console.WriteLine("[queue] after the run: " + ex.Message); }
        }
        if (failure is OperationCanceledException) direct.Done.TrySetCanceled(direct.CancellationToken.IsCancellationRequested ? direct.CancellationToken : ct);
        else if (failure is not null) direct.Done.TrySetException(failure);
        else
        {
            RunSucceeded?.Invoke();
            direct.Done.TrySetResult((result!, RunModels?.Invoke() ?? []));
        }
    }

    async Task RunOneAsync(QueuedPrompt item, CancellationToken ct)
    {
        if (item.Direct is { } direct) { await RunDirectAsync(item, direct, ct); return; }
        if (BeforeRun is { } before) await before();
        var observer = new RunObserver(item, _events);
        var started = DateTime.UtcNow;
        string status = "success";
        string? errorMessage = null, errorNode = null;
        ExecutionResult? result = null;
        try
        {
            IReadOnlyDictionary<string, IRemoteSliceRunner>? remote = null;
            IReadOnlyDictionary<string, IReadOnlyList<string>>? computeHere = null;
            if (PlanRemote is { } plan)
            {
                RemotePlan? planned;
                try { planned = await plan(item.Graph, ct); }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    planned = new RemotePlan(new Dictionary<string, IRemoteSliceRunner>(), [], $"The hive could not plan this prompt, so it all runs here: {e.Message}");
                    Console.WriteLine($"[hive] offload plan failed, running here: {e.Message}");
                }
                remote = planned?.Runners;
                computeHere = planned?.ComputeHere;
                if (planned is not null) _events.Publish(new RunEvent(PlacementEvent, PlacementData(item.Id, planned)));
            }
            result = await _executor.ExecuteAsync(item.Graph, new ExecutionOptions { PromptId = item.Id, ExtraPngInfo = item.ExtraPngInfo, PreviewMethod = item.PreviewMethod, OutputNodeIds = item.Outputs,
                Settings = RunSettings.FromJson(item.ExtraData["spawngen_settings"]), Remote = remote is { Count: > 0 } ? remote : null,
                RemoteComputeHere = remote is { Count: > 0 } ? computeHere : null }, observer, ct);
        }
        catch (OperationCanceledException)
        {
            status = "interrupted";
            var d = new JsonObject { ["prompt_id"] = item.Id };
            if (observer.Current is { } node)
            {
                d["node_id"] = node;
                d["node_type"] = item.Graph.Nodes.TryGetValue(node, out var n) ? n.ClassType : null;
            }
            d["executed"] = new JsonArray([.. observer.Executed.Select(e => (JsonNode)e)]);
            observer.Record("execution_interrupted", d);
        }
        catch (Exception ex)
        {
            RunFailed?.Invoke(ex);
            status = "error";
            errorMessage = ex is NodeExecutionException { InnerException: { } inner } ? inner.Message : ex.Message;
            errorNode = (ex as NodeExecutionException)?.NodeId;
            // The engine's observer already published execution_error for failures inside a run.
        }

        if (AfterRun is { } after)
        {
            try { await after(); }
            catch (Exception ex) { Console.WriteLine("[queue] after the run: " + ex.Message); }
        }
        if (status == "success")
        {
            RunSucceeded?.Invoke();
            observer.Record("execution_success", new JsonObject { ["prompt_id"] = item.Id });
        }
        var entry = new HistoryEntry
        {
            Number = item.Number, Id = item.Id, Graph = item.Graph, ExtraData = item.ExtraData, OutputNodes = item.Outputs, Messages = observer.Messages,
            Status = status, ErrorMessage = errorMessage, ErrorNodeId = errorNode,
            Outputs = observer.Outputs, Cached = result?.Cached ?? observer.CachedNodes, Seconds = (DateTime.UtcNow - started).TotalSeconds,
        };
        lock (_gate)
        {
            _history.Add(entry);
            if (_history.Count > HistoryLimit) _history.RemoveAt(0);
        }
        // ComfyUI ends every prompt, however it went, with "executing" for no node once the history holds it; API clients wait for it.
        _events.Publish(new RunEvent("executing", new JsonObject { ["node"] = null, ["prompt_id"] = item.Id }));
    }

    /// <summary>Turns the engine's run events into the websocket events a ComfyUI client expects, and keeps the UI outputs for the history.</summary>
    sealed class RunObserver(QueuedPrompt item, IRunEvents events) : IExecutionObserver
    {
        public Dictionary<string, JsonObject> Outputs { get; } = [];
        public List<string> CachedNodes { get; } = [];
        /// <summary>The nodes that ran to the end, in order (ComfyUI's "executed" in an error or interruption).</summary>
        public List<string> Executed { get; } = [];
        /// <summary>The node running now.</summary>
        public string? Current { get; private set; }
        public List<(string Event, JsonObject Data)> Messages { get; } = [];

        /// <summary>A status message: stamped, published, and kept for the history.</summary>
        public void Record(string name, JsonObject data)
        {
            data["timestamp"] = Now();
            Messages.Add((name, (JsonObject)data.DeepClone()));
            events.Publish(new(name, data));
        }

        JsonObject Data(string? node = null)
        {
            var d = new JsonObject { ["prompt_id"] = item.Id };
            if (node is not null) d["node"] = node;
            return d;
        }

        public void OnStart(string promptId, IReadOnlyList<string> plan) => Record("execution_start", Data());

        /// <summary>ComfyUI sends one execution_cached right after execution_start, listing every cached node (empty when none).</summary>
        public void OnCachedNodes(IReadOnlyList<string> nodeIds) =>
            Record("execution_cached", new JsonObject { ["nodes"] = new JsonArray([.. nodeIds.Select(n => (JsonNode)n)]), ["prompt_id"] = item.Id });

        public void OnNodeCached(string nodeId) => CachedNodes.Add(nodeId);

        public void OnNodeExecuting(string nodeId)
        {
            Current = nodeId;
            events.Publish(new("executing", Data(nodeId)));
        }

        public void OnNodeProgress(string nodeId, double value, double max, string? message)
        {
            var d = Data(nodeId);
            if (max > 0) { d["value"] = value; d["max"] = max; events.Publish(new("progress", d)); }
            else if (message is not null) { d["message"] = message; events.Publish(new("node_status", d)); }
        }

        public void OnNodePreview(string nodeId, byte[] png)
        {
            var d = Data(nodeId);
            d["image"] = "data:image/png;base64," + Convert.ToBase64String(png);
            events.Publish(new("preview", d) { Image = png });
        }

        public void OnNodeCachedUi(string nodeId, NodeOutputs outputs) => OnNodeExecuted(nodeId, outputs);

        public void OnNodeExecuted(string nodeId, NodeOutputs outputs)
        {
            if (!Executed.Contains(nodeId)) Executed.Add(nodeId);
            if (outputs.Ui is not { Count: > 0 } ui) return;
            var output = new JsonObject();
            foreach (var (key, value) in ui)
                output[key] = JsonSerializer.SerializeToNode(value);
            Outputs[nodeId] = output;
            var d = Data(nodeId);
            d["output"] = output.DeepClone();
            events.Publish(new("executed", d));
        }

        public void OnError(string? nodeId, Exception error)
        {
            if (error is OperationCanceledException) return;
            var d = Data();
            if (nodeId is not null) d["node_id"] = nodeId;
            var inner = error is NodeExecutionException { InnerException: { } i } ? i : error;
            if (error is NodeExecutionException nee) d["node_type"] = nee.ClassType;
            d["executed"] = new JsonArray([.. Executed.Select(e => (JsonNode)e)]);
            d["exception_message"] = inner.Message;
            d["exception_type"] = inner is ExecutionBlockedException ? "ExecutionBlocked" : inner.GetType().Name; // ComfyUI's name for it
            d["traceback"] = new JsonArray([.. (inner.StackTrace ?? "").Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => (JsonNode)(l.TrimEnd() + "\n"))]);
            d["current_inputs"] = new JsonObject();
            d["current_outputs"] = new JsonArray([.. item.Graph.Nodes.Keys.Select(k => (JsonNode)k)]);
            Record("execution_error", d);
        }
    }
}
