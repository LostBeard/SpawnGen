using System.Collections.Concurrent;
using SpawnDev.Swarm.Canonical;
using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Hive;

/// <summary>
/// The peer side of a remote slice (Hive M4's peer contract): it runs <c>PromptJson.Parse(slice)</c> with <c>OutputNodeIds</c> = the
/// requested nodes and the request's tensors as <c>ProvidedOutputs</c>, and answers with those nodes' outputs. A request for another
/// backend is refused, never run here. The executor runs one prompt at a time, so requests queue.
/// </summary>
public sealed class SlicePeer
{
    readonly PromptExecutor _executor;
    readonly ConcurrentDictionary<Guid, CancellationTokenSource> _running = new();

    /// <param name="executor">Runs the slices (its services hold this device's runtime).</param>
    /// <param name="backend">This device's backend (<see cref="SliceBackend"/>); a request for any other is refused.</param>
    readonly SpawnGen.Nodes.ML.MlRuntime? _runtime;
    readonly Func<PromptGraph, ExecutionOptions, IExecutionObserver, CancellationToken, Task<(ExecutionResult Result, IReadOnlyList<string> Models)>>? _run;

    /// <summary>
    /// A peer that runs its slices through <paramref name="run"/> (an engine's prompt queue, <c>PromptQueue.RunAsync</c>: in turn with the
    /// engine's own prompts, its model leases begun and ended as for any prompt), which returns the result and the model keys the run used.
    /// </summary>
    public SlicePeer(Func<PromptGraph, ExecutionOptions, IExecutionObserver, CancellationToken, Task<(ExecutionResult Result, IReadOnlyList<string> Models)>> run,
        string backend, SpawnGen.Nodes.ML.MlRuntime? runtime = null)
    {
        _executor = null!;
        _run = run;
        Backend = backend;
        _runtime = runtime;
    }

    /// <param name="runtime">This device's runtime, when it keeps models by budget: each slice's model leases end after it (as an engine host
    /// ends a prompt's), and <see cref="SliceRan"/> says which models the slice used.</param>
    public SlicePeer(PromptExecutor executor, string backend, SpawnGen.Nodes.ML.MlRuntime? runtime = null)
    {
        _executor = executor;
        Backend = backend;
        _runtime = runtime;
        // as an engine host does (ServerApp, BrowserEngine): with models kept by per-slice leases, the loader nodes run again each slice, so
        // every slice leases its models (a cached MODEL handle would run without a lease, unmeasured and unreported)
        if (runtime is not null) executor.ReacquireModels ??= () => runtime.KeepsModelsByBudget;
    }

    /// <summary>
    /// A slice ran here: its hive skill key (null outside a hive), the runtime's model keys it leased (empty without a runtime), and, for a
    /// skill, the model files the slice names with their content ids (null when unknown), so a host can tell which key holds which model.
    /// </summary>
    public event Action<string?, IReadOnlyList<string>, IReadOnlyList<(string Repo, string File, string ContentId, long Bytes)>?>? SliceRan;

    /// <summary>
    /// What this device serves for others, for its own UI (Seven, 2026-12-07: "the serving page logs nothing about serving"): the requester's
    /// device id (hex), the slice's node types, then (on the same call when it ended) the seconds and the error, or null while it starts.
    /// </summary>
    public event Action<ServedSlice>? Serving;

    /// <summary>One slice served for another device: <see cref="Seconds"/> is null while it runs; <see cref="Error"/> null when it ended well.</summary>
    public sealed record ServedSlice(Guid RequestId, string RequesterId, IReadOnlyList<string> NodeTypes, double? Seconds, string? Error);

    /// <summary>
    /// How many of this device's own prompts are ahead of a slice that arrives now (the engine's queue), or null when slices do not queue. A slice
    /// that must wait tells its requester so (2026-12-07: a slice waited minutes behind the serving device's own prompt with nothing shown).
    /// </summary>
    public Func<int>? QueueAhead { get; init; }

    public string Backend { get; }

    /// <summary>How many slices this peer has finished (answered with a result).</summary>
    public int Completed => _completed;
    int _completed;

    /// <summary>Slices received and not finished yet (queued behind the executor or running): the peer's queue depth.</summary>
    public int InFlight => _running.Count;

    /// <summary>Raised when a slice is received and when one finishes (the hive re-advertises the queue).</summary>
    public event Action? QueueChanged;

    readonly ConcurrentDictionary<string, (int Runs, double Seconds)> _timing = new();

    /// <summary>
    /// Measured seconds of one slice, by hive skill key: the executor's time for the slice (not the queue before it), as a running mean that
    /// leaves out each skill's FIRST run on this peer (it carries the model load and the kernel / pipeline compile; Data's review).
    /// </summary>
    public IReadOnlyDictionary<string, double> MeasuredSeconds =>
        _timing.Where(kv => kv.Value.Runs > 1).ToDictionary(kv => kv.Key, kv => kv.Value.Seconds);

    void Record(string skill, double seconds) =>
        _timing.AddOrUpdate(skill, (1, 0), (_, t) => t.Runs == 1 ? (2, seconds) : (t.Runs + 1, t.Seconds + (seconds - t.Seconds) / t.Runs));

    /// <summary>Registers the request and cancel handlers on <paramref name="session"/>. Call before <c>session.Start()</c>.</summary>
    public void Attach(SwarmSession session) => Attach(new SwarmSliceSession(session));

    /// <inheritdoc cref="Attach(SwarmSession)"/>
    public void Attach(ISliceSession session)
    {
        // a session channel runs its handlers one at a time: the slice runs in the background so a Cancel (control channel) and the
        // next request are not held behind it
        session.Register(SliceWire.RequestType, payload => { _ = RunAsync(session, payload); return Task.CompletedTask; });
        session.Register(SliceWire.CancelType, payload =>
        {
            try { if (_running.TryGetValue(SliceWire.DecodeCancel(payload), out var cts)) cts.Cancel(); }
            catch (CanonicalFormatException) { }
            return Task.CompletedTask;
        });
    }

    async Task RunAsync(ISliceSession session, byte[] payload)
    {
        var received = System.Diagnostics.Stopwatch.StartNew();
        SliceWire.SliceRequest request;
        try { request = SliceWire.DecodeRequest(payload); }
        catch (Exception e) when (e is CanonicalFormatException or OverflowException or ArgumentException)
        {
            if (SliceWire.TryRequestId(SliceWire.RequestType, payload) is { } id) await ErrorAsync(session, id, SliceWire.Codes.BadRequest, e.Message);
            return;
        }
        // "" = any backend (an interactive request: rule 10); otherwise byte-identical, only this exact backend
        if (request.Backend.Length > 0 && request.Backend != Backend)
        {
            await ErrorAsync(session, request.RequestId, SliceWire.Codes.Backend, $"This peer runs on {Backend}; the slice asks for {request.Backend}.");
            return;
        }
        using var cts = new CancellationTokenSource();
        if (!_running.TryAdd(request.RequestId, cts)) { await ErrorAsync(session, request.RequestId, SliceWire.Codes.BadRequest, "That request id is already running."); return; }
        QueueChanged?.Invoke();
        string requester = session.PeerId;
        IReadOnlyList<string> types = [];
        try { types = [.. PromptJson.Parse(request.SliceJson).Nodes.Values.Select(n => n.ClassType).Distinct()]; } catch (Exception) { }
        Console.WriteLine($"[hive] serving {string.Join(", ", types)} for device {requester[..12]}");
        Serving?.Invoke(new ServedSlice(request.RequestId, requester, types, null, null));
        string? failure = null;
        // one reporter for the whole slice: its messages go out in order, all before the result
        var reporter = new Reporter(session, request.RequestId);
        // the requester learns that its slice waits here (shown on its node as a status line until the slice's own progress replaces it)
        if (QueueAhead?.Invoke() is > 0 and var ahead && request.OutputNodeIds.Count > 0)
            reporter.OnNodeProgress(request.OutputNodeIds[0], 0, 0,
                $"waiting on the other device: {ahead} prompt{(ahead == 1 ? "" : "s")} of its own ahead");
        // the requester gone: stop
        _ = session.Closed.ContinueWith(_ => { try { cts.Cancel(); } catch (ObjectDisposedException) { } }, TaskScheduler.Default);
        var provided = new List<HostTensor>();
        try
        {
            var graph = PromptJson.Parse(request.SliceJson);
            var providedOutputs = new Dictionary<string, NodeOutputs>();
            foreach (var group in request.Provided.GroupBy(v => v.NodeId))
            {
                var values = new object?[group.Max(v => v.Slot) + 1];
                foreach (var v in group) { values[v.Slot] = v.Item; if (v.Item is HostTensor t) provided.Add(t); }
                providedOutputs[group.Key] = new NodeOutputs(values, null);
            }
            ExecutionResult result;
            IReadOnlyList<string> keys = [];
            try
            {
                var options = new ExecutionOptions { OutputNodeIds = request.OutputNodeIds, ProvidedOutputs = providedOutputs };
                if (_run is not null)
                    (result, keys) = await _run(graph, options, reporter, cts.Token).ConfigureAwait(false);
                else
                    result = await _executor.ExecuteAsync(graph, options, reporter, cts.Token).ConfigureAwait(false);
            }
            finally
            {
                // the slice's model leases end (its models stay loaded, droppable when another needs the room); which ones it used is the skill's.
                // Through an engine's queue the queue ends them and reports the keys.
                if (_run is null) keys = _runtime is null ? [] : await _runtime.EndPromptAsync().ConfigureAwait(false);
                // every slice is reported (a slice outside the hive has no skill key; a host keeps only skills)
                var files = _runtime is null || request.SkillKey is null ? null
                    : await SpawnGen.Nodes.ML.ModelIdentity.ModelFilesAsync(graph, _runtime.ModelSource).ConfigureAwait(false);
                SliceRan?.Invoke(request.SkillKey, keys, files);
            }
            if (request.SkillKey is { } skill) Record(skill, result.Elapsed.TotalSeconds);
            var outputs = new List<SliceWire.Value>();
            foreach (var id in request.OutputNodeIds)
            {
                if (!result.Outputs.TryGetValue(id, out var o)) throw new InvalidOperationException($"Node {id} gave no output.");
                for (int slot = 0; slot < o.Values.Length; slot++)
                {
                    await SliceWire.ToHostAsync(o.Values[slot]).ConfigureAwait(false);
                    outputs.Add(new SliceWire.Value(id, slot, o.Values[slot]));
                }
            }
            byte[] answer;
            try { answer = SliceWire.Encode(new SliceWire.SliceResult(request.RequestId, outputs, received.Elapsed.TotalSeconds)); }
            catch (NotSupportedException e) { await ErrorAsync(session, request.RequestId, SliceWire.Codes.Unsupported, e.Message); return; }
            // every progress and preview message goes out before the result (one channel: the requester sees them in this order)
            await reporter.FlushAsync().ConfigureAwait(false);
            await session.SendAsync(SliceWire.ResultType, answer, SwarmChannelKind.Bulk).ConfigureAwait(false);
            Interlocked.Increment(ref _completed);
        }
        catch (OperationCanceledException) when (cts.IsCancellationRequested)
        {
            failure = "cancelled";
            if (!session.Closed.IsCompleted) await ErrorAsync(session, request.RequestId, SliceWire.Codes.Cancelled, "Cancelled.");
        }
        catch (Exception e)
        {
            var inner = e is NodeExecutionException { InnerException: { } i } ? i : e;
            failure = inner.Message;
            if (!session.Closed.IsCompleted) await ErrorAsync(session, request.RequestId, SliceWire.Codes.Failed, inner.Message);
        }
        finally
        {
            _running.TryRemove(request.RequestId, out _);
            foreach (var t in provided) t.Dispose();
            QueueChanged?.Invoke();
            Console.WriteLine($"[hive] served {string.Join(", ", types)} for device {requester[..12]} in {received.Elapsed.TotalSeconds:0.#} s{(failure is null ? "" : ": " + failure)}");
            Serving?.Invoke(new ServedSlice(request.RequestId, requester, types, received.Elapsed.TotalSeconds, failure));
        }
    }

    /// <summary>
    /// Sends a slice's progress and previews back as they happen, in order, on the bulk channel with the result: Swarm orders messages
    /// within one channel only, and with progress on the control channel and previews sent unawaited, the result could overtake them
    /// (the requester then saw a remote node's last progress or its preview after the next node had started, Seven 2026-12-17). A failed
    /// send is only a missed UI update. <see cref="FlushAsync"/> waits for everything sent so far, before the result goes.
    /// </summary>
    sealed class Reporter(ISliceSession session, Guid requestId) : IExecutionObserver
    {
        readonly object _gate = new();
        Task _tail = Task.CompletedTask;

        public void OnNodeProgress(string nodeId, double value, double max, string? message) =>
            Send(SliceWire.ProgressType, SliceWire.Encode(new SliceWire.SliceProgress(requestId, nodeId, value, max, message)));
        // loading its models is most of a first run: the requester sees which node this device is on before the first step
        public void OnNodeExecuting(string nodeId) => OnNodeProgress(nodeId, 0, 0, SliceWire.Working);
        public void OnNodePreview(string nodeId, byte[] png) =>
            Send(SliceWire.PreviewType, SliceWire.Encode(new SliceWire.SlicePreview(requestId, nodeId, png)));

        void Send(ushort type, byte[] payload)
        {
            lock (_gate) _tail = SendAfterAsync(_tail, type, payload);
        }

        async Task SendAfterAsync(Task before, ushort type, byte[] payload)
        {
            await before.ConfigureAwait(false);
            try { await session.SendAsync(type, payload, SwarmChannelKind.Bulk).ConfigureAwait(false); }
            catch (Exception) { }
        }

        public Task FlushAsync() { lock (_gate) return _tail; }
    }

    static async Task ErrorAsync(ISliceSession session, Guid id, string code, string message)
    {
        try { await session.SendAsync(SliceWire.ErrorType, SliceWire.Encode(new SliceWire.SliceError(id, code, message)), SwarmChannelKind.Control).ConfigureAwait(false); }
        catch (Exception) when (session.Closed.IsCompleted) { }
    }
}
