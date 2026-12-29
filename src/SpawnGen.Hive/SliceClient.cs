using System.Collections.Concurrent;
using SpawnDev.Swarm.Canonical;
using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Hive;

/// <summary>A slice the peer refused or could not run (<see cref="Code"/> is one of <see cref="SliceWire.Codes"/>).</summary>
public sealed class RemoteSliceException(string code, string message) : Exception(message)
{
    public string Code { get; } = code;
}

/// <summary>
/// The requester side of a remote slice: sends a slice (<see cref="PromptSlicer.Upstream"/> of the nodes wanted) with the tensors that
/// enter it to the peer at the other end of a session, and returns the nodes' outputs, ready to pass as
/// <see cref="ExecutionOptions.ProvidedOutputs"/>. Cancelling stops the peer; the session closing fails every pending slice.
/// </summary>
public sealed class SliceClient
{
    readonly ISliceSession _session;
    readonly ConcurrentDictionary<Guid, TaskCompletionSource<(SliceWire.SliceResult Result, int Bytes)>> _pending = new();

    /// <summary>Registers the result and error handlers on <paramref name="session"/>. Create it before <c>session.Start()</c>.</summary>
    public SliceClient(SwarmSession session) : this(new SwarmSliceSession(session)) { }

    /// <inheritdoc cref="SliceClient(SwarmSession)"/>
    public SliceClient(ISliceSession session)
    {
        _session = session;
        session.Register(SliceWire.ResultType, payload =>
        {
            try
            {
                var r = SliceWire.DecodeResult(payload);
                if (_pending.TryRemove(r.RequestId, out var tcs)) tcs.TrySetResult((r, payload.Length));
            }
            catch (Exception e) when (e is CanonicalFormatException or OverflowException or ArgumentException)
            {
                if (SliceWire.TryRequestId(SliceWire.ResultType, payload) is { } id && _pending.TryRemove(id, out var tcs))
                    tcs.TrySetException(new RemoteSliceException(SliceWire.Codes.BadRequest, "The peer's result could not be read: " + e.Message));
            }
            return Task.CompletedTask;
        });
        session.Register(SliceWire.ProgressType, payload =>
        {
            try { var p = SliceWire.DecodeProgress(payload); if (_observers.TryGetValue(p.RequestId, out var o)) o.OnNodeProgress(p.NodeId, p.Value, p.Max, p.Message); }
            catch (CanonicalFormatException) { }
            return Task.CompletedTask;
        });
        session.Register(SliceWire.PreviewType, payload =>
        {
            try { var p = SliceWire.DecodePreview(payload); if (_observers.TryGetValue(p.RequestId, out var o)) o.OnNodePreview(p.NodeId, p.Png); }
            catch (CanonicalFormatException) { }
            return Task.CompletedTask;
        });
        session.Register(SliceWire.ErrorType, payload =>
        {
            try
            {
                var e = SliceWire.DecodeError(payload);
                if (_pending.TryRemove(e.RequestId, out var tcs))
                {
                    if (e.Code == SliceWire.Codes.Cancelled) tcs.TrySetCanceled();
                    else tcs.TrySetException(new RemoteSliceException(e.Code, e.Message));
                }
            }
            catch (CanonicalFormatException) { }
            return Task.CompletedTask;
        });
        _ = session.Closed.ContinueWith(t =>
        {
            foreach (var id in _pending.Keys)
                if (_pending.TryRemove(id, out var tcs))
                    tcs.TrySetException(new RemoteSliceException("closed", $"The session to the peer closed ({t.Result}) before the slice came back."));
        }, TaskScheduler.Default);
    }

    /// <summary>
    /// Runs <paramref name="slice"/> on the peer and returns the outputs of <paramref name="outputNodeIds"/>. <paramref name="provided"/>
    /// are outputs of nodes inside the slice that this side already has (they are not run there). Every tensor is brought to the host
    /// for the wire.
    /// </summary>
    readonly ConcurrentDictionary<Guid, IExecutionObserver> _observers = new();
    readonly object _linkGate = new();
    double _bytes, _seconds;

    /// <summary>
    /// This session's measured transfer speed: bytes per second over the requests and results sent through it, the peer's own time taken
    /// out; null before the first slice. The hive router's transfer term and the "offload at all?" decision use it.
    /// </summary>
    public double? BytesPerSecond { get { lock (_linkGate) return _seconds > 0 ? _bytes / _seconds : null; } }

    /// <summary>The bytes of the last request and result through this session, for a slice's transfer estimate.</summary>
    public long LastRequestBytes { get; private set; }
    public long LastResultBytes { get; private set; }

    /// <summary>The last slice's time on the wire (its round trip minus the peer's own time), what the hive router's link estimate takes.</summary>
    public TimeSpan LastWireTime { get; private set; }

    /// <summary>Estimated seconds to move <paramref name="bytes"/> over this session (null before anything was measured).</summary>
    public double? TransferSeconds(long bytes) => BytesPerSecond is { } speed ? bytes / speed : null;

    public Task<IReadOnlyDictionary<string, NodeOutputs>> RunAsync(PromptGraph slice, string backend, IReadOnlyList<string> outputNodeIds,
        IReadOnlyDictionary<string, NodeOutputs>? provided = null, CancellationToken cancellationToken = default) =>
        RunAsync(slice, backend, outputNodeIds, provided, null, cancellationToken, null);

    /// <param name="skillKey">The hive skill (SliceSkills.Of) the peer times the slice under.</param>
    /// <param name="observer">Gets the slice's progress and previews (from the session's threads).</param>
    public async Task<IReadOnlyDictionary<string, NodeOutputs>> RunAsync(PromptGraph slice, string backend, IReadOnlyList<string> outputNodeIds,
        IReadOnlyDictionary<string, NodeOutputs>? provided, string? skillKey, CancellationToken cancellationToken = default, IExecutionObserver? observer = null)
    {
        var values = new List<SliceWire.Value>();
        foreach (var (id, outs) in provided ?? new Dictionary<string, NodeOutputs>())
            for (int slot = 0; slot < outs.Values.Length; slot++)
            {
                await SliceWire.ToHostAsync(outs.Values[slot]).ConfigureAwait(false);
                values.Add(new SliceWire.Value(id, slot, outs.Values[slot]));
            }
        var request = new SliceWire.SliceRequest(Guid.NewGuid(), backend, PromptJson.ToJson(slice), outputNodeIds, values, skillKey);
        var payload = SliceWire.Encode(request);
        var tcs = new TaskCompletionSource<(SliceWire.SliceResult Result, int Bytes)>(TaskCreationOptions.RunContinuationsAsynchronously);
        _pending[request.RequestId] = tcs;
        if (observer is not null) _observers[request.RequestId] = observer;
        using var forget = new Unregister(() => _observers.TryRemove(request.RequestId, out _));
        if (_session.Closed.IsCompleted) { _pending.TryRemove(request.RequestId, out _); throw new RemoteSliceException("closed", "The session to the peer is closed."); }
        using var cancel = cancellationToken.Register(() =>
        {
            _ = _session.SendAsync(SliceWire.CancelType, SliceWire.EncodeCancel(request.RequestId), SwarmChannelKind.Control);
            if (_pending.TryRemove(request.RequestId, out var p)) p.TrySetCanceled(cancellationToken);
        });
        var roundTrip = System.Diagnostics.Stopwatch.StartNew();
        await _session.SendAsync(SliceWire.RequestType, payload, SwarmChannelKind.Bulk, cancellationToken).ConfigureAwait(false);
        var (result, resultBytes) = await tcs.Task.ConfigureAwait(false);
        double wire = roundTrip.Elapsed.TotalSeconds - result.RunSeconds;
        LastRequestBytes = payload.Length;
        LastResultBytes = resultBytes;
        LastWireTime = TimeSpan.FromSeconds(Math.Max(0, wire));
        if (wire > 0)
            lock (_linkGate) { _bytes += payload.Length + resultBytes; _seconds += wire; }
        var outputs = new Dictionary<string, NodeOutputs>();
        foreach (var group in result.Outputs.GroupBy(v => v.NodeId))
        {
            var vals = new object?[group.Max(v => v.Slot) + 1];
            foreach (var v in group) vals[v.Slot] = v.Item;
            outputs[group.Key] = new NodeOutputs(vals, null);
        }
        foreach (var id in outputNodeIds)
            if (!outputs.ContainsKey(id)) throw new RemoteSliceException(SliceWire.Codes.Failed, $"The peer sent no output for node {id}.");
        return outputs;
    }
}

sealed class Unregister(Action action) : IDisposable
{
    public void Dispose() => action();
}

/// <summary>The backend a slice must run on: the accelerator type and device name (an OpenCL RX 590 and a WebGPU one differ numerically).</summary>
public static class SliceBackend
{
    public static string Of(ILGPU.Runtime.Accelerator accelerator) => $"{accelerator.AcceleratorType}/{accelerator.Name}";
}

/// <summary>
/// A peer at the other end of a Swarm session as an <see cref="IRemoteSliceRunner"/>: mark a node with it in
/// <see cref="ExecutionOptions.Remote"/> and the executor sends that node's slice there, in parallel with the rest of the prompt.
/// </summary>
public sealed class SwarmSliceRunner(SliceClient client, string backend) : IRemoteSliceRunner
{
    public string Backend { get; } = backend;

    public Task<IReadOnlyDictionary<string, NodeOutputs>> RunAsync(PromptGraph slice, IReadOnlyList<string> outputNodeIds,
        IReadOnlyDictionary<string, NodeOutputs>? provided, CancellationToken cancellationToken, IExecutionObserver? observer = null) =>
        client.RunAsync(slice, Backend, outputNodeIds, provided, null, cancellationToken, observer);
}
