using System.Collections.Concurrent;
using SpawnDev.Hive;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.WebWorkers;
using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;
using SpawnGen.Hive;

namespace SpawnGen.Studio.Run;

/// <summary>
/// The engine as this page's hive membership uses it. The membership itself (connections, heartbeats, the hive's node) always stays in the page: a browser
/// has WebRTC only there, and a busy engine must not make the device look gone (TJ). The engine is in the page too, or in its worker.
/// </summary>
interface IHiveEngine
{
    /// <summary>Gets the engine ready to serve slices: its backend, and the host the hive's node asks.</summary>
    Task<(string Backend, IHiveSkillHost Host)> OpenAsync();
    /// <summary>A session to another device, before it starts.</summary>
    void Attach(SwarmSession session);
    /// <summary>The membership runs: this page's own prompts may go to other devices from now on.</summary>
    Task JoinedAsync(HiveSliceMember member);
    Task LeftAsync();
}

/// <summary>The hive's parts around a <see cref="BrowserEngine"/>, on its own thread: the peer that serves slices, the host, the planner.</summary>
sealed class HiveParts
{
    public required string Backend { get; init; }
    public required SlicePeer Peer { get; init; }
    public required SpawnGenSkillHost Host { get; init; }
    public required SpawnGen.Nodes.ML.MlRuntime Runtime { get; init; }

    public static async Task<HiveParts> CreateAsync(BrowserEngine engine)
    {
        var runtime = await engine.GetAsync();
        var backend = SliceBackend.Of(runtime.Accelerator);
        // a browser cannot tell its GPU memory (SpawnDev.ILGPU's MemorySize on WebGPU is the 2 GB buffer limit): the user's setting, else 4 GB
        long budget = runtime.ModelMemoryBytes ?? runtime.DeviceMemoryBytes ?? 4L << 30;
        var peer = new SlicePeer((graph, options, observer, ct) => engine.Queue.RunAsync(graph, options, observer, ct), backend, runtime) { QueueAhead = () => engine.Queue.Remaining };
        return new() { Backend = backend, Peer = peer, Runtime = runtime, Host = new SpawnGenSkillHost(peer, budget, engine.CachedContentIdsAsync, runtime) };
    }

    /// <summary>This device's own prompts: a sampler another member finishes sooner goes there (the offload policy). What it serves for others shows in its own panel.</summary>
    public void Join(BrowserEngine engine, ISliceRouter router, Func<string, string?> labelOf)
    {
        engine.Queue.PlanRemote = HiveOffload.For(router, labelOf, Peer, engine.Registry, engine, Runtime).PlanForQueueAsync;
        Peer.Serving += s => engine.Queue.Announce(SpawnGen.Runtime.PromptQueue.ServedEvent, ServedEvents.Data(s, labelOf));
    }
}

/// <summary>The engine in this page.</summary>
sealed class PageHiveEngine(BrowserEngine engine) : IHiveEngine
{
    readonly ConcurrentDictionary<SwarmSession, SliceClient> _clients = new();
    HiveParts? _parts;

    public async Task<(string Backend, IHiveSkillHost Host)> OpenAsync() { _parts = await HiveParts.CreateAsync(engine); return (_parts.Backend, _parts.Host); }

    public void Attach(SwarmSession session)
    {
        var slices = new SwarmSliceSession(session);
        _parts!.Peer.Attach(slices);
        _clients[session] = new SliceClient(slices);
        _ = session.Closed.ContinueWith(_ => _clients.TryRemove(session, out var _), TaskScheduler.Default);
    }

    public Task JoinedAsync(HiveSliceMember member) { _parts!.Join(engine, new HiveNodeRouter(member.Node, s => _clients.GetValueOrDefault(s)), member.LabelOf); return Task.CompletedTask; }
    public Task LeftAsync() { engine.Queue.PlanRemote = null; return Task.CompletedTask; }
}

/// <summary>What the page does for the hive's part in its worker (called from there).</summary>
public interface IHivePage
{
    /// <summary>A question for the hive's router (<see cref="SliceRouterHost"/>).</summary>
    Task<string> AskAsync(string message);
    /// <summary>Sends one slice message over a session; completes when the connection has taken it, so a slow line slows the engine's sending down.</summary>
    Task SendAsync(string session, int type, [WorkerTransfer(true)] ArrayBuffer payload, int channel);
}

/// <summary>The engine in this page's worker: every slice message goes there as JavaScript bytes, never through the page's .NET memory.</summary>
public sealed class WorkerHiveEngine(WorkerEngine worker) : IHiveEngine, IHivePage
{
    readonly ConcurrentDictionary<string, SwarmSession> _sessions = new();
    HiveSliceMember? _member;
    SliceRouterHost? _router;
    RelayedSkillHost? _host;

    async Task<(string Backend, IHiveSkillHost Host)> IHiveEngine.OpenAsync()
    {
        var engine = await worker.ServiceAsync();
        var host = _host = new RelayedSkillHost((message, _) => engine.HiveAskAsync(message));
        worker.HiveChanged = host.Notify;
        return (await engine.HiveOpenAsync(), host);
    }

    void IHiveEngine.Attach(SwarmSession session)
    {
        var id = Guid.NewGuid().ToString("N");
        var peer = Convert.ToHexString(session.PeerDevicePublicKey).ToLowerInvariant();
        _sessions[id] = session;
        // the member is not there yet for a session that opens while it starts: its label then comes with the first pick
        var opened = OpenedAsync();
        async Task<IEngineWorker> OpenedAsync() { var engine = await worker.ServiceAsync(); await engine.HiveSessionAsync(id, peer, _member?.LabelOf(peer)); return engine; }
        SliceWire.Reserve(session);
        foreach (var type in SliceWire.MessageTypes)
            session.RegisterInJS(type, SwarmRole.Worker, async m =>
            {
                using var payload = m.Payload;
                // the bytes move to the worker, so they must be all of their buffer: a view of a larger one is copied first
                using var whole = payload.Buffer;
                bool own = whole.ByteLength == payload.ByteLength;
                using var copy = own ? null : payload.Slice();
                using var part = copy?.Buffer;
                var handed = (await opened).HiveMessageAsync(id, type, part ?? whole);
                // tensors wait for the engine, which slows their sender down; a cancel does not hold the session's control messages behind it
                if (m.Channel == SwarmChannelKind.Bulk) await handed; else _ = LogAsync(handed);
            });
        static async Task LogAsync(Task handed) { try { await handed; } catch (Exception e) { Console.WriteLine($"[hive] handing a message to the engine: {e.Message}"); } }
        _ = EndAsync();
        async Task EndAsync()
        {
            string reason;
            try { reason = $"{await session.Closed}"; } catch (Exception e) { reason = e.Message; }
            _sessions.TryRemove(id, out _);
            try { await (await opened).HiveEndAsync(id, reason); } catch (Exception e) { Console.WriteLine($"[hive] telling the engine that a session ended: {e.Message}"); }
        }
    }

    async Task IHiveEngine.JoinedAsync(HiveSliceMember member)
    {
        _member = member;
        _router = new SliceRouterHost(new HiveNodeRouter(member.Node, _ => null), member.LabelOf);   // the clients are in the worker
        await (await worker.ServiceAsync()).HiveJoinedAsync();
    }

    async Task IHiveEngine.LeftAsync()
    {
        await (await worker.ServiceAsync()).HiveLeftAsync();
        _router?.Dispose();
        (_router, _member, _host, worker.HiveChanged) = (null, null, null, null);
    }

    public Task<string> AskAsync(string message) => _router?.AnswerAsync(message) ?? throw new InvalidOperationException("This browser is not in a hive.");

    public async Task SendAsync(string session, int type, ArrayBuffer payload, int channel)
    {
        using (payload)
        {
            if (!_sessions.TryGetValue(session, out var to)) throw new InvalidOperationException("The session to the peer is closed.");
            using var bytes = new Uint8Array(payload);
            await to.SendAsync((ushort)type, bytes, (SwarmChannelKind)channel);
        }
    }
}

/// <summary>The hive's part in the engine's worker (<see cref="WorkerHiveEngine"/> is the page's).</summary>
sealed class WorkerHive(BrowserEngine engine, WebWorkerService workers, SpawnDev.SpawnJS.SpawnJSRuntime js)
{
    readonly ConcurrentDictionary<string, (RelayedSliceSession Session, SliceClient Client)> _sessions = new();
    readonly SemaphoreSlim _opening = new(1, 1);
    HiveParts? _parts;
    SkillHostRelay? _host;
    RelayedSliceRouter? _router;
    IHivePage? _page;

    IHivePage Page => _page ??= (workers.DedicatedWorkerParent ?? throw new InvalidOperationException("The engine's worker has no page.")).GetService<IHivePage>();

    public async Task<string> OpenAsync()
    {
        await _opening.WaitAsync();
        try
        {
            if (_parts is null)
            {
                var parts = await HiveParts.CreateAsync(engine);
                parts.Peer.Serving += s => { if (s.Seconds is null && s.Error is null) Console.WriteLine($"[hive] the slice runs in {js.GlobalScopeName}"); };
                parts.Host.Changed += () => workers.SendEventToParents(WorkerWire.HiveChangedEvent, []);
                _router = new RelayedSliceRouter((message, _) => Page.AskAsync(message), id => _sessions.Values.FirstOrDefault(s => string.Equals(s.Session.PeerId, id, StringComparison.OrdinalIgnoreCase)).Client);
                _host = new SkillHostRelay(parts.Host);
                _parts = parts;
            }
            return _parts.Backend;
        }
        finally { _opening.Release(); }
    }

    public async Task<string> AskAsync(string message) { await OpenAsync(); return await _host!.AnswerAsync(message); }

    public async Task SessionAsync(string id, string peerId, string? label)
    {
        await OpenAsync();
        _router!.Learn(peerId, label);
        var session = new RelayedSliceSession(peerId, async (type, payload, channel, cancel) =>
        {
            cancel.ThrowIfCancellationRequested();
            using var bytes = new Uint8Array(payload.ToArray());
            using var buffer = bytes.Buffer;
            await Page.SendAsync(id, type, buffer, (int)channel);
        });
        _parts!.Peer.Attach(session);
        _sessions[id] = (session, new SliceClient(session));
    }

    public Task MessageAsync(string id, int type, ArrayBuffer payload)
    {
        using (payload)
            return _sessions.TryGetValue(id, out var s) ? s.Session.DeliverAsync((ushort)type, payload.ReadBytes()) : Task.CompletedTask;
    }

    public void End(string id, string reason) { if (_sessions.TryRemove(id, out var s)) s.Session.End(reason); }

    bool _joined;
    public async Task JoinedAsync()
    {
        await OpenAsync();
        if (!_joined) { _joined = true; _parts!.Join(engine, _router!, _router!.LabelOf); _plan = engine.Queue.PlanRemote; }
        engine.Queue.PlanRemote = _plan;
    }
    Func<SpawnGen.Engine.Graph.PromptGraph, CancellationToken, Task<SpawnGen.Engine.Execution.RemotePlan?>>? _plan;

    public void Left()
    {
        engine.Queue.PlanRemote = null;
        foreach (var id in _sessions.Keys) End(id, "this browser left the hive");
    }
}
