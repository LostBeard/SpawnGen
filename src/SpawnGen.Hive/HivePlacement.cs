using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using SpawnDev.Hive;
using SpawnDev.Hive.Planning;
using SpawnDev.Hive.Wire;
using SpawnDev.Swarm.Transport;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Hive;

/// <summary>
/// A peer's side of SpawnDev.Hive for SpawnGen (Hive M2 / M4): what this device advertises so the planner can place slices on it. Models
/// load in turns (each must fit alone: <see cref="HiveFitMode.Turns"/>), so a load directive is accepted at once and the models are loaded
/// when a slice runs; the resident set is what the hive placed here, the cached set is what this device holds on disk.
/// </summary>
public sealed class SpawnGenSkillHost : IHiveSkillHost
{
    readonly SlicePeer _peer;
    readonly Func<Task<IReadOnlyList<string>>> _cached;
    readonly ConcurrentDictionary<string, HiveResidentModel> _resident = new();

    /// <param name="peer">The slice peer of this device (its queue is advertised).</param>
    /// <param name="budgetBytes">The model budget (the accelerator's memory).</param>
    /// <param name="cached">The content ids of the models this device has on disk (models folder, hosted cache).</param>
    readonly SpawnGen.Nodes.ML.MlRuntime? _runtime;
    readonly ConcurrentDictionary<string, HiveSkill> _skills = new();
    readonly ConcurrentDictionary<string, (IReadOnlyList<string> Keys, IReadOnlyList<(string Repo, string File, string ContentId, long Bytes)> Files)> _skillRuns = new();

    /// <param name="runtime">This device's runtime. With it the host advertises what is REALLY loaded: a skill's models are resident while every
    /// model its last slice leased is still kept by the runtime, at the bytes the runtime measured (ML 5.8.48), so a model that will be swapped
    /// out is not claimed (Data's review; Hive finding G). Without it (tests), a placed skill counts as resident.</param>
    public SpawnGenSkillHost(SlicePeer peer, long budgetBytes, Func<Task<IReadOnlyList<string>>> cached, SpawnGen.Nodes.ML.MlRuntime? runtime = null)
    {
        _peer = peer;
        BudgetBytes = budgetBytes;
        _cached = cached;
        _runtime = runtime;
        peer.QueueChanged += () => Changed?.Invoke();
        peer.SliceRan += (skill, keys, files) => { if (skill is not null && keys.Count > 0 && files is not null) _skillRuns[skill] = (keys, files); Changed?.Invoke(); };
        // the device's speed for first placements, measured once; the next advert carries it
        if (runtime is not null) _ = DeviceSpeed.FactorAsync(runtime.Accelerator).ContinueWith(_ => Changed?.Invoke(), TaskScheduler.Default);
    }

    /// <summary>
    /// The resident models by content id from the runtime. A model is resident when the runtime still keeps the keys its last slice used for
    /// that model's file (SpawnGen's model keys name the file they load: "anima-qwen:{repo}/{file}") and those keys hold device memory: the
    /// bytes are theirs, as measured (ML 5.8.48). A model whose keys hold nothing between runs (Anima's text encoder frees its weights after
    /// each encode) is on disk, not resident, and is not claimed; neither is one whose keys were dropped.
    /// </summary>
    IReadOnlyList<HiveResidentModel> MeasuredResident()
    {
        if (_runtime is null || !_runtime.KeepsModelsByBudget) return [];
        var kept = _runtime.Residency.Resident.ToDictionary(m => m.Key, StringComparer.Ordinal);
        // what the runtime MEASURED per key (ML 5.8.48: -1 = never measured; a resident entry's Bytes is only the working value, e.g. a reservation)
        var measured = _runtime.Residency.Known.ToDictionary(m => m.Key, m => m.DeviceBytes, StringComparer.Ordinal);
        long nowMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(), nowTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        var byModel = new Dictionary<string, HiveResidentModel>(StringComparer.Ordinal);
        foreach (var (_, (keys, files)) in _skillRuns)
            foreach (var f in files)
            {
                var mine = keys.Where(k => k.EndsWith(":" + f.Repo + "/" + f.File, StringComparison.Ordinal)).ToList();
                if (mine.Count == 0 || !mine.All(kept.ContainsKey)) continue;
                var held = mine.Select(k => kept[k]).ToList();
                if (!mine.All(k => measured.GetValueOrDefault(k, -1) > 0)) continue;   // nothing measured on the device for it: on disk, not resident
                long bytes = mine.Sum(k => measured[k]);
                // a key that keeps only scraps (Anima's text encoder: 40 bytes once its weights are freed after an encode) does not hold the
                // model: loaded weights are about the file's size, so less than a quarter of it is "on disk, not resident"
                if (bytes < f.Bytes / 4) continue;
                long lastUsedMs = nowMs - (long)((nowTicks - held.Max(m => m.LastUsedTimestamp)) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
                var r = new HiveResidentModel(f.ContentId, bytes, HiveModelState.Ready, Leases: held.Max(m => m.Leases), LastUsedMs: lastUsedMs);
                if (!byModel.TryGetValue(f.ContentId, out var had) || had.LastUsedMs < r.LastUsedMs) byModel[f.ContentId] = r;
            }
        return [.. byModel.Values];
    }

    public long BudgetBytes { get; }

    public event Action? Changed;

    // what the last advert reported as on this device's disk (CanServeLocally is synchronous; the advert refreshes it every interval)
    volatile IReadOnlyList<string> _lastCached = [];

    public async Task<HiveHostState> GetStateAsync()
    {
        var cached = await _cached().ConfigureAwait(false);
        _lastCached = cached;
        IReadOnlyList<HiveResidentModel> resident = _runtime is null ? [.. _resident.Values] : MeasuredResident();
        double speed = _runtime is null ? 1.0 : await DeviceSpeed.FactorAsync(_runtime.Accelerator).ConfigureAwait(false);
        return new(_peer.Backend, BudgetBytes, resident, cached, _peer.InFlight, _peer.MeasuredSeconds, speed, true, []);
    }

    /// <summary>
    /// Whether this device can run the skill's slices itself whatever the planner placed (Hive 0.2.3): the backend matches and every model is
    /// on this device's disk and fits its budget alone (models load in turns). The router then counts this device as a candidate with no
    /// transfer, so a requester keeps its own work when moving it costs more than it saves.
    /// </summary>
    public bool CanServeLocally(HiveSkill skill) => CanServe(skill, _peer.Backend, BudgetBytes, _lastCached);

    internal static bool CanServe(HiveSkill skill, string backend, long budgetBytes, IReadOnlyList<string> cached) =>
        (skill.RequiredBackend is null || skill.RequiredBackend == backend) && skill.Models.All(m => m.Bytes <= budgetBytes && cached.Contains(m.Key));

    public Task<HiveHostResult> LoadAsync(HiveSkill skill, IReadOnlyList<string> models, IReadOnlyList<string>? mayEvict, IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        if (skill.RequiredBackend is { } wanted && wanted != _peer.Backend)
            return Task.FromResult(new HiveHostResult(HiveAckStatus.Refused, $"This peer runs on {_peer.Backend}; the skill needs {wanted}."));
        foreach (var m in skill.Models.Where(m => m.Bytes > BudgetBytes))
            return Task.FromResult(new HiveHostResult(HiveAckStatus.Refused, $"Model {m.Key} ({m.Bytes} bytes) does not fit this peer's budget ({BudgetBytes})."));
        _skills[skill.Key] = skill;
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        // with a runtime, nothing is claimed until a slice has really loaded the models (MeasuredResident); models load in turns when it runs
        if (_runtime is null)
            foreach (var m in skill.Models.Where(m => models.Contains(m.Key)))
                _resident[m.Key] = new HiveResidentModel(m.Key, m.Bytes, HiveModelState.Ready, LastUsedMs: now);
        progress?.Report(1);
        Changed?.Invoke();
        return Task.FromResult(new HiveHostResult(HiveAckStatus.Ready));
    }

    public Task<HiveHostResult> UnloadAsync(string skillKey, IReadOnlyList<string> models)
    {
        foreach (var m in models) _resident.TryRemove(m, out _);
        Changed?.Invoke();
        return Task.FromResult(new HiveHostResult(HiveAckStatus.Ready));
    }
}

/// <summary>Builds a slice's <see cref="HiveSkill"/>: its models by content id, fitted in turns, on one backend.</summary>
public static class SliceSkills
{
    /// <summary>The skill of a set of models (content id, bytes): the key is a hash of the sorted content ids, so every device names it the same.</summary>
    /// <param name="backend">The backend a peer must run on (byte-identical results), or null for any backend (interactive).</param>
    public static HiveSkill Of(IEnumerable<(string ContentId, long Bytes)> models, string? backend)
    {
        var list = models.DistinctBy(m => m.ContentId).OrderBy(m => m.ContentId, StringComparer.Ordinal).ToList();
        var key = "spawngen:" + Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join("\n", list.Select(m => m.ContentId))))).ToLowerInvariant()[..32];
        return new HiveSkill(key, [.. list.Select(m => new HiveModel(m.ContentId, m.Bytes))], HiveFitMode.Turns, backend);
    }
}

/// <summary>
/// Places a slice through the hive: each run asks <see cref="HiveNode.PickAsync"/> for the peer that would finish it first and sends the
/// slice there. A peer that refuses (another backend, a stale placement) is reported stale and the next pick is taken; a peer that drops
/// is excluded for this request. When the planner says this device, the slice runs on <paramref name="local"/>, a second executor of this
/// device (the prompt's own executor is busy running the prompt).
/// </summary>
/// <summary>A remote runner that knows the name of the device it sends to (for the UI's placement labels).</summary>
public interface INamedRunner { string DeviceName { get; } }

public sealed class HiveSliceRunner(ISliceRouter router, HiveSkill skill, double expectedSeconds, PromptExecutor local, int attempts = 6) : IRemoteSliceRunner
{
    public HiveSliceRunner(HiveNode node, HiveSkill skill, double expectedSeconds, Func<SwarmSession, SliceClient?> clientFor, PromptExecutor local, int attempts = 6)
        : this(new HiveNodeRouter(node, clientFor), skill, expectedSeconds, local, attempts) { }

    /// <summary>Where each request ended up (a peer id, or "local"), for tests and logs.</summary>
    public ConcurrentQueue<string> Served { get; } = new();

    /// <summary>A route already picked for the first request (<see cref="HiveOffload"/> picks before the prompt starts); this runner owns it.</summary>
    public ISliceRoute? Picked { get; set; }

    /// <summary>The picked device's name for the UI (its registry label), set by the planner.</summary>
    public string? DeviceName { get; set; }

    /// <summary>The request id the picked route was picked with.</summary>
    public Guid PickedRequestId { get; set; }

    long _lastResultBytes;

    /// <summary>
    /// The bytes a run of this slice moves: what goes out (the slice and its provided tensors) plus what came back last time (the router
    /// charges a peer transferBytes / its link speed; this device costs nothing, so a slice whose tensors cost more than its compute
    /// saves stays here: the offload policy's rule 3).
    /// </summary>
    public long TransferBytes(PromptGraph slice, IReadOnlyDictionary<string, NodeOutputs>? provided)
    {
        long bytes = PromptJson.ToJson(slice).Length + Interlocked.Read(ref _lastResultBytes);
        foreach (var outs in provided?.Values ?? [])
            foreach (var v in outs.Values)
                bytes += v switch
                {
                    HostTensor t => (long)t.Length * sizeof(float),
                    SpawnGen.Nodes.ML.Conditioning c => c.Entries.Sum(e => (long)e.Embeddings.Length * sizeof(float) + (e.Pooled?.Length ?? 0) * sizeof(float)),
                    _ => 0,
                };
        return bytes;
    }

    public async Task<IReadOnlyDictionary<string, NodeOutputs>> RunAsync(PromptGraph slice, IReadOnlyList<string> outputNodeIds,
        IReadOnlyDictionary<string, NodeOutputs>? provided, CancellationToken cancellationToken, IExecutionObserver? observer = null)
    {
        var picked = Picked;
        Picked = null;
        var requestId = picked is null ? Guid.NewGuid() : PickedRequestId;
        var exclude = new List<string>();
        Exception? last = null;
        for (int attempt = 0; attempt < attempts; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var route = attempt == 0 && picked is not null ? picked
                : await router.PickAsync(skill, expectedSeconds, requestId, TransferBytes(slice, provided), exclude, cancellationToken).ConfigureAwait(false);
            if (route.Here)
            {
                var r = await local.ExecuteAsync(slice, new ExecutionOptions { OutputNodeIds = outputNodeIds, ProvidedOutputs = provided },
                    observer, cancellationToken).ConfigureAwait(false);
                Served.Enqueue("local");
                return r.Outputs;
            }
            if (route.Client is not { } client) { exclude.Add(route.PeerId); continue; }
            try
            {
                var outputs = await client.RunAsync(slice, skill.RequiredBackend ?? "", outputNodeIds, provided, skill.Key, cancellationToken, observer).ConfigureAwait(false);
                // the measured link goes to the router, which scores the next pick with it
                router.ReportTransfer(route.PeerId, client.LastRequestBytes + client.LastResultBytes, client.LastWireTime);
                Interlocked.Exchange(ref _lastResultBytes, client.LastResultBytes);
                Served.Enqueue(route.PeerId);
                return outputs;
            }
            catch (RemoteSliceException e) when (e.Code == "closed") { last = e; exclude.Add(route.PeerId); }
            catch (RemoteSliceException e) when (e.Code is SliceWire.Codes.Backend or SliceWire.Codes.Unsupported) { last = e; router.ReportStale(route.PeerId, skill.Key); }
        }
        throw new RemoteSliceException(SliceWire.Codes.Failed, $"No peer ran the slice after {attempts} attempts" + (last is null ? "." : $": {last.Message}"));
    }
}

/// <summary>What a device serves for others, as SpawnGen.Runtime's run event (both the browser and the desktop host publish it).</summary>
public static class ServedEvents
{
    /// <summary>The event data for <paramref name="s"/>, the requester named by its registry label when it has one.</summary>
    public static System.Text.Json.Nodes.JsonObject Data(SlicePeer.ServedSlice s, Func<string, string?> label) => new()
    {
        ["request"] = s.RequestId.ToString(), ["requester"] = label(s.RequesterId) ?? "device " + s.RequesterId[..Math.Min(12, s.RequesterId.Length)],
        ["nodes"] = new System.Text.Json.Nodes.JsonArray([.. s.NodeTypes.Select(t => (System.Text.Json.Nodes.JsonNode)t)]),
        ["seconds"] = s.Seconds, ["error"] = s.Error,
    };
}

/// <summary>
/// Which nodes of a prompt run on other devices of the hive (the offload policy, docs/PLANS.md M4 (f)), decided before the prompt starts:
/// <list type="bullet">
/// <item>Candidates (rules 1 and 11): samplers, nodes that take a MODEL and give a LATENT, that feed no other sampler, so a chain (a hi-res
/// second pass) goes whole and the cut is on a LATENT edge; a sampler's single consumer that needs nothing else (a VAE decode from the same
/// checkpoint) goes with it. Independent samplers are placed separately (rule 8).</item>
/// <item>The skill is the slice's real model files by content id (a slice with an unknown file is not placed); the router picks the peer that
/// finishes first, transfer included (rule 3), this device among them. When it picks this device the node stays an ordinary local node
/// (its usual caching); otherwise it is marked remote with a <see cref="HiveSliceRunner"/> holding that pick.</item>
/// </list>
/// </summary>
/// <param name="backend">Null: any backend (interactive, rule 10); a backend string: byte-identical, only peers on it.</param>
/// <param name="local">An executor of this device for a failover that lands here.</param>
/// <param name="expectedSeconds">This device's measured seconds for a skill key, or null (then <paramref name="defaultSeconds"/>).</param>
public sealed class HiveOffload(ISliceRouter router, NodeRegistry registry, SpawnDev.ILGPU.ML.Hub.IModelSource source, PromptExecutor local, string? backend,
    Func<string, double?>? expectedSeconds = null, double defaultSeconds = 10)
{
    public HiveOffload(HiveNode node, Func<SwarmSession, SliceClient?> clientFor, NodeRegistry registry, SpawnDev.ILGPU.ML.Hub.IModelSource source, PromptExecutor local,
        string? backend, Func<string, double?>? expectedSeconds = null, double defaultSeconds = 10)
        : this(new HiveNodeRouter(node, clientFor), registry, source, local, backend, expectedSeconds, defaultSeconds) { }

    /// <summary>
    /// A member's planner for its own queued prompts: any backend (interactive), its failover executor on <paramref name="services"/>, the
    /// expected seconds of a skill from this device's own measured runs.
    /// </summary>
    public static HiveOffload For(HiveSliceMember member, SlicePeer peer, NodeRegistry registry, IServiceProvider services, SpawnGen.Nodes.ML.MlRuntime runtime) =>
        For(new HiveNodeRouter(member.Node, member.ClientFor), member.LabelOf, peer, registry, services, runtime);

    /// <summary>The same with a router that is somewhere else (<see cref="ISliceRouter"/>).</summary>
    public static HiveOffload For(ISliceRouter router, Func<string, string?> labelOf, SlicePeer peer, NodeRegistry registry, IServiceProvider services, SpawnGen.Nodes.ML.MlRuntime runtime) =>
        new(router, registry, runtime.ModelSource,
            new PromptExecutor(registry, services) { ReacquireModels = () => runtime.KeepsModelsByBudget }, backend: null,
            key => peer.MeasuredSeconds.TryGetValue(key, out var s) ? s : null)
        { DeviceLabel = labelOf, SelfSpeedFactor = () => DeviceSpeed.Known(runtime.Accelerator) ?? 1.0 };

    /// <summary>
    /// This device's speed factor (<see cref="DeviceSpeed"/>): the hive takes expected seconds in REFERENCE-device seconds (Seven, 2026-12-07), so
    /// this device's own measured time is multiplied by it before it is passed on. Null: 1.0.
    /// </summary>
    public Func<double>? SelfSpeedFactor { get; init; }

    /// <summary>A device's label for the UI from its id (hex public key), or null when the registry does not name it.</summary>
    public Func<string, string?>? DeviceLabel { get; init; }

    /// <summary>For PromptQueue.PlanRemote: the runners and where every node of the prompt runs, for the UI.</summary>
    public async Task<RemotePlan?> PlanForQueueAsync(PromptGraph graph, CancellationToken cancellationToken)
    {
        var plan = await PlanWithPlacementsAsync(graph, cancellationToken).ConfigureAwait(false);
        foreach (var p in plan.Placements.Where(p => p.Reason is not null)) Console.WriteLine($"[hive] {p.NodeId} -> {p.Device}: {p.Reason}");
        if (plan.Note is { } note) Console.WriteLine($"[hive] {note}");
        return plan;
    }

    /// <summary>
    /// Why the router picked what it picked, from its own estimates (SpawnDev.Hive 0.3.6 HiveRoute.Candidates: seconds per request, the queue
    /// ahead, transfer): "about 8 s there (2 s of it moving data) vs about 30 s here".
    /// </summary>
    string Why(ISliceRoute route, bool here)
    {
        static string S(double s) => s < 10 ? $"{s:0.#} s" : $"{s:0} s";
        static string Detail(HiveRouteEstimate e)
        {
            // what the estimate holds besides the work itself (Hive 0.3.6: ReadySeconds = loading or downloading the models first)
            var parts = new List<string>();
            if (e.ReadySeconds >= 0.5) parts.Add($"{S(e.ReadySeconds)} to get its models ready");
            if (e.TransferSeconds >= 0.5) parts.Add($"{S(e.TransferSeconds)} moving data");
            if (e.Outstanding > 0) parts.Add($"{e.Outstanding} ahead in its queue");
            return S(e.EstimatedSeconds) + (parts.Count > 0 ? " (" + string.Join(", ", parts) + ")" : "");
        }
        var all = route.Candidates;
        var self = all.FirstOrDefault(c => c.IsSelf);
        var best = all.Where(c => !c.IsSelf).OrderBy(c => c.EstimatedSeconds).FirstOrDefault();
        if (here)
            return best is null ? "no other device can take it"
                : self is null ? "it finishes first here"
                : $"about {Detail(self)} here vs {Detail(best)} on {Name(best.PeerId)}";
        var chosen = all.FirstOrDefault(c => c.PeerId == route.PeerId);
        string there = chosen is null ? "it finishes first there" : $"about {Detail(chosen)} there";
        return self is null ? there + " (this device is not a candidate: the model is not on its disk, not for its backend, or too big for it)" : $"{there} vs {Detail(self)} here";
    }

    /// <summary>A peer's name for the UI: its label in the registry, else the start of its key.</summary>
    string Name(string peerId) => DeviceLabel?.Invoke(peerId) is { Length: > 0 } label ? label : "device " + peerId[..Math.Min(12, peerId.Length)];

    /// <summary>
    /// <see cref="PlanAsync"/> with every node's placement: a candidate placed elsewhere names the device and why, a candidate kept here says why,
    /// every other node runs here (no reason: the hive never considers it). <see cref="RemotePlan.Note"/> says so when the prompt has nothing
    /// the hive could take.
    /// </summary>
    public async Task<RemotePlan> PlanWithPlacementsAsync(PromptGraph graph, CancellationToken cancellationToken = default)
    {
        var reasons = new Dictionary<string, (string Device, bool Here, string Reason)>(StringComparer.Ordinal);
        var computeHere = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
        var remote = await PlanAsync(graph, cancellationToken, reasons, computeHere).ConfigureAwait(false);
        var placements = Placements(graph, remote, reasons, computeHere);
        string? note = reasons.Count == 0
            ? "Nothing in this workflow can run on another device of the hive yet: samplers can (a node that takes a MODEL and gives a LATENT), and "
              + "whole model nodes such as LTX-Video and FLUX.2 Klein."
            : null;
        return new RemotePlan(remote, placements, note, computeHere.Count > 0 ? computeHere : null);
    }

    /// <summary>The runners of the last plan, by node id (tests and logs read where each slice went).</summary>
    public IReadOnlyDictionary<string, HiveSliceRunner> Last { get; private set; } = new Dictionary<string, HiveSliceRunner>();

    /// <summary>
    /// Where each node of <paramref name="graph"/> runs given its remote nodes: the executor pulls nodes from the outputs and a remote node's value
    /// comes back whole, so a node runs HERE when a path from an output reaches it without passing through a remote node, and on a remote node's
    /// device when it is in that node's slice (both, when both). <paramref name="reasons"/> gives the planner's words for its candidates.
    /// </summary>
    public static List<NodePlacement> Placements(PromptGraph graph, IReadOnlyDictionary<string, IRemoteSliceRunner> remote,
        IReadOnlyDictionary<string, (string Device, bool Here, string Reason)> reasons, IReadOnlyDictionary<string, IReadOnlyList<string>>? computeHere = null)
    {
        var remoteIds = remote.Keys.ToHashSet(StringComparer.Ordinal);
        var here = new HashSet<string>(StringComparer.Ordinal);
        var sinks = graph.Nodes.Keys.Where(k => !graph.Nodes.Values.Any(n => n.Inputs.Values.Any(i => i.IsLink && i.NodeId == k))).ToList();
        // nodes computed here for a remote node (and what they need) run here; the other device takes their outputs and does not run them
        var provided = computeHere?.Where(kv => remoteIds.Contains(kv.Key)).SelectMany(kv => kv.Value).ToHashSet(StringComparer.Ordinal) ?? [];
        var stack = new Stack<string>(sinks.Where(k => !remoteIds.Contains(k)).Concat(provided));
        while (stack.Count > 0)
        {
            var id = stack.Pop();
            if (!here.Add(id)) continue;
            foreach (var input in graph.Nodes[id].Inputs.Values)
                if (input.IsLink && input.NodeId is { } up && graph.Nodes.ContainsKey(up) && !remoteIds.Contains(up)) stack.Push(up);
        }
        var elsewhere = new Dictionary<string, List<string>>(StringComparer.Ordinal);   // node -> device names
        foreach (var (rid, runner) in remote)
        {
            var name = runner is HiveSliceRunner h && h.DeviceName is { } n ? n : runner is INamedRunner named ? named.DeviceName : "another device";
            var given = computeHere?.GetValueOrDefault(rid) ?? [];
            // the remote run pulls from its node and stops at the provided outputs: their upstream does not run there
            var there = new HashSet<string>(StringComparer.Ordinal);
            var walk = new Stack<string>([rid]);
            while (walk.Count > 0)
            {
                var id = walk.Pop();
                if (given.Contains(id) || !there.Add(id)) continue;
                foreach (var input in graph.Nodes[id].Inputs.Values)
                    if (input.IsLink && input.NodeId is { } up && graph.Nodes.ContainsKey(up)) walk.Push(up);
            }
            foreach (var id in there)
                (elsewhere.TryGetValue(id, out var list) ? list : elsewhere[id] = []).Add(name);
        }
        var placements = new List<NodePlacement>();
        foreach (var id in graph.Nodes.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            reasons.TryGetValue(id, out var r);
            if (elsewhere.TryGetValue(id, out var devices))
            {
                var names = string.Join(", ", devices.Distinct());
                if (here.Contains(id)) placements.Add(new NodePlacement(id, "this device, " + names, true, r.Reason ?? $"needed here and on {names}"));
                else placements.Add(new NodePlacement(id, names, false, r.Reason ?? $"part of the work sent to {names}"));
            }
            else placements.Add(new NodePlacement(id, "this device", true, r.Reason));
        }
        return placements;
    }

    /// <summary>The prompt's nodes that may go to another device (rules 1, 8, 11).</summary>
    public IReadOnlyList<string> Candidates(PromptGraph graph)
    {
        var samplers = graph.Nodes.Where(kv => IsSampler(kv.Value) || IsModelNode(kv.Value)).Select(kv => kv.Key).ToHashSet(StringComparer.Ordinal);
        // a sampler upstream of another goes with it
        var inner = new HashSet<string>(StringComparer.Ordinal);
        foreach (var s in samplers)
            foreach (var up in PromptSlicer.Upstream(graph, s).Nodes.Keys)
                if (up != s && samplers.Contains(up)) inner.Add(up);
        // a model node is sent alone: its consumers (Save Animated WEBP, ...) stay here, where the person sees and keeps the result
        return [.. samplers.Where(s => !inner.Contains(s)).Select(s => IsModelNode(graph.Nodes[s]) ? s : Extend(graph, s)).Distinct().OrderBy(s => s, StringComparer.Ordinal)];
    }

    /// <summary>
    /// Rule 1 (no ping-pong of loads): the sampler's one consumer that adds no model of its own goes with it, e.g. a VAE decode whose VAE comes
    /// from the sampler's own checkpoint loader. Sent alone, the sampler would leave this device loading that checkpoint just to decode.
    /// </summary>
    string Extend(PromptGraph graph, string sampler)
    {
        var mine = PromptSlicer.Upstream(graph, sampler).Nodes.Keys.ToHashSet(StringComparer.Ordinal);
        var takers = graph.Nodes.Where(kv => kv.Value.Inputs.Values.Any(i => i.IsLink && i.NodeId == sampler)).Select(kv => kv.Key).ToList();
        if (takers.Count != 1) return sampler;
        var taker = takers[0];
        // an output node (Save Image, Preview) stays here: its files and its result in the UI belong to this device
        if (registry.GetSchema(graph.Nodes[taker].ClassType) is { IsOutputNode: true }) return sampler;
        var adds = PromptSlicer.Upstream(graph, taker).Nodes.Where(kv => !mine.Contains(kv.Key) && kv.Key != taker).ToList();
        bool addsModels = adds.Any(kv => SpawnGen.Nodes.ML.ModelIdentity.Of(kv.Value) is not null) || SpawnGen.Nodes.ML.ModelIdentity.Of(graph.Nodes[taker]) is not null;
        return addsModels || adds.Count > 0 ? sampler : taker;
    }

    /// <summary>A one-node model (LTX-Video, FLUX.2 Klein, ...): the whole node can go, named by the files it loads (BuiltInModels).</summary>
    static bool IsModelNode(PromptNode n) => SpawnGen.Nodes.ML.BuiltInModels.Has(n.ClassType);

    /// <summary>
    /// The nodes of <paramref name="slice"/> (the remote node <paramref name="remoteId"/>'s upstream) to run HERE and send as provided outputs:
    /// those that need no model (no model files, no sampler or model node upstream) and feed a node that does. A Load Image reads this device's
    /// input folder, which the other device does not have (found 2026-12-07: nothing carried it, so img2img in a hive asked a peer for a file
    /// it did not hold).
    /// </summary>
    public static IReadOnlyList<string> ComputeHereFor(PromptGraph slice, string remoteId, Func<PromptNode, bool> isModelish)
    {
        var tainted = new Dictionary<string, bool>(StringComparer.Ordinal);
        bool Tainted(string id)
        {
            if (tainted.TryGetValue(id, out var t)) return t;
            tainted[id] = true;   // a cycle is not a pure input
            var n = slice.Nodes[id];
            t = id == remoteId || isModelish(n) || SpawnGen.Nodes.ML.ModelIdentity.Of(n) is not null
                || n.Inputs.Values.Any(i => i.IsLink && i.NodeId is { } up && slice.Nodes.ContainsKey(up) && Tainted(up));
            return tainted[id] = t;
        }
        return [.. slice.Nodes.Keys.Where(id => !Tainted(id)
            && slice.Nodes.Any(kv => Tainted(kv.Key) && kv.Value.Inputs.Values.Any(i => i.IsLink && i.NodeId == id)))
            .OrderBy(id => id, StringComparer.Ordinal)];
    }

    bool IsSampler(PromptNode n) =>
        registry.GetSchema(n.ClassType) is { } schema
        && schema.Outputs.Any(o => o.Type.Name == "LATENT")
        && schema.Inputs.Any(i => i.Type.Name == "MODEL");

    /// <summary>The remote nodes of <paramref name="graph"/> with their runners (empty: everything runs here).</summary>
    /// <param name="reasons">When given, gets each candidate's placement: (device, here, why).</param>
    /// <param name="computeHere">When given, gets each remote node's <see cref="ComputeHereFor"/> list (non-empty ones only).</param>
    public async Task<IReadOnlyDictionary<string, IRemoteSliceRunner>> PlanAsync(PromptGraph graph, CancellationToken cancellationToken = default,
        IDictionary<string, (string Device, bool Here, string Reason)>? reasons = null, IDictionary<string, IReadOnlyList<string>>? computeHere = null)
    {
        var remote = new Dictionary<string, IRemoteSliceRunner>(StringComparer.Ordinal);
        var last = new Dictionary<string, HiveSliceRunner>(StringComparer.Ordinal);
        foreach (var id in Candidates(graph))
        {
            var slice = PromptSlicer.Upstream(graph, id);
            if (await SpawnGen.Nodes.ML.ModelIdentity.ModelsAsync(slice, source, cancellationToken).ConfigureAwait(false) is not { Count: > 0 } models)
            {
                reasons?.Add(id, ("this device", true, "kept here: its model files are not known by content, so no other device can be matched to them"));
                continue;
            }
            var skill = SliceSkills.Of(models, backend);
            double? measured = expectedSeconds?.Invoke(skill.Key);
            // this device's seconds to reference-device seconds (what every device's planner and router work in); the default is one already
            double seconds = measured is { } own ? own * (SelfSpeedFactor?.Invoke() ?? 1.0) : defaultSeconds;
            var runner = new HiveSliceRunner(router, skill, seconds, local);
            var requestId = Guid.NewGuid();
            var route = await router.PickAsync(skill, seconds, requestId, runner.TransferBytes(slice, null), [], cancellationToken).ConfigureAwait(false);
            if (route.Here)
            {
                reasons?.Add(id, ("this device", true, "kept here: " + Why(route, here: true)));
                route.Dispose();
                continue;   // this device finishes first: an ordinary local node
            }
            runner.Picked = route;
            runner.PickedRequestId = requestId;
            runner.DeviceName = Name(route.PeerId);
            if (ComputeHereFor(slice, id, n => IsSampler(n) || IsModelNode(n)) is { Count: > 0 } mine) computeHere?.Add(id, mine);
            remote[id] = last[id] = runner;
            reasons?.Add(id, (runner.DeviceName, false, $"sent to {runner.DeviceName}: " + Why(route, here: false)));
        }
        Last = last;
        return remote;
    }
}
