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
        return new(_peer.Backend, BudgetBytes, resident, cached, _peer.InFlight, _peer.MeasuredSeconds, 1.0, true, []);
    }

    /// <summary>
    /// Whether this device can run the skill's slices itself whatever the planner placed (Hive 0.2.3): the backend matches and every model is
    /// on this device's disk and fits its budget alone (models load in turns). The router then counts this device as a candidate with no
    /// transfer, so a requester keeps its own work when moving it costs more than it saves.
    /// </summary>
    public bool CanServeLocally(HiveSkill skill)
    {
        if (skill.RequiredBackend is { } wanted && wanted != _peer.Backend) return false;
        var cached = _lastCached;
        return skill.Models.All(m => m.Bytes <= BudgetBytes && cached.Contains(m.Key));
    }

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
    public static HiveSkill Of(IEnumerable<(string ContentId, long Bytes)> models, string backend)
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
public sealed class HiveSliceRunner(HiveNode node, HiveSkill skill, double expectedSeconds, Func<SwarmSession, SliceClient?> clientFor, PromptExecutor local,
    int attempts = 6) : IRemoteSliceRunner
{
    /// <summary>Where each request ended up (a peer id, or "local"), for tests and logs.</summary>
    public ConcurrentQueue<string> Served { get; } = new();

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
        var requestId = Guid.NewGuid();
        var exclude = new List<string>();
        Exception? last = null;
        for (int attempt = 0; attempt < attempts; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var route = await node.PickAsync(skill, expectedSeconds, requestId, TransferBytes(slice, provided), exclude, cancellationToken).ConfigureAwait(false);
            if (route.Session is null)
            {
                var r = await local.ExecuteAsync(slice, new ExecutionOptions { OutputNodeIds = outputNodeIds, ProvidedOutputs = provided },
                    observer, cancellationToken).ConfigureAwait(false);
                Served.Enqueue("local");
                return r.Outputs;
            }
            if (clientFor(route.Session) is not { } client) { exclude.Add(route.PeerId); continue; }
            try
            {
                var outputs = await client.RunAsync(slice, skill.RequiredBackend ?? "", outputNodeIds, provided, skill.Key, cancellationToken, observer).ConfigureAwait(false);
                // the measured link goes to the router, which scores the next pick with it
                node.ReportTransfer(route.PeerId, client.LastRequestBytes + client.LastResultBytes, client.LastWireTime);
                Interlocked.Exchange(ref _lastResultBytes, client.LastResultBytes);
                Served.Enqueue(route.PeerId);
                return outputs;
            }
            catch (RemoteSliceException e) when (e.Code == "closed") { last = e; exclude.Add(route.PeerId); }
            catch (RemoteSliceException e) when (e.Code is SliceWire.Codes.Backend or SliceWire.Codes.Unsupported) { last = e; node.ReportStale(route.PeerId, skill.Key); }
        }
        throw new RemoteSliceException(SliceWire.Codes.Failed, $"No peer ran the slice after {attempts} attempts" + (last is null ? "." : $": {last.Message}"));
    }
}
