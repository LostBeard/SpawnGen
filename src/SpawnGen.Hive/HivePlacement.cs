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
    public SpawnGenSkillHost(SlicePeer peer, long budgetBytes, Func<Task<IReadOnlyList<string>>> cached)
    {
        _peer = peer;
        BudgetBytes = budgetBytes;
        _cached = cached;
        peer.QueueChanged += () => Changed?.Invoke();
    }

    public long BudgetBytes { get; }

    public event Action? Changed;

    public async Task<HiveHostState> GetStateAsync() =>
        new(_peer.Backend, BudgetBytes, [.. _resident.Values], await _cached().ConfigureAwait(false), _peer.InFlight,
            _peer.MeasuredSeconds, 1.0, true, []);

    public Task<HiveHostResult> LoadAsync(HiveSkill skill, IReadOnlyList<string> models, IReadOnlyList<string>? mayEvict, IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        if (skill.RequiredBackend is { } wanted && wanted != _peer.Backend)
            return Task.FromResult(new HiveHostResult(HiveAckStatus.Refused, $"This peer runs on {_peer.Backend}; the skill needs {wanted}."));
        foreach (var m in skill.Models.Where(m => m.Bytes > BudgetBytes))
            return Task.FromResult(new HiveHostResult(HiveAckStatus.Refused, $"Model {m.Key} ({m.Bytes} bytes) does not fit this peer's budget ({BudgetBytes})."));
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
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

    public async Task<IReadOnlyDictionary<string, NodeOutputs>> RunAsync(PromptGraph slice, IReadOnlyList<string> outputNodeIds,
        IReadOnlyDictionary<string, NodeOutputs>? provided, CancellationToken cancellationToken)
    {
        var requestId = Guid.NewGuid();
        var exclude = new List<string>();
        Exception? last = null;
        for (int attempt = 0; attempt < attempts; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var route = await node.PickAsync(skill, expectedSeconds, requestId, exclude, cancellationToken).ConfigureAwait(false);
            if (route.Session is null)
            {
                var r = await local.ExecuteAsync(slice, new ExecutionOptions { OutputNodeIds = outputNodeIds, ProvidedOutputs = provided },
                    cancellationToken: cancellationToken).ConfigureAwait(false);
                Served.Enqueue("local");
                return r.Outputs;
            }
            if (clientFor(route.Session) is not { } client) { exclude.Add(route.PeerId); continue; }
            try
            {
                var outputs = await client.RunAsync(slice, skill.RequiredBackend ?? "", outputNodeIds, provided, skill.Key, cancellationToken).ConfigureAwait(false);
                Served.Enqueue(route.PeerId);
                return outputs;
            }
            catch (RemoteSliceException e) when (e.Code == "closed") { last = e; exclude.Add(route.PeerId); }
            catch (RemoteSliceException e) when (e.Code is SliceWire.Codes.Backend or SliceWire.Codes.Unsupported) { last = e; node.ReportStale(route.PeerId, skill.Key); }
        }
        throw new RemoteSliceException(SliceWire.Codes.Failed, $"No peer ran the slice after {attempts} attempts" + (last is null ? "." : $": {last.Message}"));
    }
}
