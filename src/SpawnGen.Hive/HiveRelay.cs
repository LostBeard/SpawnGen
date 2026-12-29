using System.Collections.Concurrent;
using System.Text.Json.Nodes;
using SpawnDev.Hive;
using SpawnDev.Hive.Planning;
using SpawnDev.Hive.Wire;

namespace SpawnGen.Hive;

/// <summary>Asks the other thread something and returns its answer, both as JSON. A browser's page holds the hive's node, its worker the engine; each asks the other.</summary>
public delegate Task<string> HiveAsk(string message, CancellationToken cancellationToken = default);

/// <summary>
/// The hive's router for an engine in a worker: every pick is made in the page (<see cref="SliceRouterHost"/>), where the hive's node lives. The way to the
/// picked device is this side's own <see cref="SliceClient"/>, over a <see cref="RelayedSliceSession"/>.
/// </summary>
/// <param name="clientFor">The client of a device's session on this side, or null when the session is gone.</param>
public sealed class RelayedSliceRouter(HiveAsk page, Func<string, SliceClient?> clientFor) : ISliceRouter
{
    readonly ConcurrentDictionary<string, string> _labels = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>A device's label in the hive's registry, as far as the page has told it (with a session, or with a pick), or null.</summary>
    public string? LabelOf(string deviceId) => _labels.GetValueOrDefault(deviceId);
    public void Learn(string deviceId, string? label) { if (label is not null) _labels[deviceId] = label; }

    public async Task<ISliceRoute> PickAsync(HiveSkill skill, double seconds, Guid requestId, long transferBytes, IReadOnlyCollection<string> exclude, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var pick = Guid.NewGuid().ToString("N");
        // the page stops looking, and gives a pick back that it had already made
        using var stop = cancellationToken.Register(() => Tell(new JsonObject { ["op"] = "drop", ["pick"] = pick }));
        JsonObject answer;
        try
        {
            answer = JsonNode.Parse(await page(new JsonObject
            {
                ["op"] = "pick", ["pick"] = pick, ["skill"] = HiveJson.Write(skill), ["seconds"] = seconds, ["request"] = requestId.ToString(), ["bytes"] = transferBytes,
                ["exclude"] = HiveJson.Names(exclude),
            }.ToJsonString(), CancellationToken.None).ConfigureAwait(false))!.AsObject();
        }
        catch (Exception e) when (e is not OperationCanceledException && cancellationToken.IsCancellationRequested) { throw new OperationCanceledException(cancellationToken); }
        if (cancellationToken.IsCancellationRequested)
        {
            // the first "drop" may have been there before the pick was made
            Tell(new JsonObject { ["op"] = "drop", ["pick"] = pick });
            throw new OperationCanceledException(cancellationToken);
        }
        if (answer["labels"] is JsonObject labels) foreach (var (id, label) in labels) Learn(id, (string?)label);
        return new Route(this, pick, (string)answer["peer"]!, (bool)answer["here"]!, [.. answer["candidates"]!.AsArray().Select(c => HiveJson.ReadEstimate(c!))]);
    }

    public void ReportTransfer(string peerId, long bytes, TimeSpan time) => Tell(new JsonObject { ["op"] = "transfer", ["peer"] = peerId, ["bytes"] = bytes, ["seconds"] = time.TotalSeconds });
    public void ReportStale(string peerId, string skillKey) => Tell(new JsonObject { ["op"] = "stale", ["peer"] = peerId, ["skill"] = skillKey });

    void Tell(JsonObject message) => _ = TellAsync(message.ToJsonString());
    async Task TellAsync(string message)
    {
        try { await page(message, CancellationToken.None).ConfigureAwait(false); }
        catch (Exception e) { Console.WriteLine($"[hive] telling the page: {e.Message}"); }
    }

    sealed class Route(RelayedSliceRouter router, string pick, string peerId, bool here, IReadOnlyList<HiveRouteEstimate> candidates) : ISliceRoute
    {
        int _given;
        public string PeerId => peerId;
        public bool Here => here;
        public SliceClient? Client => here ? null : router.ClientOf(peerId);
        public IReadOnlyList<HiveRouteEstimate> Candidates => candidates;
        public void Dispose() { if (Interlocked.Exchange(ref _given, 1) == 0) router.Tell(new JsonObject { ["op"] = "drop", ["pick"] = pick }); }
    }

    SliceClient? ClientOf(string peerId) => clientFor(peerId);
}

/// <summary>The page's side of <see cref="RelayedSliceRouter"/>. Disposing it (the engine's worker is gone) gives every pick back.</summary>
public sealed class SliceRouterHost(ISliceRouter router, Func<string, string?>? labelOf = null) : IDisposable
{
    readonly ConcurrentDictionary<string, Pick> _picks = new();

    sealed class Pick
    {
        readonly object _gate = new();
        readonly CancellationTokenSource _stop = new();
        ISliceRoute? _route;
        bool _dropped;
        public CancellationToken Stopped => _stop.Token;
        public void Hold(ISliceRoute route) { lock (_gate) { if (!_dropped) { _route = route; return; } } route.Dispose(); }
        public void Drop() { ISliceRoute? r; lock (_gate) { if (_dropped) return; _dropped = true; r = _route; _route = null; } _stop.Cancel(); r?.Dispose(); }
    }

    /// <summary>The picks not given back yet (tests).</summary>
    public int Held => _picks.Count;

    public async Task<string> AnswerAsync(string message, CancellationToken cancellationToken = default)
    {
        var o = JsonNode.Parse(message)!.AsObject();
        switch ((string)o["op"]!)
        {
            case "pick":
                var id = (string)o["pick"]!;
                var pick = _picks.GetOrAdd(id, _ => new Pick());
                try
                {
                    var route = await router.PickAsync(HiveJson.ReadSkill(o["skill"]!), (double)o["seconds"]!, Guid.Parse((string)o["request"]!), (long)o["bytes"]!,
                        HiveJson.Names(o["exclude"]!), pick.Stopped).ConfigureAwait(false);
                    pick.Hold(route);
                    var labels = new JsonObject();
                    foreach (var device in route.Candidates.Select(c => c.PeerId).Append(route.PeerId).Distinct()) if (labelOf?.Invoke(device) is { } label) labels[device] = label;
                    return new JsonObject
                    {
                        ["peer"] = route.PeerId, ["here"] = route.Here, ["candidates"] = new JsonArray([.. route.Candidates.Select(HiveJson.Write)]), ["labels"] = labels,
                    }.ToJsonString();
                }
                catch { _picks.TryRemove(id, out _); pick.Drop(); throw; }
            case "drop": if (_picks.TryRemove((string)o["pick"]!, out var held)) held.Drop(); break;
            case "transfer": router.ReportTransfer((string)o["peer"]!, (long)o["bytes"]!, TimeSpan.FromSeconds((double)o["seconds"]!)); break;
            case "stale": router.ReportStale((string)o["peer"]!, (string)o["skill"]!); break;
            case var other: throw new ArgumentException($"The hive's router does not know \"{other}\".");
        }
        return "{}";
    }

    public void Dispose() { foreach (var id in _picks.Keys) if (_picks.TryRemove(id, out var pick)) pick.Drop(); }
}

/// <summary>
/// This device's skill host for the hive's node in the page, while the engine works in a worker (<see cref="SkillHostRelay"/>). A busy engine answers late: the
/// node then gets the last state, so the device never looks gone to the others.
/// </summary>
public sealed class RelayedSkillHost(HiveAsk engine, TimeSpan? patience = null) : IHiveSkillHost
{
    readonly TimeSpan _patience = patience ?? TimeSpan.FromSeconds(2);
    readonly object _gate = new();
    volatile HiveHostState? _last;
    Task<HiveHostState>? _asking;

    public event Action? Changed;
    /// <summary>The engine says that something changed (its queue, its models).</summary>
    public void Notify() => Changed?.Invoke();

    public async Task<HiveHostState> GetStateAsync()
    {
        Task<HiveHostState> asking;
        lock (_gate) asking = _asking is { IsCompleted: false } running ? running : _asking = AskAsync();
        if (_last is not { } last) return await asking.ConfigureAwait(false);
        return await Task.WhenAny(asking, Task.Delay(_patience)).ConfigureAwait(false) == asking ? await asking.ConfigureAwait(false) : last;
    }

    async Task<HiveHostState> AskAsync() => _last = HiveJson.ReadState(JsonNode.Parse(await engine("""{"op":"state"}""").ConfigureAwait(false))!);

    public bool CanServeLocally(HiveSkill skill) => _last is { } s && SpawnGenSkillHost.CanServe(skill, s.Backend, s.BudgetBytes, s.Cached);

    public async Task<HiveHostResult> LoadAsync(HiveSkill skill, IReadOnlyList<string> models, IReadOnlyList<string>? mayEvict, IProgress<double>? progress, CancellationToken cancellationToken)
    {
        var result = HiveJson.ReadResult(JsonNode.Parse(await engine(new JsonObject
        {
            ["op"] = "load", ["skill"] = HiveJson.Write(skill), ["models"] = HiveJson.Names(models), ["evict"] = mayEvict is null ? null : HiveJson.Names(mayEvict),
        }.ToJsonString(), cancellationToken).ConfigureAwait(false))!);
        if (result.Status == HiveAckStatus.Ready) progress?.Report(1);
        return result;
    }

    public async Task<HiveHostResult> UnloadAsync(string skillKey, IReadOnlyList<string> models) =>
        HiveJson.ReadResult(JsonNode.Parse(await engine(new JsonObject { ["op"] = "unload", ["skill"] = skillKey, ["models"] = HiveJson.Names(models) }.ToJsonString()).ConfigureAwait(false))!);
}

/// <summary>The engine's side of <see cref="RelayedSkillHost"/>: the real host, asked by the page.</summary>
public sealed class SkillHostRelay(IHiveSkillHost host)
{
    public async Task<string> AnswerAsync(string message, CancellationToken cancellationToken = default)
    {
        var o = JsonNode.Parse(message)!.AsObject();
        return ((string)o["op"]! switch
        {
            "state" => HiveJson.Write(await host.GetStateAsync().ConfigureAwait(false)),
            "load" => HiveJson.Write(await host.LoadAsync(HiveJson.ReadSkill(o["skill"]!), HiveJson.Names(o["models"]!), o["evict"] is { } evict ? HiveJson.Names(evict) : null, null, cancellationToken).ConfigureAwait(false)),
            "unload" => HiveJson.Write(await host.UnloadAsync((string)o["skill"]!, HiveJson.Names(o["models"]!)).ConfigureAwait(false)),
            var other => throw new ArgumentException($"The skill host does not know \"{other}\"."),
        }).ToJsonString();
    }
}

/// <summary>The hive's records as JSON between the page and its worker (by hand: nothing here depends on reflection, which AOT trims).</summary>
static class HiveJson
{
    public static JsonArray Names(IEnumerable<string> names) => new([.. names.Select(n => (JsonNode?)JsonValue.Create(n))]);
    public static IReadOnlyList<string> Names(JsonNode a) => [.. a.AsArray().Select(n => (string)n!)];

    /// <summary>JSON has no infinity ("never"): it crosses as null.</summary>
    static JsonNode? Number(double d) => double.IsFinite(d) ? JsonValue.Create(d) : null;
    static double Number(JsonNode? n) => n is null ? double.PositiveInfinity : (double)n;

    public static JsonNode Write(HiveSkill s) => new JsonObject
    {
        ["key"] = s.Key, ["fit"] = (int)s.FitMode, ["backend"] = s.RequiredBackend,
        ["models"] = new JsonArray([.. s.Models.Select(m => (JsonNode)new JsonObject { ["key"] = m.Key, ["bytes"] = m.Bytes })]),
    };
    public static HiveSkill ReadSkill(JsonNode o) =>
        new((string)o["key"]!, [.. o["models"]!.AsArray().Select(m => new HiveModel((string)m!["key"]!, (long)m["bytes"]!))], (HiveFitMode)(int)o["fit"]!, (string?)o["backend"]);

    public static JsonNode Write(HiveRouteEstimate e) => new JsonObject
    {
        ["peer"] = e.PeerId, ["self"] = e.IsSelf, ["each"] = Number(e.SecondsPerRequest), ["ahead"] = e.Outstanding, ["ready"] = Number(e.ReadySeconds), ["transfer"] = Number(e.TransferSeconds), ["all"] = Number(e.EstimatedSeconds),
    };
    public static HiveRouteEstimate ReadEstimate(JsonNode o) => new(PeerId: (string)o["peer"]!, IsSelf: (bool)o["self"]!, SecondsPerRequest: Number(o["each"]), Outstanding: (int)o["ahead"]!,
        ReadySeconds: Number(o["ready"]), TransferSeconds: Number(o["transfer"]), EstimatedSeconds: Number(o["all"]));

    public static JsonNode Write(HiveHostResult r) => new JsonObject { ["status"] = (int)r.Status, ["reason"] = r.Reason, ["needs"] = r.Needs is null ? null : Names(r.Needs) };
    public static HiveHostResult ReadResult(JsonNode o) => new((HiveAckStatus)(int)o["status"]!, (string?)o["reason"], o["needs"] is { } n ? Names(n) : null);

    public static JsonNode Write(HiveHostState s) => new JsonObject
    {
        ["backend"] = s.Backend, ["budget"] = s.BudgetBytes, ["cached"] = Names(s.Cached), ["queue"] = s.QueueDepth, ["speed"] = s.SpeedFactor, ["plugged"] = s.PluggedIn, ["failed"] = Names(s.FailedSkills),
        ["seconds"] = new JsonObject(s.MeasuredSecondsPerRequest.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)JsonValue.Create(kv.Value)))),
        ["resident"] = new JsonArray([.. s.Resident.Select(m => (JsonNode)new JsonObject
            { ["key"] = m.Key, ["bytes"] = m.Bytes, ["state"] = (int)m.State, ["pinned"] = m.Pinned, ["leases"] = m.Leases, ["used"] = m.LastUsedMs })]),
        ["device"] = s.DeviceId, ["total"] = s.DeviceTotalBytes, ["free"] = s.DeviceFreeBytes, ["sets"] = s.SupportsSetBudget,
    };
    public static HiveHostState ReadState(JsonNode o) => new((string)o["backend"]!, (long)o["budget"]!,
        [.. o["resident"]!.AsArray().Select(m => new HiveResidentModel((string)m!["key"]!, (long)m["bytes"]!, (HiveModelState)(int)m["state"]!, (bool)m["pinned"]!, (int)m["leases"]!, (long)m["used"]!))],
        Names(o["cached"]!), (int)o["queue"]!, o["seconds"]!.AsObject().ToDictionary(kv => kv.Key, kv => (double)kv.Value!), (double)o["speed"]!, (bool)o["plugged"]!, Names(o["failed"]!),
        (string?)o["device"], (long)o["total"]!, (long)o["free"]!, (bool)o["sets"]!);
}
