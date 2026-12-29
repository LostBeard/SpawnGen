using SpawnDev.Hive;
using SpawnDev.Hive.Planning;
using SpawnDev.Hive.Wire;
using SpawnDev.Swarm.Transport;
using SpawnGen.Hive;

namespace SpawnGen.Hive.Tests;

/// <summary>What a browser's page does for the engine in its worker, here within one process: every message and every question crosses as it would there.</summary>
static class Relays
{
    /// <summary>Every slice message handed on, one at a time, and the end of the connection.</summary>
    public static ISliceSession Session(SwarmSession session)
    {
        var held = new SwarmSliceSession(session);
        var relay = new RelayedSliceSession(held.PeerId, async (type, payload, channel, cancel) => { var copy = payload.ToArray(); await Task.Yield(); await held.SendAsync(type, copy, channel, cancel); });
        foreach (var type in SliceWire.MessageTypes) held.Register(type, async payload => { await Task.Yield(); await relay.DeliverAsync(type, payload); });
        _ = held.Closed.ContinueWith(t => relay.End(t.Result), TaskScheduler.Default);
        return relay;
    }

    public static HiveAsk Ask(Func<string, CancellationToken, Task<string>> answer) => async (message, cancel) => { await Task.Yield(); return await answer(message, cancel); };

    public static IHiveSkillHost Host(IHiveSkillHost real)
    {
        var relay = new RelayedSkillHost(Ask(new SkillHostRelay(real).AnswerAsync));
        real.Changed += relay.Notify;
        return relay;
    }
}

/// <summary>The router and the skill host over messages, where the timing matters (their everyday work: <see cref="HivePlacementTests"/>, run through them too).</summary>
public class HiveRelayTests
{
    static readonly HiveSkill Skill = new("spawngen:x", [new HiveModel("sha256:aa", 3L << 30), new HiveModel("sha256:bb", 5)], HiveFitMode.Turns, "cpu");

    sealed class Router : ISliceRouter
    {
        public TaskCompletionSource<bool>? Wait;
        public readonly List<string> Said = [];
        public HiveSkill? Asked; public IReadOnlyCollection<string>? Excluded; public int Given;
        public async Task<ISliceRoute> PickAsync(HiveSkill skill, double seconds, Guid requestId, long transferBytes, IReadOnlyCollection<string> exclude, CancellationToken cancellationToken)
        {
            (Asked, Excluded) = (skill, exclude);
            if (Wait is { } wait) await wait.Task.WaitAsync(cancellationToken);
            return new Route(this);
        }
        public void ReportTransfer(string peerId, long bytes, TimeSpan time) { lock (Said) Said.Add($"transfer {peerId} {bytes} {time.TotalSeconds}"); }
        public void ReportStale(string peerId, string skillKey) { lock (Said) Said.Add($"stale {peerId} {skillKey}"); }
        sealed class Route(Router router) : ISliceRoute
        {
            public string PeerId => "p1"; public bool Here => false; public SliceClient? Client => null;
            public IReadOnlyList<HiveRouteEstimate> Candidates => [new("p1", false, 1.5, 2, 0.25, 0.5, 5.25), new("me", true, double.PositiveInfinity, 0, 0, 0, double.PositiveInfinity)];
            public void Dispose() => Interlocked.Increment(ref router.Given);
        }
    }

    static async Task Until(Func<bool> done, string what) { for (int i = 0; i < 500 && !done(); i++) await Task.Delay(10); Assert.That(done(), what); }

    [Test, CancelAfter(30_000)]
    public async Task A_pick_crosses_whole_and_is_given_back_once()
    {
        var real = new Router();
        var host = new SliceRouterHost(real, id => id == "p1" ? "Living room" : null);
        var router = new RelayedSliceRouter(Relays.Ask(host.AnswerAsync), _ => null);
        var route = await router.PickAsync(Skill, 2.5, Guid.NewGuid(), 77, ["dead"], CancellationToken.None);
        Assert.That(real.Asked!.Models, Is.EqualTo(Skill.Models));
        Assert.That((real.Asked.Key, real.Asked.FitMode, real.Asked.RequiredBackend), Is.EqualTo((Skill.Key, Skill.FitMode, Skill.RequiredBackend)));
        Assert.That(real.Excluded, Is.EqualTo(new[] { "dead" }));
        Assert.That((route.PeerId, route.Here), Is.EqualTo(("p1", false)));
        using (var direct = await real.PickAsync(Skill, 1, Guid.NewGuid(), 0, [], CancellationToken.None)) Assert.That(route.Candidates, Is.EqualTo(direct.Candidates), "the estimates, one of them infinite");
        Assert.That((router.LabelOf("p1"), router.LabelOf("me")), Is.EqualTo(("Living room", (string?)null)));
        real.Given = 0;
        route.Dispose(); route.Dispose();
        await Until(() => host.Held == 0, "given back");
        await Task.Delay(50);
        Assert.That(real.Given, Is.EqualTo(1));
        router.ReportTransfer("p1", 1L << 40, TimeSpan.FromSeconds(0.125)); router.ReportStale("p1", "k");
        await Until(() => { lock (real.Said) return real.Said.Count == 2; }, "both reports");
        Assert.That(real.Said, Is.EquivalentTo(new[] { $"transfer p1 {1L << 40} 0.125", "stale p1 k" }));
    }

    [Test, CancelAfter(30_000)]
    public async Task A_cancelled_pick_stops_in_the_page_and_nothing_stays_held()
    {
        var real = new Router { Wait = new() };
        var host = new SliceRouterHost(real);
        var router = new RelayedSliceRouter(Relays.Ask(host.AnswerAsync), _ => null);
        using var cancel = new CancellationTokenSource();
        var pick = router.PickAsync(Skill, 1, Guid.NewGuid(), 0, [], cancel.Token);
        await Until(() => host.Held == 1, "the page is picking");
        cancel.Cancel();
        Assert.That(async () => await pick, Throws.InstanceOf<OperationCanceledException>());
        await Until(() => host.Held == 0, "nothing held");

        // the "drop" overtakes the pick: the page has made it when the worker no longer wants it
        real.Wait = null;
        using var early = new CancellationTokenSource();
        var late = new RelayedSliceRouter(async (message, c) => { if (message.Contains("\"pick\",")) { early.Cancel(); await Task.Delay(30); } return await host.AnswerAsync(message, c); }, _ => null);
        Assert.That(async () => await late.PickAsync(Skill, 1, Guid.NewGuid(), 0, [], early.Token), Throws.InstanceOf<OperationCanceledException>());
        await Until(() => host.Held == 0 && real.Given == 1, "the late pick is given back");
    }

    [Test, CancelAfter(30_000)]
    public async Task When_the_worker_is_gone_every_pick_is_given_back()
    {
        var real = new Router();
        var host = new SliceRouterHost(real);
        var router = new RelayedSliceRouter(Relays.Ask(host.AnswerAsync), _ => null);
        for (int i = 0; i < 3; i++) await router.PickAsync(Skill, 1, Guid.NewGuid(), 0, [], CancellationToken.None);
        host.Dispose();
        Assert.That((host.Held, real.Given), Is.EqualTo((0, 3)));
    }

    sealed class Host : IHiveSkillHost
    {
        public TaskCompletionSource? Busy; public int Queue = 1; public int Asked;
        public event Action? Changed;
        public void Change() => Changed?.Invoke();
        public async Task<HiveHostState> GetStateAsync()
        {
            Asked++;
            if (Busy is { } busy) await busy.Task;
            return new("cpu", 8L << 30, [new HiveResidentModel("sha256:aa", 3L << 30, HiveModelState.Loading, true, 2, 99)], ["sha256:aa", "sha256:bb"], Queue,
                new Dictionary<string, double> { ["spawngen:x"] = 1.25 }, 0.75, true, ["bad"], "gpu-1", 12L << 30, 7, false);
        }
        public bool CanServeLocally(HiveSkill skill) => throw new NotSupportedException("the page answers this from the last state");
        public Task<HiveHostResult> LoadAsync(HiveSkill skill, IReadOnlyList<string> models, IReadOnlyList<string>? mayEvict, IProgress<double>? progress, CancellationToken cancellationToken) =>
            Task.FromResult(new HiveHostResult(HiveAckStatus.Refused, $"{skill.Key} {string.Join(",", models)} {(mayEvict is null ? "-" : string.Join(",", mayEvict))}", ["sha256:cc"]));
        public Task<HiveHostResult> UnloadAsync(string skillKey, IReadOnlyList<string> models) => Task.FromResult(new HiveHostResult(HiveAckStatus.Ready));
    }

    [Test, CancelAfter(30_000)]
    public async Task A_busy_engine_still_answers_with_its_last_state()
    {
        var real = new Host();
        var host = new RelayedSkillHost(Relays.Ask(new SkillHostRelay(real).AnswerAsync), TimeSpan.FromMilliseconds(100));
        int changes = 0; host.Changed += () => changes++; real.Changed += host.Notify;
        Assert.That(host.CanServeLocally(Skill), Is.False, "nothing known yet");
        var (sent, got) = (await real.GetStateAsync(), await host.GetStateAsync());
        Assert.That(got.Resident, Is.EqualTo(sent.Resident)); Assert.That(got.Cached, Is.EqualTo(sent.Cached)); Assert.That(got.FailedSkills, Is.EqualTo(sent.FailedSkills));
        Assert.That(got.MeasuredSecondsPerRequest, Is.EqualTo(sent.MeasuredSecondsPerRequest));
        Assert.That(got with { Resident = sent.Resident, Cached = sent.Cached, FailedSkills = sent.FailedSkills, MeasuredSecondsPerRequest = sent.MeasuredSecondsPerRequest }, Is.EqualTo(sent), "every other field");
        Assert.That(host.CanServeLocally(Skill), Is.True);
        Assert.That(host.CanServeLocally(Skill with { RequiredBackend = "WebGPU/x" }), Is.False);

        real.Busy = new(); real.Queue = 5; int asked = real.Asked;
        for (int i = 0; i < 3; i++) Assert.That((await host.GetStateAsync()).QueueDepth, Is.EqualTo(1), "the last state while it is busy");
        Assert.That(real.Asked, Is.EqualTo(asked + 1), "a busy engine is asked once, not once an advert");
        real.Busy.SetResult(); real.Busy = null;
        await Task.Delay(50);
        Assert.That((await host.GetStateAsync()).QueueDepth, Is.EqualTo(5));
        real.Change(); Assert.That(changes, Is.EqualTo(1));

        var refused = await host.LoadAsync(Skill, ["sha256:aa"], null, null, CancellationToken.None);
        Assert.That((refused.Status, refused.Reason), Is.EqualTo((HiveAckStatus.Refused, "spawngen:x sha256:aa -"))); Assert.That(refused.Needs, Is.EqualTo(new[] { "sha256:cc" }));
        Assert.That((await host.LoadAsync(Skill, [], ["e"], null, CancellationToken.None)).Reason, Is.EqualTo("spawngen:x  e"));
        Assert.That((await host.UnloadAsync("k", [])).Status, Is.EqualTo(HiveAckStatus.Ready));
    }
}
