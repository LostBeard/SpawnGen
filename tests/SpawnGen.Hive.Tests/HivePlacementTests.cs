using SpawnDev.Hive;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Coordination;
using SpawnDev.Swarm.Identity;
using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Hive;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Hive.Tests;

/// <summary>
/// Automatic placement (Hive M2 + M4): three devices in one process, every pair linked over REAL Swarm sessions, each with a
/// SwarmCoordinator, a HiveNode with SpawnGen's skill host, a SlicePeer and a SliceClient. The requester marks a node remote with a
/// HiveSliceRunner; the hive's planner picks the peer.
/// </summary>
public class HivePlacementTests
{
    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(HiveTestWait).Assembly);

    sealed class Member : IDisposable
    {
        public required string Name { get; init; }
        public required SwarmKey Key { get; init; }
        public required RegistryVerifier Verifier { get; init; }
        public required SwarmCoordinator Coordinator { get; init; }
        public required HiveNode Node { get; init; }
        public required SlicePeer? Peer { get; init; }
        public Dictionary<SwarmSession, SliceClient> Clients { get; } = [];
        public List<SwarmLink> Links { get; } = [];
        public string PeerId => Convert.ToHexString(Key.PublicKey).ToLowerInvariant();
        public void Dispose() { Node.Dispose(); Coordinator.Dispose(); foreach (var l in Links) l.Dispose(); }
    }

    /// <summary>A member with Cached null only requests: no host (Hive 0.1.1), so the planner never places on it.</summary>
    static async Task<List<Member>> HiveAsync(params (string Name, string[]? Cached)[] members)
    {
        var crypto = new DotNetCrypto();
        var root = await SwarmKey.GenerateAsync(crypto);
        var hive = await SwarmKey.HiveIdAsync(crypto, root.PublicKey);
        var keys = new List<SwarmKey>();
        foreach (var _ in members) keys.Add(await SwarmKey.GenerateAsync(crypto));
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var registry = await SwarmRegistry.CreateSignedAsync(root, hive, 1,
            [.. keys.Select((k, i) => new SwarmMember(k.PublicKey, SwarmRole.Coordinator, 10, members[i].Name, now))], [new SwarmOwner(root.PublicKey, "root", now)], []);
        var list = new List<Member>();
        for (int i = 0; i < members.Length; i++)
        {
            var verifier = new RegistryVerifier(crypto, hive, root.PublicKey);
            Assert.That(await verifier.AcceptAsync(registry.ToWire()), Is.EqualTo(RegistryDecision.Accepted));
            SlicePeer? peer = null;
            SpawnGenSkillHost? host = null;
            if (members[i].Cached is { } cached)
            {
                peer = new SlicePeer(new PromptExecutor(Registry()), "cpu");
                host = new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>(cached));
            }
            var coordinator = new SwarmCoordinator(crypto, keys[i], verifier, TimeSpan.FromSeconds(2));
            var node = new HiveNode(coordinator, keys[i].PublicKey, host, new HiveNodeOptions
            {
                AdvertInterval = TimeSpan.FromSeconds(1), DemandInterval = TimeSpan.FromSeconds(1), PlanInterval = TimeSpan.FromSeconds(1),
                AdvertWait = TimeSpan.FromSeconds(1), RetryAfter = TimeSpan.FromSeconds(5), DirectiveResendAfter = TimeSpan.FromSeconds(3),
                PickTimeout = TimeSpan.FromSeconds(25), DemandWindow = TimeSpan.FromSeconds(30),
            });
            list.Add(new Member { Name = members[i].Name, Key = keys[i], Verifier = verifier, Coordinator = coordinator, Node = node, Peer = peer });
        }
        void Wire(Member m, SwarmSession s)
        {
            m.Coordinator.Attach(s);
            m.Node.Attach(s);
            m.Peer?.Attach(s);
            m.Clients[s] = new SliceClient(s);
        }
        for (int i = 0; i < list.Count; i++)
            for (int j = i + 1; j < list.Count; j++)
            {
                var link = await SwarmLink.ConnectAsync(crypto, list[i].Key, list[i].Verifier, list[j].Key, list[j].Verifier, rtcConfig: RemoteSliceTests.LanRtc);
                list[i].Links.Add(link); list[j].Links.Add(link);
                Wire(list[i], link.A); Wire(list[j], link.B);
                link.A.Start(); link.B.Start();
            }
        foreach (var m in list) { m.Coordinator.Start(); m.Node.Start(); }
        return list;
    }

    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 64L), ("height", 48L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("a", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 4L), ("sigma", 1.9));
        g.Add("b", "ImageInvert", ("image", PromptInput.Link("a")));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("b")));
        return g;
    }

    static int Differ(float[] a, float[] b) => Enumerable.Range(0, a.Length).Count(i => BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]));

    [Test, CancelAfter(240_000)]
    public async Task The_hive_sends_the_slice_to_the_peer_that_holds_its_models_and_fails_over_when_it_drops()
    {
        var registry = Registry();
        var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "b"] })).Outputs["b"].Values[0]!;
        // the slice's "models": a 3 GB DiT and a 1 GB encoder, both on P1's disk, only the encoder on P2's, none on the requester's
        const string dit = "sha256:aa", encoder = "sha256:bb";
        var skill = SliceSkills.Of([(dit, 3L << 30), (encoder, 1L << 30)], "cpu");
        var members = await HiveAsync(("requester", null), ("p1", [dit, encoder]), ("p2", [encoder]));
        try
        {
            var (r, p1, p2) = (members[0], members[1], members[2]);
            var runner = new HiveSliceRunner(r.Node, skill, 1.0, s => r.Clients.GetValueOrDefault(s), new PromptExecutor(registry));
            var run = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            Assert.That(Differ(plain.Data, ((ImageBatch)run.Outputs["b"].Values[0]!).Data), Is.EqualTo(0), "the plain run's bytes");
            Assert.That(runner.Served.ToArray(), Is.EqualTo(new[] { p1.PeerId }), "the planner sent it to the peer holding both models");
            Assert.That(p1.Peer!.Completed, Is.EqualTo(1));

            // P1 drops while the next request is held: the runner excludes it and the hive serves it elsewhere, same bytes
            int before = HiveTestWait.Started;
            p1.Dispose();
            var again = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            Assert.That(Differ(plain.Data, ((ImageBatch)again.Outputs["b"].Values[0]!).Data), Is.EqualTo(0));
            var second = runner.Served.ToArray()[1];
            TestContext.Out.WriteLine($"first served by p1, after p1 dropped served by {(second == p2.PeerId ? "p2" : second == "local" ? "the requester itself" : second)}");
            Assert.That(second, Is.EqualTo(p2.PeerId), "the requester has no host, so the other peer serves it");
        }
        finally { foreach (var m in members) m.Dispose(); }
    }

    [Test, CancelAfter(240_000)]
    public async Task A_slice_whose_tensors_cost_more_to_move_than_to_run_stays_on_the_requester()
    {
        // The requester can run the slice itself (it hosts the skill, models on its disk) and so can p1. A slice with a large tensor going in
        // (32 MB: about 3 s at the router's default 10 MB/s link) against 0.1 s of work stays here: moving it costs more than it saves.
        var registry = Registry();
        const string dit = "sha256:aa", encoder = "sha256:bb";
        var skill = SliceSkills.Of([(dit, 3L << 30), (encoder, 1L << 30)], "cpu");
        var members = await HiveAsync(("requester", [dit, encoder]), ("p1", [dit, encoder]));
        try
        {
            var (r, p1) = (members[0], members[1]);
            var runner = new HiveSliceRunner(r.Node, skill, 0.1, s => r.Clients.GetValueOrDefault(s), new PromptExecutor(registry));
            var big = new ImageBatch(1, 1024, 2048, 4);   // 32 MB of floats provided into the slice
            var g = new PromptGraph();
            g.Add("pic", "EmptyImage", ("width", 2048L), ("height", 1024L), ("batch_size", 1L), ("color", 0L));
            g.Add("inv", "ImageInvert", ("image", PromptInput.Link("pic")));
            var provided = new Dictionary<string, NodeOutputs> { ["pic"] = new NodeOutputs([big], null) };
            Assert.That(runner.TransferBytes(PromptSlicer.Upstream(g, "inv"), provided), Is.GreaterThan(32L << 20));
            var outputs = await runner.RunAsync(PromptSlicer.Upstream(g, "inv"), ["inv"], provided, CancellationToken.None);
            Assert.That(outputs["inv"].Values[0], Is.TypeOf<ImageBatch>());
            TestContext.Out.WriteLine($"a 32 MB slice was served by {runner.Served.Last()}");
            Assert.That(runner.Served.Last(), Is.EqualTo("local"), "the transfer term keeps it on the requester");
            Assert.That(p1.Peer!.Completed, Is.EqualTo(0));
        }
        finally { foreach (var m in members) m.Dispose(); }
    }

    [Test]
    public async Task The_host_serves_a_skill_locally_only_with_its_models_on_disk_fitting_the_budget_on_its_backend()
    {
        var peer = new SlicePeer(new PromptExecutor(Registry()), "OpenCL/Ellesmere");
        var host = new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>(["sha256:aa", "sha256:bb"]));
        var both = SliceSkills.Of([("sha256:aa", 3L << 30), ("sha256:bb", 1L << 30)], "OpenCL/Ellesmere");
        Assert.That(host.CanServeLocally(both), Is.False, "nothing advertised yet: no claim");
        await host.GetStateAsync();
        Assert.That(host.CanServeLocally(both), Is.True);
        Assert.That(host.CanServeLocally(SliceSkills.Of([("sha256:aa", 3L << 30), ("sha256:cc", 1L << 30)], "OpenCL/Ellesmere")), Is.False, "a model not on this disk");
        Assert.That(host.CanServeLocally(SliceSkills.Of([("sha256:aa", 9L << 30)], "OpenCL/Ellesmere")), Is.False, "a model larger than the budget");
        Assert.That(host.CanServeLocally(SliceSkills.Of([("sha256:aa", 3L << 30)], "WebGPU/amd gcn-4")), Is.False, "another backend");
    }
}
