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
                var link = await SwarmLink.ConnectAsync(crypto, list[i].Key, list[i].Verifier, list[j].Key, list[j].Verifier);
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
}
