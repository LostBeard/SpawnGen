using SpawnDev.SpawnJS.Cryptography;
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
/// M4 across TWO machines (docs/PLANS.md "M4 remote slices" (c)): the two halves run on different PCs, meet through a self-hosted tracker
/// (SpawnDev.RTC.ServerApp, never a public one) with SwarmConnector, and swap what enrolment needs through a folder both can read
/// (HIVE_EXCHANGE, e.g. a folder on the shared D: drive): the peer writes its device public key; the requester, which keeps the root
/// key, signs a registry enrolling both devices and writes the registry wire bytes, the root public key and the hive id. A CPU slice is
/// byte-identical only on the same backend, so both sides run the slice on the CPU ("cpu").
/// <para>Run the peer first: <c>HIVE_EXCHANGE=... HIVE_TRACKER=ws://host:5590/announce dotnet test --filter Two_machines_peer -- NUnit.Explicit=true</c>,
/// then the requester on the other PC with the same settings and <c>--filter Two_machines_requester</c>.</para>
/// </summary>
public class TwoMachineTests
{
    const string Explain = "Two-machine M4 gate: needs HIVE_EXCHANGE, HIVE_TRACKER and the other half running on another PC.";

    /// <summary>
    /// The desktop WebRTC stack's SCTP sender for a LAN (Seven, 2026-11-30): its defaults (4 chunks per 50 ms) cap bulk transfer near 0.2 MB/s;
    /// 256 per 2 ms measured 10.5 MB/s. Only the sender's setting matters; the browser's native stack ignores it.
    /// </summary>
    static readonly SpawnDev.RTC.RTCPeerConnectionConfig LanRtc = new() { X_SctpMaxBurst = 256, X_SctpBurstPeriodMilliseconds = 2 };

    static (string Exchange, string Tracker) Settings()
    {
        var exchange = Environment.GetEnvironmentVariable("HIVE_EXCHANGE");
        var tracker = Environment.GetEnvironmentVariable("HIVE_TRACKER");
        if (string.IsNullOrEmpty(exchange) || string.IsNullOrEmpty(tracker)) Assert.Ignore("HIVE_EXCHANGE and HIVE_TRACKER are not set.");
        Directory.CreateDirectory(exchange);
        return (exchange, tracker);
    }

    static async Task<byte[]> WaitForFileAsync(string path, TimeSpan timeout)
    {
        var until = DateTime.UtcNow + timeout;
        while (DateTime.UtcNow < until)
        {
            if (File.Exists(path))
                try { var b = await File.ReadAllBytesAsync(path); if (b.Length > 0) return b; } catch (IOException) { }
            await Task.Delay(500);
        }
        throw new TimeoutException($"{path} did not appear within {timeout.TotalMinutes:F0} min.");
    }

    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);

    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 96L), ("height", 64L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("noise", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 5L), ("sigma", 2.3));
        g.Add("inv", "ImageInvert", ("image", PromptInput.Link("noise")));
        g.Add("sharp", "ImageSharpen", ("image", PromptInput.Link("inv")), ("sharpen_radius", 2L), ("sigma", 1.1), ("alpha", 0.7));
        g.Add("blur2", "ImageBlur", ("image", PromptInput.Link("sharp")), ("blur_radius", 2L), ("sigma", 0.9));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("blur2")));
        return g;
    }

    [Test, Explicit(Explain), CancelAfter(20 * 60_000)]
    public async Task Two_machines_peer_serves_a_slice()
    {
        var (exchange, tracker) = Settings();
        foreach (var f in new[] { "peer.pub", "registry.bin", "root.pub", "hive.id", "done" }) File.Delete(Path.Combine(exchange, f));
        var crypto = new DotNetCrypto();
        var me = await SwarmKey.GenerateAsync(crypto);
        await File.WriteAllBytesAsync(Path.Combine(exchange, "peer.pub"), me.PublicKey);
        TestContext.Out.WriteLine($"{Environment.MachineName}: peer key written; waiting for the requester's registry");
        var registry = await WaitForFileAsync(Path.Combine(exchange, "registry.bin"), TimeSpan.FromMinutes(15));
        var rootPub = await WaitForFileAsync(Path.Combine(exchange, "root.pub"), TimeSpan.FromMinutes(1));
        var hive = await WaitForFileAsync(Path.Combine(exchange, "hive.id"), TimeSpan.FromMinutes(1));
        var verifier = new RegistryVerifier(crypto, hive, rootPub);
        Assert.That(await verifier.AcceptAsync(registry), Is.EqualTo(RegistryDecision.Accepted));
        var peer = new SlicePeer(new PromptExecutor(Registry()), "cpu");
        var sessions = 0;
        await using var connector = new SwarmConnector(crypto, me, verifier, tracker, LanRtc)
        {
            OnSession = s => { peer.Attach(s); s.Start(); Interlocked.Increment(ref sessions); return Task.CompletedTask; },
        };
        connector.OnHandshakeFailed += r => TestContext.Out.WriteLine($"handshake failed: {r.Failure} {r.Detail}");
        await connector.StartAsync();
        TestContext.Out.WriteLine($"{Environment.MachineName}: in the hive's room on {tracker}; serving until the requester says done");
        await WaitForFileAsync(Path.Combine(exchange, "done"), TimeSpan.FromMinutes(15));
        TestContext.Out.WriteLine($"{Environment.MachineName}: {sessions} session(s), {peer.Completed} slice(s) answered");
        Assert.That(peer.Completed, Is.GreaterThanOrEqualTo(1));
    }

    [Test, Explicit(Explain), CancelAfter(20 * 60_000)]
    public async Task Two_machines_requester_gets_the_slice_byte_identical()
    {
        var (exchange, tracker) = Settings();
        var crypto = new DotNetCrypto();
        var peerPub = await WaitForFileAsync(Path.Combine(exchange, "peer.pub"), TimeSpan.FromMinutes(15));
        var root = await SwarmKey.GenerateAsync(crypto);
        var hive = await SwarmKey.HiveIdAsync(crypto, root.PublicKey);
        var me = await SwarmKey.GenerateAsync(crypto);
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var registry = await SwarmRegistry.CreateSignedAsync(root, hive, 1,
            [new SwarmMember(me.PublicKey, SwarmRole.Worker, 10, "requester", now), new SwarmMember(peerPub, SwarmRole.Worker, 10, "peer", now)],
            [new SwarmOwner(root.PublicKey, "root", now)], []);
        var verifier = new RegistryVerifier(crypto, hive, root.PublicKey);
        Assert.That(await verifier.AcceptAsync(registry.ToWire()), Is.EqualTo(RegistryDecision.Accepted));
        await File.WriteAllBytesAsync(Path.Combine(exchange, "root.pub"), root.PublicKey);
        await File.WriteAllBytesAsync(Path.Combine(exchange, "hive.id"), hive);
        await File.WriteAllBytesAsync(Path.Combine(exchange, "registry.bin"), registry.ToWire());

        var sessionReady = new TaskCompletionSource<(SwarmSession Session, SliceClient Client)>(TaskCreationOptions.RunContinuationsAsynchronously);
        await using var connector = new SwarmConnector(crypto, me, verifier, tracker, LanRtc)
        {
            OnSession = s =>
            {
                if (!s.PeerDevicePublicKey.AsSpan().SequenceEqual(peerPub)) return Task.CompletedTask;
                var client = new SliceClient(s);
                s.Start();
                sessionReady.TrySetResult((s, client));
                return Task.CompletedTask;
            },
        };
        connector.OnHandshakeFailed += r => TestContext.Out.WriteLine($"handshake failed: {r.Failure} {r.Detail}");
        await connector.StartAsync();
        try
        {
            var (session, client) = await sessionReady.Task.WaitAsync(TimeSpan.FromMinutes(3));
            var registryN = Registry();
            var plain = (ImageBatch)(await new PromptExecutor(registryN).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "blur2"] })).Outputs["blur2"].Values[0]!;
            var local = (ImageBatch)(await new PromptExecutor(registryN).ExecuteAsync(PromptSlicer.Upstream(Whole(), "sharp"), new ExecutionOptions { OutputNodeIds = ["sharp"] })).Outputs["sharp"].Values[0]!;
            // the peer gets the slice and the blurred picture this side already has, so it runs the invert and the sharpen
            var noise = (await new PromptExecutor(registryN).ExecuteAsync(PromptSlicer.Upstream(Whole(), "noise"), new ExecutionOptions { OutputNodeIds = ["noise"] })).Outputs["noise"];
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var remote = await client.RunAsync(PromptSlicer.Upstream(Whole(), "sharp"), "cpu", ["sharp"], new Dictionary<string, NodeOutputs> { ["noise"] = noise });
            sw.Stop();
            var got = (ImageBatch)remote["sharp"].Values[0]!;
            int differ = Enumerable.Range(0, local.Data.Length).Count(i => BitConverter.SingleToInt32Bits(local.Data[i]) != BitConverter.SingleToInt32Bits(got.Data[i]));
            var spliced = await new PromptExecutor(registryN).ExecuteAsync(Whole(),
                new ExecutionOptions { OutputNodeIds = ["out", "blur2"], ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["sharp"] = remote["sharp"] } });
            var splicedPicture = (ImageBatch)spliced.Outputs["blur2"].Values[0]!;
            int pictureDiffer = Enumerable.Range(0, plain.Data.Length).Count(i => BitConverter.SingleToInt32Bits(plain.Data[i]) != BitConverter.SingleToInt32Bits(splicedPicture.Data[i]));
            TestContext.Out.WriteLine($"{Environment.MachineName} -> peer over {tracker}: round trip {sw.Elapsed.TotalMilliseconds:F0} ms; slice result values differing {differ} of {local.Data.Length}; " +
                $"spliced picture differing {pictureDiffer}; spliced run executed {string.Join(", ", spliced.Executed)}");
            Assert.That(differ, Is.EqualTo(0), "the peer's result is this machine's, bit for bit");
            Assert.That(pictureDiffer, Is.EqualTo(0));
            Assert.That(spliced.Executed, Does.Contain("blur2").And.Not.Contain("sharp"));
        }
        finally { await File.WriteAllTextAsync(Path.Combine(exchange, "done"), "done"); }
    }
}
