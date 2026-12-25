using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using SpawnDev.Hive;
using SpawnDev.RTC.Server.Extensions;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Registry;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Hive;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Hive.Tests;

/// <summary>
/// A hive of members started from their folders (HiveIdentity, HiveOwner, HiveSliceMember): a real tracker in this process (SpawnDev.RTC.Server on
/// a localhost port), an owner folder that enrols two device folders, device B serving slices, device A (host-less) sending them. B restarts
/// from its folder with the same key and serves again without being enrolled again.
/// </summary>
public class HiveMemberTests
{
    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);

    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 32L), ("height", 24L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("a", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.4));
        g.Add("b", "ImageInvert", ("image", PromptInput.Link("a")));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("b")));
        return g;
    }

    static HiveNodeOptions Fast() => new()
    {
        AdvertInterval = TimeSpan.FromSeconds(1), DemandInterval = TimeSpan.FromSeconds(1), PlanInterval = TimeSpan.FromSeconds(1),
        AdvertWait = TimeSpan.FromSeconds(1), RetryAfter = TimeSpan.FromSeconds(5), DirectiveResendAfter = TimeSpan.FromSeconds(3),
        PickTimeout = TimeSpan.FromSeconds(30), DemandWindow = TimeSpan.FromSeconds(30),
    };

    /// <summary>
    /// TJ (2026-12-07): an open Hive panel said "connected to 0 device(s)" on one device and 1 on the other: nothing told it the count changed.
    /// SessionsChanged fires when a session opens and when it closes, and Sessions already counts the change when it does.
    /// </summary>
    [Test, CancelAfter(180_000)]
    public async Task SessionsChanged_fires_when_a_session_opens_and_closes_with_the_count_already_updated()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-hive-" + Guid.NewGuid().ToString("N"));
        var tracker = WebApplication.CreateBuilder();
        tracker.WebHost.UseUrls("http://127.0.0.1:0");
        await using var trackerApp = tracker.Build();
        trackerApp.UseWebSockets();
        trackerApp.UseRtcSignaling("/announce");
        await trackerApp.StartAsync();
        string trackerUrl = trackerApp.Urls.Single().Replace("http://", "ws://") + "/announce";
        try
        {
            var crypto = new DotNetCrypto();
            string owner = Path.Combine(root, "owner"), a = Path.Combine(root, "a"), b = Path.Combine(root, "b");
            await HiveOwner.EnrollAsync(crypto, owner, trackerUrl, 1, [(a, "a", SwarmRole.Coordinator), (b, "b", SwarmRole.Coordinator)]);
            var seenA = new System.Collections.Concurrent.ConcurrentQueue<int>();
            var seenB = new System.Collections.Concurrent.ConcurrentQueue<int>();
            await using var memberA = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, a), null, null, Fast());
            memberA.SessionsChanged += () => seenA.Enqueue(memberA.Sessions);
            var memberB = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, b), null, null, Fast());
            memberB.SessionsChanged += () => seenB.Enqueue(memberB.Sessions);
            var deadline = DateTime.UtcNow.AddSeconds(60);
            while ((!seenA.Contains(1) || !seenB.Contains(1)) && DateTime.UtcNow < deadline) await Task.Delay(100);
            Assert.That(seenA, Does.Contain(1), "A was told of its session to B, counted");
            Assert.That(seenB, Does.Contain(1), "B was told of its session to A, counted");

            await memberB.DisposeAsync();
            deadline = DateTime.UtcNow.AddSeconds(60);
            while (seenA.LastOrDefault() != 0 && DateTime.UtcNow < deadline) await Task.Delay(100);
            Assert.That(seenA.LastOrDefault(), Is.EqualTo(0), "A was told the session closed, and counts 0: " + string.Join(",", seenA));
        }
        finally
        {
            await trackerApp.StopAsync();
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    [Test, CancelAfter(300_000)]
    public async Task Members_started_from_their_folders_serve_slices_and_a_restart_keeps_the_device()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-hive-" + Guid.NewGuid().ToString("N"));
        var tracker = WebApplication.CreateBuilder();
        tracker.WebHost.UseUrls("http://127.0.0.1:0");
        await using var trackerApp = tracker.Build();
        trackerApp.UseWebSockets();
        trackerApp.UseRtcSignaling("/announce");
        await trackerApp.StartAsync();
        string trackerUrl = trackerApp.Urls.Single().Replace("http://", "ws://") + "/announce";
        try
        {
            var crypto = new DotNetCrypto();
            string owner = Path.Combine(root, "owner"), a = Path.Combine(root, "a"), b = Path.Combine(root, "b");
            Assert.That(async () => await HiveIdentity.LoadAsync(crypto, b), Throws.InvalidOperationException.With.Message.Contains("not enrolled"), "before enrolment");
            await HiveOwner.EnrollAsync(crypto, owner, trackerUrl, 1, [(a, "a", SwarmRole.Coordinator), (b, "b", SwarmRole.Coordinator)]);
            var bKey = await File.ReadAllBytesAsync(Path.Combine(b, "device.pub"));
            if (OperatingSystem.IsWindows())
            {
                var rules = new FileInfo(Path.Combine(b, "device.key")).GetAccessControl().GetAccessRules(true, true, typeof(System.Security.Principal.SecurityIdentifier));
                Assert.That(rules.Count, Is.EqualTo(1), "the private key file grants only this user");
            }

            const string dit = "sha256:aa", encoder = "sha256:bb";
            var skill = SliceSkills.Of([(dit, 3L << 30), (encoder, 1L << 30)], "cpu");
            var registry = Registry();
            var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "b"] })).Outputs["b"].Values[0]!;

            async Task<HiveSliceMember> StartB()
            {
                var peer = new SlicePeer(new PromptExecutor(registry), "cpu");
                var host = new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>([dit, encoder]));
                return await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, b), peer, host, Fast());
            }
            var memberB = await StartB();
            await using var memberA = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, a), null, null, Fast());
            async Task Run(string what)
            {
                var deadline = DateTime.UtcNow.AddSeconds(60);
                while (memberA.Sessions == 0 && DateTime.UtcNow < deadline) await Task.Delay(200);
                Assert.That(memberA.Sessions, Is.GreaterThan(0), $"{what}: A met B through the tracker");
                var runner = new HiveSliceRunner(memberA.Node, skill, 1.0, s => memberA.ClientFor(s), new PromptExecutor(registry));
                var run = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
                {
                    OutputNodeIds = ["out", "b"],
                    Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
                });
                Assert.That(((ImageBatch)run.Outputs["b"].Values[0]!).Data, Is.EqualTo(plain.Data), $"{what}: the plain run's bytes");
                Assert.That(runner.Served.Single(), Is.EqualTo(Convert.ToHexString(bKey).ToLowerInvariant()), $"{what}: served by B");
            }
            await Run("first");

            // B restarts from its folder: same device key, so the registry still enrols it and A meets it again
            await memberB.DisposeAsync();
            memberB = await StartB();
            await using (memberB)
            {
                Assert.That(await File.ReadAllBytesAsync(Path.Combine(b, "device.pub")), Is.EqualTo(bKey), "the same device after a restart");
                await Run("after B restarted");
            }
        }
        finally
        {
            await trackerApp.StopAsync();
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    /// <summary>
    /// Pairing through the tracker (Swarm 0.2.9): the owner shows an invite, the new device scans it, both see the same 6-digit code, the owner
    /// confirms. The new device's folder then starts it as a member, and it serves a member that was enrolled BEFORE it (whose registry does
    /// not list it yet): the hive's registry spreads.
    /// </summary>
    [Test, CancelAfter(300_000)]
    public async Task A_device_paired_through_the_tracker_joins_and_serves_an_earlier_member()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-pair-" + Guid.NewGuid().ToString("N"));
        var tracker = WebApplication.CreateBuilder();
        tracker.WebHost.UseUrls("http://127.0.0.1:0");
        await using var trackerApp = tracker.Build();
        trackerApp.UseWebSockets();
        trackerApp.UseRtcSignaling("/announce");
        await trackerApp.StartAsync();
        string trackerUrl = trackerApp.Urls.Single().Replace("http://", "ws://") + "/announce";
        try
        {
            var crypto = new DotNetCrypto();
            string owner = Path.Combine(root, "owner"), a = Path.Combine(root, "a"), b = Path.Combine(root, "b");
            await HiveOwner.EnrollAsync(crypto, owner, trackerUrl, 1, [(a, "a", SwarmRole.Coordinator)]);

            var guestCode = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            var invite = new TaskCompletionSource<byte[]>(TaskCreationOptions.RunContinuationsAsynchronously);
            var hosting = HivePairing.HostAsync(crypto, owner, TimeSpan.FromSeconds(90), i => { invite.SetResult(i.ToBytes()); return Task.CompletedTask; },
                async prompt => prompt.ShortCode == await guestCode.Task && prompt.Label == "studio");
            var joining = HivePairing.JoinAsync(crypto, b, await invite.Task, "studio", code => guestCode.TrySetResult(code));
            var (hostResult, joinResult) = (await hosting, await joining);
            Assert.That(hostResult.Succeeded, Is.True, $"owner: {hostResult.Outcome} {hostResult.Detail}");
            Assert.That(joinResult.Succeeded, Is.True, $"device: {joinResult.Outcome} {joinResult.Detail}");
            Assert.That(File.ReadAllText(Path.Combine(b, "tracker.txt")), Is.EqualTo(trackerUrl), "the tracker came in the invite");
            Assert.That((await HiveIdentity.LoadAsync(crypto, b)).TrustState, Is.Not.Null.And.Not.Empty, "the trust state is kept from the pairing on, before the member runs for the first time");

            const string dit = "sha256:aa";
            var skill = SliceSkills.Of([(dit, 1L << 30)], "cpu");
            var registry = Registry();
            var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "b"] })).Outputs["b"].Values[0]!;
            var peer = new SlicePeer(new PromptExecutor(registry), "cpu");
            var older = await File.ReadAllBytesAsync(Path.Combine(a, "registry.bin"));
            var newer = await File.ReadAllBytesAsync(Path.Combine(b, "registry.bin"));
            Assert.That(older, Is.Not.EqualTo(newer), "A was enrolled before B: its folder has the older registry");
            await using var memberB = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, b), peer,
                new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>([dit])), Fast());
            await using var memberA = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, a), null, null, Fast());
            var deadline = DateTime.UtcNow.AddSeconds(60);
            while (memberA.Sessions == 0 && DateTime.UtcNow < deadline) await Task.Delay(200);
            Assert.That(memberA.Sessions, Is.GreaterThan(0), "A (enrolled before B) met the paired device");
            // A learned the newer registry from B (Swarm's registry sync) and keeps it in its folder (Hive 0.2.9 KeepRegistry from either
            // path): before, a restart of A went back to the registry without B
            while (!(await File.ReadAllBytesAsync(Path.Combine(a, "registry.bin"))).AsSpan().SequenceEqual(newer) && DateTime.UtcNow < deadline.AddSeconds(30)) await Task.Delay(200);
            Assert.That(await File.ReadAllBytesAsync(Path.Combine(a, "registry.bin")), Is.EqualTo(newer), "A keeps the registry it learned from B");
            var runner = new HiveSliceRunner(memberA.Node, skill, 1.0, s => memberA.ClientFor(s), new PromptExecutor(registry));
            var run = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            Assert.That(((ImageBatch)run.Outputs["b"].Values[0]!).Data, Is.EqualTo(plain.Data));
            Assert.That(runner.Served.Single(), Is.EqualTo(Convert.ToHexString(await File.ReadAllBytesAsync(Path.Combine(b, "device.pub"))).ToLowerInvariant()));
        }
        finally
        {
            await trackerApp.StopAsync();
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    /// <summary>
    /// Owner recovery (Swarm / Hive 0.3.0 takeover): A, B and D enrolled under root R; B made a co-owner; R is lost; B takes over and signs as
    /// root; D, offline all along and still pinned to R, starts from its folder: it must meet B (catching up the rotation in the handshake) and
    /// get B's slice served, and afterwards its folder pins B.
    /// </summary>
    [Test, CancelAfter(300_000)]
    public async Task A_member_offline_during_an_owner_takeover_catches_up_when_it_starts()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-takeover-" + Guid.NewGuid().ToString("N"));
        var tracker = WebApplication.CreateBuilder();
        tracker.WebHost.UseUrls("http://127.0.0.1:0");
        await using var trackerApp = tracker.Build();
        trackerApp.UseWebSockets();
        trackerApp.UseRtcSignaling("/announce");
        await trackerApp.StartAsync();
        string trackerUrl = trackerApp.Urls.Single().Replace("http://", "ws://") + "/announce";
        try
        {
            var crypto = new DotNetCrypto();
            string owner = Path.Combine(root, "owner"), b = Path.Combine(root, "b"), d = Path.Combine(root, "d");
            await HiveOwner.EnrollAsync(crypto, owner, trackerUrl, 1, [(b, "b", SwarmRole.Coordinator), (d, "d", SwarmRole.Coordinator)]);
            // R makes B a co-owner (registry 2), and every member has it
            var r = await HiveOwner.RootKeyAsync(crypto, owner);
            var bKey = await HiveIdentity.DeviceKeyAsync(crypto, b);
            var reg1 = SwarmRegistry.FromWire(await File.ReadAllBytesAsync(Path.Combine(owner, "registry.bin")));
            long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var reg2 = (await SwarmRegistry.CreateSignedAsync(r, reg1.HiveId, 2, reg1.Members, [.. reg1.Owners, new SwarmOwner(bKey.PublicKey, "b", now)], reg1.Revocations)).ToWire();
            foreach (var f in new[] { owner, b, d }) await File.WriteAllBytesAsync(Path.Combine(f, "registry.bin"), reg2);

            // R is lost. B takes over and signs as root (D is offline).
            var registry = Registry();
            var peer = new SlicePeer(new PromptExecutor(registry), "cpu");
            await using var memberB = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, b), peer,
                new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>(["sha256:aa"])), Fast());
            var current = memberB.Member.Registry!;
            var rotation = await RootRotation.CreateTakeoverAsync(bKey, current.HiveId, r.PublicKey, (ulong)now, current.Seq);
            Assert.That(await memberB.Member.AcceptRootRotationAsync(rotation.ToWire()), Is.EqualTo(RegistryDecision.Accepted), "B's takeover");
            var reg3 = await SwarmRegistry.CreateSignedAsync(bKey, current.HiveId, current.Seq + 1, current.Members,
                [.. current.Owners.Where(o => !o.OwnerPublicKey.AsSpan().SequenceEqual(r.PublicKey))], [.. current.Revocations, new SwarmRevocation(r.PublicKey, now, "taken over")]);
            Assert.That(await memberB.AcceptRegistryAsync(reg3.ToWire()), Is.EqualTo(RegistryDecision.Accepted), "B signs as root");

            // D starts from its folder, pinned to R with registry 2
            await using var memberD = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, d), null, null, Fast());
            var deadline = DateTime.UtcNow.AddSeconds(60);
            while (memberD.Sessions == 0 && DateTime.UtcNow < deadline) await Task.Delay(200);
            TestContext.Out.WriteLine($"D sessions {memberD.Sessions}; D pins B: {memberD.Member.PinnedRoot.AsSpan().SequenceEqual(bKey.PublicKey)}; D registry seq {memberD.Member.Registry?.Seq}");
            Assert.That(memberD.Sessions, Is.GreaterThan(0), "D meets B after the takeover");
            while (!memberD.Member.PinnedRoot.AsSpan().SequenceEqual(bKey.PublicKey) && DateTime.UtcNow < deadline) await Task.Delay(200);
            Assert.That(memberD.Member.PinnedRoot, Is.EqualTo(bKey.PublicKey), "D follows the takeover");
            Assert.That(memberD.Member.Registry!.Seq, Is.EqualTo(reg3.Seq), "D has B's registry");

            var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "b"] })).Outputs["b"].Values[0]!;
            var runner = new HiveSliceRunner(memberD.Node, SliceSkills.Of([("sha256:aa", 1L << 30)], "cpu"), 1.0, s => memberD.ClientFor(s), new PromptExecutor(registry));
            var run = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            Assert.That(((ImageBatch)run.Outputs["b"].Values[0]!).Data, Is.EqualTo(plain.Data), "B served D's slice");

            // a device paired AFTER the takeover pins B from its invite; B's handshake still carries the rotation out of R. E must skip what
            // precedes its pin and meet B (2026-12-01: E refused the rotation, SignerNotAuthorized, and never had a session)
            string e = Path.Combine(root, "e");
            var invited = new TaskCompletionSource<byte[]>(TaskCreationOptions.RunContinuationsAsynchronously);
            var eCode = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            var hosting = HivePairing.HostAsync(crypto, bKey, current.HiveId, memberB.Member.Registry!.ToWire(), trackerUrl, TimeSpan.FromSeconds(90),
                i => { invited.SetResult(i.ToBytes()); return Task.CompletedTask; }, async prompt => prompt.ShortCode == await eCode.Task);
            var joining = HivePairing.JoinAsync(crypto, e, await invited.Task, "e", code => eCode.TrySetResult(code));
            var (hosted, joined) = (await hosting, await joining);
            Assert.That(hosted.Result.Succeeded && joined.Succeeded, Is.True, $"E paired: {hosted.Result.Outcome} / {joined.Outcome}");
            Assert.That(await memberB.AcceptRegistryAsync(hosted.Registry!), Is.EqualTo(RegistryDecision.Accepted));
            await using var memberE = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, e), null, null, Fast());
            Assert.That(memberE.Member.PinnedRoot, Is.EqualTo(bKey.PublicKey), "E pins B from the invite");
            var eDeadline = DateTime.UtcNow.AddSeconds(45);
            var failures = new List<string>();
            memberE.HandshakeFailed += r => { lock (failures) failures.Add($"{r.Failure} {r.Detail}"); };
            while (memberE.Sessions == 0 && DateTime.UtcNow < eDeadline) await Task.Delay(200);
            Assert.That(memberE.Sessions, Is.GreaterThan(0), "E (paired after the takeover) meets the hive; handshake failures: " + string.Join(" | ", failures.Distinct()));
        }
        finally
        {
            await trackerApp.StopAsync();
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    /// <summary>
    /// An invite's QR code (SpawnDev.ILGPU.QR): a real-size invite (a pairing invite's hex) encodes, its rendered pixels decode back to the same
    /// text, and the panel's SVG draws exactly the module matrix.
    /// </summary>
    [Test]
    public async Task An_invite_QR_code_scans_back_to_the_invite_and_the_SVG_draws_its_modules()
    {
        var crypto = new DotNetCrypto();
        var root = Path.Combine(Path.GetTempPath(), "spawngen-qr-" + Guid.NewGuid().ToString("N"));
        try
        {
            await HiveOwner.EnrollAsync(crypto, Path.Combine(root, "owner"), "wss://hub.spawndev.com:44365/announce", 1, [(Path.Combine(root, "a"), "a", SwarmRole.Coordinator)]);
            var key = await HiveOwner.RootKeyAsync(crypto, Path.Combine(root, "owner"));
            var verifier = new RegistryVerifier(crypto, await File.ReadAllBytesAsync(Path.Combine(root, "owner", "hive.id")), key.PublicKey);
            await verifier.AcceptAsync(await File.ReadAllBytesAsync(Path.Combine(root, "owner", "registry.bin")));
            var invite = new SpawnDev.Swarm.Pairing.PairingHost(crypto, key, verifier).CreateInvite(TimeSpan.FromMinutes(5), "wss://hub.spawndev.com:44365/announce");
            var bytes = invite.ToBytes();
            string hex = Convert.ToHexString(bytes).ToLowerInvariant();

            // the camera frame the Scan test shows (Y plane of the .y4m), decoded back to the invite's exact bytes
            var y4m = HiveInvites.QrY4m(bytes);
            var header = System.Text.Encoding.ASCII.GetString(y4m, 0, Array.IndexOf(y4m, (byte)'\n'));
            int side = int.Parse(header.Split(' ').First(t => t.StartsWith('W'))[1..]);
            int start = Array.IndexOf(y4m, (byte)'\n', header.Length + 1) + 1;
            var rgba = new byte[side * side * 4];
            for (int i = 0; i < side * side; i++) { byte v = y4m[start + i]; rgba[4 * i] = v; rgba[4 * i + 1] = v; rgba[4 * i + 2] = v; rgba[4 * i + 3] = 255; }
            Assert.That(SpawnDev.ILGPU.QR.QRCode.DecodeBytes(rgba, side, side), Is.EqualTo(bytes), $"the invite ({bytes.Length} bytes) scans back exactly");
            Assert.That(HiveInvites.IsInvite(bytes) && !HiveInvites.IsInvite(System.Text.Encoding.ASCII.GetBytes("https://example.com")), Is.True, "only an invite counts");

            var m = HiveInvites.Matrix(bytes);
            Assert.That(m.GetLength(0), Is.LessThan(SpawnDev.ILGPU.QR.QRCode.EncodeMatrix(hex, SpawnDev.ILGPU.QR.QRTables.ECLevel.M).GetLength(0)), "the raw bytes make a smaller code than the hex text");
            var svg = HiveInvites.QrSvg(bytes);
            var drawn = System.Text.RegularExpressions.Regex.Matches(svg, @"M(\d+) (\d+)h1v1h-1z").Select(x => (int.Parse(x.Groups[1].Value) - 4, int.Parse(x.Groups[2].Value) - 4)).ToHashSet();
            int dark = 0;
            for (int y = 0; y < m.GetLength(0); y++)
                for (int x = 0; x < m.GetLength(1); x++)
                    if (m[y, x]) { dark++; Assert.That(drawn, Does.Contain((x, y))); }
            Assert.That(drawn, Has.Count.EqualTo(dark), "exactly the dark modules");
            TestContext.Out.WriteLine($"invite {bytes.Length} bytes -> {m.GetLength(0)} x {m.GetLength(0)} modules (hex text: {SpawnDev.ILGPU.QR.QRCode.EncodeMatrix(hex, SpawnDev.ILGPU.QR.QRTables.ECLevel.M).GetLength(0)}), SVG {svg.Length} characters");
        }
        finally { try { Directory.Delete(root, true); } catch (IOException) { } }
    }
}
