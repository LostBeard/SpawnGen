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
}
