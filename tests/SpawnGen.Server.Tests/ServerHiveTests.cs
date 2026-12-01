using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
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
using SpawnGen.Runtime;

namespace SpawnGen.Server.Tests;

/// <summary>
/// SpawnGen.Server as a hive member (ServerOptions.HiveFolder): a real tracker in this process, an owner that enrols the server's folder and a
/// requester's, and the requester's slice served by the server through its own prompt queue (no UI history). A server whose folder is not
/// enrolled logs its device key and runs as usual.
/// </summary>
public class ServerHiveTests
{
    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 32L), ("height", 24L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("a", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.4));
        g.Add("b", "ImageInvert", ("image", PromptInput.Link("a")));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("b")));
        return g;
    }

    static WebApplication Server(string dir, string? hiveFolder, string? ownerFolder = null) => ServerApp.Build(
        ["--urls", "http://127.0.0.1:0", $"--SpawnGen:ModelsPath={dir}/models", $"--SpawnGen:OutputPath={dir}/output", $"--SpawnGen:InputPath={dir}/input",
         $"--SpawnGen:TempPath={dir}/temp", $"--SpawnGen:UserPath={dir}/user", "--environment", "Development",
         .. (hiveFolder is null ? Array.Empty<string>() : [$"--SpawnGen:HiveFolder={hiveFolder}"]),
         .. (ownerFolder is null ? Array.Empty<string>() : [$"--SpawnGen:HiveOwnerFolder={ownerFolder}"])],
        builder => builder.Services.AddSingleton(SharedGpu.Runtime));

    /// <summary>
    /// The owner flow over HTTP (the Studio's "Add a device"): the server is the hive's owner AND a member; /hive/pair gives an invite, a new
    /// device joins with it, /hive/pair/{id} shows the device's code, the owner confirms, and the new device's slice is served by the server
    /// (its running membership took the new registry at once).
    /// </summary>
    [Test, CancelAfter(300_000)]
    public async Task The_owner_server_pairs_a_device_over_http_and_serves_it()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-ownerpair-" + Guid.NewGuid().ToString("N"));
        var trackerBuilder = WebApplication.CreateBuilder();
        trackerBuilder.WebHost.UseUrls("http://127.0.0.1:0");
        await using var tracker = trackerBuilder.Build();
        tracker.UseWebSockets();
        tracker.UseRtcSignaling("/announce");
        await tracker.StartAsync();
        string trackerUrl = tracker.Urls.Single().Replace("http://", "ws://") + "/announce";
        try
        {
            var crypto = new DotNetCrypto();
            string owner = Path.Combine(root, "owner"), serverHive = Path.Combine(root, "server-hive"), b = Path.Combine(root, "b");
            await HiveOwner.EnrollAsync(crypto, owner, trackerUrl, 1, [(serverHive, "server", SwarmRole.Coordinator)]);
            await using var server = Server(Path.Combine(root, "server"), serverHive, owner);
            await server.StartAsync();
            var address = server.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
            using var http = new HttpClient { BaseAddress = new Uri(address) };

            var started = System.Text.Json.Nodes.JsonNode.Parse(await (await http.PostAsync("/hive/pair?minutes=2", null)).Content.ReadAsStringAsync())!;
            string id = (string)started["id"]!, invite = (string)started["invite"]!;
            var deviceCode = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            var joining = HivePairing.JoinAsync(crypto, b, Convert.FromHexString(invite), "laptop", c => deviceCode.TrySetResult(c));
            System.Text.Json.Nodes.JsonNode state;
            do { await Task.Delay(200); state = System.Text.Json.Nodes.JsonNode.Parse(await http.GetStringAsync($"/hive/pair/{id}"))!; }
            while ((string)state["state"]! == "waiting");
            Assert.That((string)state["state"]!, Is.EqualTo("confirm"));
            Assert.That(((string)state["code"]!, (string)state["label"]!), Is.EqualTo((await deviceCode.Task, "laptop")), "the owner sees the device's code");
            (await http.PostAsync($"/hive/pair/{id}/confirm?match=true", null)).EnsureSuccessStatusCode();
            Assert.That((await joining).Succeeded, Is.True);
            do { await Task.Delay(200); state = System.Text.Json.Nodes.JsonNode.Parse(await http.GetStringAsync($"/hive/pair/{id}"))!; }
            while ((string)state["state"]! == "confirm");
            Assert.That((string)state["state"]!, Is.EqualTo("paired"), (string?)state["detail"]);

            // the new device sends a slice: the server (whose running membership took the new registry) serves it
            var registry = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);
            var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "b"] })).Outputs["b"].Values[0]!;
            await using var laptop = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, b), null, null, new HiveNodeOptions
            {
                AdvertInterval = TimeSpan.FromSeconds(1), DemandInterval = TimeSpan.FromSeconds(1), PlanInterval = TimeSpan.FromSeconds(1),
                AdvertWait = TimeSpan.FromSeconds(1), PickTimeout = TimeSpan.FromSeconds(60), DemandWindow = TimeSpan.FromSeconds(30),
            });
            var deadline = DateTime.UtcNow.AddSeconds(60);
            while (laptop.Sessions == 0 && DateTime.UtcNow < deadline) await Task.Delay(200);
            Assert.That(laptop.Sessions, Is.GreaterThan(0), "the paired device met the server");
            var runner = new HiveSliceRunner(laptop.Node, SliceSkills.Of([("sha256:tiny", 1000L)], SliceBackend.Of(SharedGpu.Runtime.Accelerator)), 1.0,
                s => laptop.ClientFor(s), new PromptExecutor(registry));
            var run = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            Assert.That(((ImageBatch)run.Outputs["b"].Values[0]!).Data, Is.EqualTo(plain.Data));
            Assert.That(runner.Served.Single(), Is.EqualTo(Convert.ToHexString(await File.ReadAllBytesAsync(Path.Combine(serverHive, "device.pub"))).ToLowerInvariant()));
            await server.StopAsync();
        }
        finally
        {
            await tracker.StopAsync();
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    [Test, CancelAfter(300_000)]
    public async Task The_server_joins_the_hive_from_its_folder_and_serves_slices_through_its_queue()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-serverhive-" + Guid.NewGuid().ToString("N"));
        var trackerBuilder = WebApplication.CreateBuilder();
        trackerBuilder.WebHost.UseUrls("http://127.0.0.1:0");
        await using var tracker = trackerBuilder.Build();
        tracker.UseWebSockets();
        tracker.UseRtcSignaling("/announce");
        await tracker.StartAsync();
        string trackerUrl = tracker.Urls.Single().Replace("http://", "ws://") + "/announce";
        try
        {
            var crypto = new DotNetCrypto();
            string owner = Path.Combine(root, "owner"), serverHive = Path.Combine(root, "server-hive"), a = Path.Combine(root, "a");
            await HiveOwner.EnrollAsync(crypto, owner, trackerUrl, 1, [(serverHive, "server", SwarmRole.Coordinator), (a, "requester", SwarmRole.Coordinator)]);
            await using var server = Server(Path.Combine(root, "server"), serverHive);
            await server.StartAsync();
            var queue = server.Services.GetRequiredService<PromptQueue>();
            string backend = SliceBackend.Of(SharedGpu.Runtime.Accelerator);

            var registry = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);
            var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "b"] })).Outputs["b"].Values[0]!;
            await using var requester = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, a), null, null, new HiveNodeOptions
            {
                AdvertInterval = TimeSpan.FromSeconds(1), DemandInterval = TimeSpan.FromSeconds(1), PlanInterval = TimeSpan.FromSeconds(1),
                AdvertWait = TimeSpan.FromSeconds(1), PickTimeout = TimeSpan.FromSeconds(60), DemandWindow = TimeSpan.FromSeconds(30),
            });
            var deadline = DateTime.UtcNow.AddSeconds(60);
            while (requester.Sessions == 0 && DateTime.UtcNow < deadline) await Task.Delay(200);
            Assert.That(requester.Sessions, Is.GreaterThan(0), "the requester met the server through the tracker");

            var skill = SliceSkills.Of([("sha256:tiny", 1000L)], backend);
            var runner = new HiveSliceRunner(requester.Node, skill, 1.0, s => requester.ClientFor(s), new PromptExecutor(registry));
            var run = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            var serverKey = Convert.ToHexString(await File.ReadAllBytesAsync(Path.Combine(serverHive, "device.pub"))).ToLowerInvariant();
            Assert.That(((ImageBatch)run.Outputs["b"].Values[0]!).Data, Is.EqualTo(plain.Data), "the plain run's bytes");
            Assert.That(runner.Served.Single(), Is.EqualTo(serverKey), "served by the server");
            Assert.That(queue.History, Is.Empty, "through its queue as a direct run: no UI history");
            await server.StopAsync();
        }
        finally
        {
            await tracker.StopAsync();
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    /// <summary>The owner answers that the codes do not match: pairing fails and the device is not enrolled.</summary>
    [Test, CancelAfter(300_000)]
    public async Task An_owner_who_refuses_the_code_enrols_nothing()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-ownerrefuse-" + Guid.NewGuid().ToString("N"));
        var trackerBuilder = WebApplication.CreateBuilder();
        trackerBuilder.WebHost.UseUrls("http://127.0.0.1:0");
        await using var tracker = trackerBuilder.Build();
        tracker.UseWebSockets();
        tracker.UseRtcSignaling("/announce");
        await tracker.StartAsync();
        string trackerUrl = tracker.Urls.Single().Replace("http://", "ws://") + "/announce";
        try
        {
            var crypto = new DotNetCrypto();
            string owner = Path.Combine(root, "owner"), serverHive = Path.Combine(root, "server-hive"), b = Path.Combine(root, "b");
            await HiveOwner.EnrollAsync(crypto, owner, trackerUrl, 1, [(serverHive, "server", SwarmRole.Coordinator)]);
            var before = await File.ReadAllBytesAsync(Path.Combine(owner, "registry.bin"));
            await using var server = Server(Path.Combine(root, "server"), null, owner);
            await server.StartAsync();
            var address = server.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            var started = System.Text.Json.Nodes.JsonNode.Parse(await (await http.PostAsync("/hive/pair?minutes=2", null)).Content.ReadAsStringAsync())!;
            string id = (string)started["id"]!;
            var joining = HivePairing.JoinAsync(crypto, b, Convert.FromHexString((string)started["invite"]!), "stranger", _ => { });
            System.Text.Json.Nodes.JsonNode state;
            do { await Task.Delay(200); state = System.Text.Json.Nodes.JsonNode.Parse(await http.GetStringAsync($"/hive/pair/{id}"))!; }
            while ((string)state["state"]! == "waiting");
            (await http.PostAsync($"/hive/pair/{id}/confirm?match=false", null)).EnsureSuccessStatusCode();
            Assert.That((await joining).Succeeded, Is.False, "the device was not enrolled");
            do { await Task.Delay(200); state = System.Text.Json.Nodes.JsonNode.Parse(await http.GetStringAsync($"/hive/pair/{id}"))!; }
            while ((string)state["state"]! == "confirm");
            Assert.That((string)state["state"]!, Is.EqualTo("failed"));
            Assert.That(await File.ReadAllBytesAsync(Path.Combine(owner, "registry.bin")), Is.EqualTo(before), "the owner's registry is unchanged");
            Assert.That(File.Exists(Path.Combine(b, "registry.bin")), Is.False);
            await server.StopAsync();
        }
        finally
        {
            await tracker.StopAsync();
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    [Test, CancelAfter(120_000)]
    public async Task A_server_whose_folder_is_not_enrolled_runs_as_usual_and_has_a_key_to_enrol()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-serverhive-" + Guid.NewGuid().ToString("N"));
        try
        {
            var hive = Path.Combine(root, "hive");
            await using var server = Server(Path.Combine(root, "server"), hive);
            await server.StartAsync();
            Assert.That(File.Exists(Path.Combine(hive, "device.pub")), Is.True, "the device key to enrol was created");
            var address = server.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
            using var http = new HttpClient { BaseAddress = new Uri(address) };
            Assert.That((await http.GetAsync("/system_stats")).IsSuccessStatusCode, Is.True, "and the server runs");
            await server.StopAsync();
        }
        finally { try { Directory.Delete(root, true); } catch (IOException) { } }
    }
}
