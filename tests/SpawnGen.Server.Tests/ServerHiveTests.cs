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

    static WebApplication Server(string dir, string? hiveFolder) => ServerApp.Build(
        ["--urls", "http://127.0.0.1:0", $"--SpawnGen:ModelsPath={dir}/models", $"--SpawnGen:OutputPath={dir}/output", $"--SpawnGen:InputPath={dir}/input",
         $"--SpawnGen:TempPath={dir}/temp", $"--SpawnGen:UserPath={dir}/user", "--environment", "Development", .. (hiveFolder is null ? Array.Empty<string>() : [$"--SpawnGen:HiveFolder={hiveFolder}"])],
        builder => builder.Services.AddSingleton(SharedGpu.Runtime));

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
            await using var requester = await HiveMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, a), null, null, new HiveNodeOptions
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
