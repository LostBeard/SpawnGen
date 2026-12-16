using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Registry;
using SpawnGen.Hive;
using SpawnGen.Nodes.ML;
using SpawnGen.Runtime;

namespace SpawnGen.Server;

/// <summary>
/// The server as a hive member (ServerOptions.HiveFolder): it meets the hive through the folder's tracker and runs other members' slices IN
/// TURN with its own prompts (through its PromptQueue, so the model leases begin and end as for any prompt). It advertises its backend, its
/// budget (the model memory setting, else the accelerator's memory), the models really loaded (measured) and the content ids of its models
/// folder: those already recorded at once, the rest hashed in the background. Not enrolled: the device key to enrol is logged.
/// </summary>
public sealed class HiveService(ServerOptions options, PromptQueue queue, MlRuntime runtime, DesktopModelSource source, SpawnGen.Engine.Nodes.NodeRegistry registry,
    IServiceProvider services, ILogger<HiveService> log) : IHostedService
{
    HiveSliceMember? _member;

    /// <summary>This server's running hive membership, or null (no folder, not enrolled, or not started yet).</summary>
    public HiveSliceMember? Member => _member;
    readonly CancellationTokenSource _stop = new();

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        var crypto = new DotNetCrypto();
        HiveIdentity identity;
        try { identity = await HiveIdentity.LoadAsync(crypto, options.HiveFolder!); }
        catch (InvalidOperationException e) { log.LogWarning("[hive] {Message}", e.Message); return; }
        string backend = SliceBackend.Of(runtime.Accelerator);
        long budget = runtime.ModelMemoryBytes ?? runtime.DeviceMemoryBytes ?? 4L << 30;
        var peer = new SlicePeer((graph, opts, observer, ct) => queue.RunAsync(graph, opts, observer, ct), backend, runtime) { QueueAhead = () => queue.Remaining };
        var host = new SpawnGenSkillHost(peer, budget, () => source.KnownContentIdsAsync(_stop.Token), runtime);
        _member = await HiveSliceMember.StartAsync(crypto, identity, peer, host);
        var member = _member;
        peer.Serving += s => queue.Announce(PromptQueue.ServedEvent, ServedEvents.Data(s, member.LabelOf));
        // this server's own prompts: a sampler another member finishes sooner goes there (the offload policy)
        queue.PlanRemote = HiveOffload.For(_member, peer, registry, services, runtime).PlanForQueueAsync;
        log.LogInformation("[hive] member {Device} on {Backend} ({Budget:0.#} GB), tracker {Tracker}",
            Convert.ToHexString(identity.DeviceKey.PublicKey).ToLowerInvariant()[..16], backend, budget / 1e9, identity.TrackerUrl);
        _ = HashModelsAsync(_stop.Token);
    }

    /// <summary>Records the content id of every listed models-folder file not hashed yet, one at a time (so the host can advertise them).</summary>
    async Task HashModelsAsync(CancellationToken ct)
    {
        try
        {
            foreach (var (_, name, repo, file) in ModelFolders.All())
            {
                ct.ThrowIfCancellationRequested();
                if (!repo.StartsWith("local/", StringComparison.Ordinal)) continue;
                try { await source.GetContentIdAsync(repo, file, ct); }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException) { log.LogWarning("[hive] hashing {Name}: {Message}", name, e.Message); }
            }
        }
        catch (OperationCanceledException) { }
    }

    public async Task StopAsync(CancellationToken cancellationToken)
    {
        _stop.Cancel();
        if (_member is not null) await _member.DisposeAsync();
    }
}

/// <summary>The hive owner's command line (until pairing ships): enrol devices by their device.pub.</summary>
public static class HiveCli
{
    const string Usage = """
        usage:
          SpawnGen.Server hive init   --owner <dir> [--tracker <wss://host:port/announce>, default hub.spawndev.com] --folder <this device's hive folder> [--label <name>]
          SpawnGen.Server hive pair   --owner <dir> [--minutes <n>]            (shows an invite; confirm the 6-digit code the new device shows)
          SpawnGen.Server hive join   --folder <dir> --label <name> <invite hex>  (on the new device; shows the code to compare)
          SpawnGen.Server hive enroll --owner <dir> --tracker <ws url> --out <dir> [--seq <n>] <label>=<device.pub hex> ...   (without pairing)
          SpawnGen.Server hive qr     <invite hex> [--y4m <file>]   (prints the invite as a QR code; --y4m writes one camera frame of it)
          SpawnGen.Server hive probe  --folder <dir> --backend <AcceleratorType/Name> [--seconds <n>]   (sends a small slice; prints who served it)
        then run the server with --SpawnGen:HiveFolder=<that device's hive folder>
        """;

    static string? Option(string[] args, string name) { int i = Array.IndexOf(args, name); return i >= 0 && i + 1 < args.Length ? args[i + 1] : null; }

    /// <summary>Joins from <paramref name="folder"/> without serving, sends a small CPU slice that needs <paramref name="backend"/>, prints who served it.</summary>
    static async Task<int> ProbeAsync(IPortableCrypto crypto, string folder, string backend, TimeSpan wait)
    {
        var registry = new SpawnGen.Engine.Nodes.NodeRegistry().AddAssembly(typeof(SpawnGen.Nodes.Core.SaveImage).Assembly);
        var g = new SpawnGen.Engine.Graph.PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 32L), ("height", 24L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("a", "ImageInvert", ("image", SpawnGen.Engine.Graph.PromptInput.Link("pic")));
        g.Add("out", "PreviewAny", ("source", SpawnGen.Engine.Graph.PromptInput.Link("a")));
        var plain = (SpawnGen.Engine.Types.ImageBatch)(await new SpawnGen.Engine.Execution.PromptExecutor(registry).ExecuteAsync(g,
            new SpawnGen.Engine.Execution.ExecutionOptions { OutputNodeIds = ["out", "a"] })).Outputs["a"].Values[0]!;
        await using var member = await HiveSliceMember.StartAsync(crypto, await HiveIdentity.LoadAsync(crypto, folder), null, null);
        var until = DateTime.UtcNow + wait;
        while (member.Sessions == 0 && DateTime.UtcNow < until) await Task.Delay(250);
        if (member.Sessions == 0) { Console.WriteLine("probe: no member reachable"); return 1; }
        var runner = new HiveSliceRunner(member.Node, SliceSkills.Of([("sha256:probe", 1000L)], backend), 1.0, s => member.ClientFor(s),
            new SpawnGen.Engine.Execution.PromptExecutor(registry));
        var remote = await runner.RunAsync(SpawnGen.Engine.Graph.PromptSlicer.Upstream(g, "a"), ["a"], null, CancellationToken.None);
        var got = (SpawnGen.Engine.Types.ImageBatch)remote["a"].Values[0]!;
        bool same = got.Data.AsSpan().SequenceEqual(plain.Data);
        Console.WriteLine($"probe: served by {runner.Served.Last()} on {backend}; {(same ? "bytes match" : "BYTES DIFFER")}");
        await member.LogRoutesAsync();   // the network path each session took (drive-hive-bs.js)
        return same ? 0 : 1;
    }

    public static async Task<int> RunAsync(string[] args)
    {
        var crypto = new DotNetCrypto();
        switch (args.FirstOrDefault())
        {
            case "init":
            {
                if (Option(args, "--owner") is not { } initOwner || Option(args, "--folder") is not { } initFolder)
                { Console.Error.WriteLine(Usage); return 2; }
                string initTracker = Option(args, "--tracker") ?? HiveDefaults.TrackerUrl;
                await HiveOwner.EnrollAsync(crypto, initOwner, initTracker, 1, [(initFolder, Option(args, "--label") ?? Environment.MachineName, SwarmRole.Coordinator)]);
                Console.WriteLine($"hive created; this device is its first member ({initFolder}); the owner keeps {initOwner} (root.key: keep it private)");
                return 0;
            }
            case "pair":
            {
                if (Option(args, "--owner") is not { } pairOwner) { Console.Error.WriteLine(Usage); return 2; }
                double minutes = double.TryParse(Option(args, "--minutes"), out var m) ? m : 5;
                var result = await HivePairing.HostAsync(crypto, pairOwner, TimeSpan.FromMinutes(minutes),
                    invite => { Console.WriteLine($"on the new device run:  SpawnGen.Server hive join --folder <dir> --label <name> {Convert.ToHexString(invite.ToBytes()).ToLowerInvariant()}"); return Task.CompletedTask; },
                    prompt =>
                    {
                        Console.Write($"device '{prompt.Label}' shows the code {prompt.ShortCode}. Does the new device show the same code? [y/N] ");
                        return Task.FromResult(string.Equals(Console.ReadLine()?.Trim(), "y", StringComparison.OrdinalIgnoreCase));
                    });
                Console.WriteLine(result.Succeeded ? $"paired: '{result.DevicePublicKey?.Length}' byte key enrolled; members pick the new registry up from each other"
                    : $"not paired: {result.Outcome} ({result.Detail})");
                return result.Succeeded ? 0 : 1;
            }
            case "join":
            {
                var invite = args.LastOrDefault();
                if (Option(args, "--folder") is not { } joinFolder || Option(args, "--label") is not { } joinLabel || invite is null || invite.StartsWith("--", StringComparison.Ordinal))
                { Console.Error.WriteLine(Usage); return 2; }
                var joined = await HivePairing.JoinAsync(crypto, joinFolder, Convert.FromHexString(invite), joinLabel,
                    code => Console.WriteLine($"compare this code with the owner device: {code}"));
                Console.WriteLine(joined.Succeeded ? $"joined; run the server with --SpawnGen:HiveFolder={joinFolder}" : $"not joined: {joined.Outcome} ({joined.Detail})");
                return joined.Succeeded ? 0 : 1;
            }
            case "qr":
            {
                var hex = args.Skip(1).FirstOrDefault(a => !a.StartsWith("--", StringComparison.Ordinal) && a != Option(args, "--y4m"));
                if (hex is null) { Console.Error.WriteLine(Usage); return 2; }
                var invite = HiveInvites.FromHex(hex);
                if (!HiveInvites.IsInvite(invite)) { Console.Error.WriteLine("That is not a pairing invite."); return 2; }
                Console.OutputEncoding = System.Text.Encoding.UTF8;   // the half blocks need UTF-8 (a Windows console defaults to its code page)
                Console.Write(HiveInvites.QrText(invite));
                if (Option(args, "--y4m") is { } y4m) { await File.WriteAllBytesAsync(y4m, HiveInvites.QrY4m(invite)); Console.WriteLine($"wrote {y4m}"); }
                return 0;
            }
            case "probe":
            {
                if (Option(args, "--folder") is not { } probeFolder || Option(args, "--backend") is not { } backend) { Console.Error.WriteLine(Usage); return 2; }
                double seconds = double.TryParse(Option(args, "--seconds"), out var sec) ? sec : 60;
                return await ProbeAsync(crypto, probeFolder, backend, TimeSpan.FromSeconds(seconds));
            }
            case "enroll": break;
            default: Console.Error.WriteLine(Usage); return 2;
        }
        string? owner = null, tracker = null, outDir = null;
        ulong seq = (ulong)DateTimeOffset.UtcNow.ToUnixTimeSeconds();   // newer than any earlier registry unless given
        var members = new List<(byte[], string, SwarmRole)>();
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--owner": owner = args[++i]; break;
                case "--tracker": tracker = args[++i]; break;
                case "--out": outDir = args[++i]; break;
                case "--seq": seq = ulong.Parse(args[++i]); break;
                default:
                    var eq = args[i].IndexOf('=');
                    if (eq <= 0) { Console.Error.WriteLine($"not <label>=<device.pub hex>: {args[i]}"); return 2; }
                    members.Add((Convert.FromHexString(args[i][(eq + 1)..]), args[i][..eq], SwarmRole.Coordinator));
                    break;
            }
        }
        if (owner is null || tracker is null || outDir is null || members.Count == 0) { Console.Error.WriteLine(Usage); return 2; }
        await HiveOwnerKeys.EnrollAsync(crypto, owner, tracker, seq, members, outDir);
        Console.WriteLine($"registry {seq} enrolling {members.Count} device(s) written to {outDir}: copy root.pub, hive.id, registry.bin and tracker.txt into each member's hive folder");
        return 0;
    }
}
