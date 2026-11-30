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
public sealed class HiveService(ServerOptions options, PromptQueue queue, MlRuntime runtime, DesktopModelSource source, ILogger<HiveService> log) : IHostedService
{
    HiveMember? _member;
    readonly CancellationTokenSource _stop = new();

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        var crypto = new DotNetCrypto();
        HiveIdentity identity;
        try { identity = await HiveIdentity.LoadAsync(crypto, options.HiveFolder!); }
        catch (InvalidOperationException e) { log.LogWarning("[hive] {Message}", e.Message); return; }
        string backend = SliceBackend.Of(runtime.Accelerator);
        long budget = runtime.ModelMemoryBytes ?? runtime.Accelerator.MemorySize;
        var peer = new SlicePeer((graph, opts, observer, ct) => queue.RunAsync(graph, opts, observer, ct), backend, runtime);
        var host = new SpawnGenSkillHost(peer, budget, () => source.KnownContentIdsAsync(_stop.Token), runtime);
        _member = await HiveMember.StartAsync(crypto, identity, peer, host);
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
    public static async Task<int> RunAsync(string[] args)
    {
        if (args.Length == 0 || args[0] != "enroll")
        {
            Console.Error.WriteLine("usage: SpawnGen.Server hive enroll --owner <dir> --tracker <ws://host:port/announce> --out <dir> [--seq <n>] <label>=<device.pub hex> ...");
            return 2;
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
        if (owner is null || tracker is null || outDir is null || members.Count == 0) { Console.Error.WriteLine("--owner, --tracker, --out and at least one member are required"); return 2; }
        await HiveOwnerKeys.EnrollAsync(new DotNetCrypto(), owner, tracker, seq, members, outDir);
        Console.WriteLine($"registry {seq} enrolling {members.Count} device(s) written to {outDir}: copy root.pub, hive.id, registry.bin and tracker.txt into each member's hive folder");
        return 0;
    }
}
