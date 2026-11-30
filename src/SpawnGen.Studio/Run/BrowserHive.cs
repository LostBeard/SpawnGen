using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Identity;
using SpawnGen.Hive;

namespace SpawnGen.Studio.Run;

/// <summary>
/// This browser's hive membership, held by the leader tab (<see cref="HiveLeadership"/>): it joins a hive with an invite from the owner device
/// (the desktop app's "Add a device"), then serves the hive's slices on this page's WebGPU engine, in turn with the page's own prompts.
/// The device key is a NON-extractable WebCrypto key; it is kept for this session only until the browser key store lands (SwarmKey.FromKeyAsync
/// and SpawnJS.Cryptography's IndexedDB store: PLAN-Swarm 2c), so a reload means pairing again.
/// </summary>
public sealed class BrowserHive(SpawnJSRuntime js, BrowserEngine engine, HiveLeadership leadership) : IAsyncDisposable
{
    HiveMember? _member;

    /// <summary>The running membership, or null.</summary>
    public HiveMember? Member => _member;

    /// <summary>This device's backend as the hive sees it ("WebGPU/...").</summary>
    public string? Backend { get; private set; }

    /// <summary>
    /// Joins the hive the invite (hex, as the owner shows it) is for: shows the 6-digit code to compare with the owner device, then starts
    /// serving. Only the leader tab joins. Returns null on success, else why not.
    /// </summary>
    public async Task<string?> JoinAsync(string inviteHex, string label, Action<string> showCode)
    {
        if (!leadership.IsLeader) return "Another tab of SpawnGen holds this browser's hive membership; join there.";
        if (_member is not null) return "This browser is already in a hive.";
        byte[] invite;
        try { invite = Convert.FromHexString(inviteHex.Trim()); }
        catch (FormatException) { return "That is not an invite (copy it from the owner device's Hive panel)."; }
        var crypto = new BrowserWASMCrypto(js);
        var key = await SwarmKey.GenerateAsync(crypto, extractable: false);
        Console.WriteLine("[hive] pairing with the owner device");
        var (result, membership) = await HivePairing.JoinAsync(crypto, key, invite, label, showCode);
        Console.WriteLine($"[hive] pairing: {result.Outcome}");
        if (membership is null) return $"Not joined: {result.Outcome} ({result.Detail})";
        var runtime = await engine.GetAsync();
        Backend = SliceBackend.Of(runtime.Accelerator);
        long budget = runtime.ModelMemoryBytes ?? (runtime.Accelerator.MemorySize > 0 ? runtime.Accelerator.MemorySize : 4L << 30);
        var peer = new SlicePeer((graph, options, observer, ct) => engine.Queue.RunAsync(graph, options, observer, ct), Backend, runtime);
        var host = new SpawnGenSkillHost(peer, budget, () => Task.FromResult<IReadOnlyList<string>>([]), runtime);
        Console.WriteLine($"[hive] joining the hive as {Backend}");
        _member = await HiveMember.StartAsync(crypto, membership, peer, host);
        // this page's own prompts: a sampler another member finishes sooner goes there (the offload policy)
        engine.Queue.PlanRemote = HiveOffload.For(_member, peer, engine.Registry, engine, runtime).PlanForQueueAsync;
        Console.WriteLine("[hive] joined");
        return null;
    }

    public async ValueTask DisposeAsync()
    {
        if (_member is not null) await _member.DisposeAsync();
    }
}
