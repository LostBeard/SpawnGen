using SpawnDev.Hive.Membership;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.Swarm.Identity;
using SpawnGen.Hive;

namespace SpawnGen.Studio.Run;

/// <summary>
/// This browser's hive membership, held by the leader tab (<see cref="HiveTabLeadership"/>): it joins a hive with an invite from the owner device
/// (the desktop app's "Add a device"), then serves the hive's slices on this page's WebGPU engine, in turn with the page's own prompts, and
/// sends its own prompts' samplers where they finish first (HiveOffload).
/// The device key is a NON-extractable WebCrypto key kept in IndexedDB, never exported (SwarmKey.LoadOrCreateAsync, Swarm 0.2.10 over
/// SpawnJS.Cryptography 2.2.0): every leader tab of this origin is the same device. The rest of the membership is public and signed (the
/// hive's root key and id, the owner-signed registry, the tracker) and is kept in localStorage; a leader tab resumes it at once.
/// </summary>
public sealed class BrowserHive : IAsyncDisposable
{
    /// <summary>The name the device key is kept under in this origin's key store.</summary>
    public const string DeviceKeyName = "spawngen-device";
    const string MembershipKey = "spawngen-hive-membership";

    readonly SpawnJSRuntime _js;
    readonly BrowserEngine _engine;
    readonly HiveTabLeadership _leadership;
    readonly SemaphoreSlim _gate = new(1, 1);
    HiveSliceMember? _member;

    public BrowserHive(SpawnJSRuntime js, BrowserEngine engine, HiveTabLeadership leadership)
    {
        _js = js; _engine = engine; _leadership = leadership;
        leadership.Changed += () => { if (leadership.IsLeader) _ = ResumeAsync(); };
        leadership.Releasing += StopAsync;
        if (leadership.IsLeader) _ = ResumeAsync();
    }

    /// <summary>The running membership, or null.</summary>
    public HiveSliceMember? Member => _member;

    /// <summary>This device's backend as the hive sees it ("WebGPU/...").</summary>
    public string? Backend { get; private set; }

    /// <summary>Raised when the membership starts or stops (the panel re-renders).</summary>
    public event Action? Changed;

    /// <summary>True when this origin keeps a membership (this tab may not be the one running it).</summary>
    public bool HasMembership => Stored() is not null;

    /// <summary>
    /// Joins the hive the invite (hex, as the owner shows it) is for: shows the 6-digit code to compare with the owner device, then keeps the
    /// membership and starts serving. Only the leader tab joins. Returns null on success, else why not.
    /// </summary>
    public async Task<string?> JoinAsync(string inviteHex, string label, Action<string> showCode)
    {
        if (!_leadership.IsLeader) return "Another tab of SpawnGen holds this browser's hive membership; join there.";
        if (_member is not null) return "This browser is already in a hive.";
        byte[] invite;
        try { invite = Convert.FromHexString(inviteHex.Trim()); }
        catch (FormatException) { return "That is not an invite (copy it from the owner device's Hive panel)."; }
        var crypto = new BrowserWASMCrypto(_js);
        var key = await SwarmKey.LoadOrCreateAsync(crypto, DeviceKeyName);
        Console.WriteLine("[hive] pairing with the owner device");
        var (result, membership) = await HivePairing.JoinAsync(crypto, key, invite, label, showCode);
        Console.WriteLine($"[hive] pairing: {result.Outcome}");
        if (membership is null) return $"Not joined: {result.Outcome} ({result.Detail})";
        Keep(membership.RootPublicKey, membership.HiveId, membership.Registry, membership.TrackerUrl);
        await StartAsync(crypto, membership);
        return null;
    }

    /// <summary>The leader tab: starts the kept membership, if any (after a reload, or when this tab takes over).</summary>
    async Task ResumeAsync()
    {
        if (_member is not null || Stored() is not { } kept) return;
        try
        {
            var crypto = new BrowserWASMCrypto(_js);
            var key = await SwarmKey.LoadAsync(crypto, DeviceKeyName);
            if (key is null) { Console.WriteLine("[hive] a membership is kept but this origin's device key is gone: join again"); return; }
            await StartAsync(crypto, new HiveMembership(key, kept.Root, kept.Hive, kept.Registry, kept.Tracker));
        }
        catch (Exception ex) { Console.WriteLine("[hive] resuming the membership: " + ex.Message); }
    }

    async Task StartAsync(IPortableCrypto crypto, HiveMembership membership)
    {
        await _gate.WaitAsync();
        try
        {
            if (_member is not null || !_leadership.IsLeader) return;
            var runtime = await _engine.GetAsync();
            Backend = SliceBackend.Of(runtime.Accelerator);
            long budget = runtime.ModelMemoryBytes ?? (runtime.Accelerator.MemorySize > 0 ? runtime.Accelerator.MemorySize : 4L << 30);
            var peer = new SlicePeer((graph, options, observer, ct) => _engine.Queue.RunAsync(graph, options, observer, ct), Backend, runtime);
            var host = new SpawnGenSkillHost(peer, budget, () => Task.FromResult<IReadOnlyList<string>>([]), runtime);
            Console.WriteLine($"[hive] joining the hive as {Backend}");
            // a newer registry (the owner paired another device) is kept for the next start
            _member = await HiveSliceMember.StartAsync(crypto, membership, peer, host,
                keepRegistry: registry => { if (Stored() is { } k) Keep(k.Root, k.Hive, registry, k.Tracker); return Task.CompletedTask; });
            // this page's own prompts: a sampler another member finishes sooner goes there (the offload policy)
            _engine.Queue.PlanRemote = HiveOffload.For(_member, peer, _engine.Registry, _engine, runtime).PlanForQueueAsync;
            Console.WriteLine("[hive] joined");
        }
        finally { _gate.Release(); }
        Changed?.Invoke();
    }

    /// <summary>Stops the running membership (the tab hands over, or leaves); what is kept stays.</summary>
    public async Task StopAsync()
    {
        await _gate.WaitAsync();
        try
        {
            if (_member is null) return;
            _engine.Queue.PlanRemote = null;
            await _member.DisposeAsync();
            _member = null;
            Console.WriteLine("[hive] stopped in this tab");
        }
        finally { _gate.Release(); }
        Changed?.Invoke();
    }

    /// <summary>"Leave the hive": stops and forgets the membership (the device key stays: joining again is the same device).</summary>
    public async Task LeaveAsync()
    {
        await StopAsync();
        try { using var storage = _js.Get<Storage>("localStorage"); storage.RemoveItem(MembershipKey); }
        catch (Exception ex) { Console.WriteLine("[hive] forgetting the membership: " + ex.Message); }
        Changed?.Invoke();
    }

    sealed record Kept(byte[] Root, byte[] Hive, byte[] Registry, string Tracker);

    void Keep(byte[] root, byte[] hive, byte[] registry, string tracker)
    {
        var json = System.Text.Json.JsonSerializer.Serialize(new Dictionary<string, string>
        {
            ["root"] = Convert.ToBase64String(root), ["hive"] = Convert.ToBase64String(hive),
            ["registry"] = Convert.ToBase64String(registry), ["tracker"] = tracker,
        });
        try { using var storage = _js.Get<Storage>("localStorage"); storage.SetItem(MembershipKey, json); }
        catch (Exception ex) { Console.WriteLine("[hive] keeping the membership: " + ex.Message); }
    }

    Kept? Stored()
    {
        try
        {
            using var storage = _js.Get<Storage>("localStorage");
            if (storage.GetItem(MembershipKey) is not { Length: > 0 } json) return null;
            var d = System.Text.Json.JsonSerializer.Deserialize<Dictionary<string, string>>(json)!;
            return new Kept(Convert.FromBase64String(d["root"]), Convert.FromBase64String(d["hive"]), Convert.FromBase64String(d["registry"]), d["tracker"]);
        }
        catch (Exception) { return null; }
    }

    public async ValueTask DisposeAsync()
    {
        if (_member is not null) await _member.DisposeAsync();
    }
}
