using SpawnDev.Hive.Membership;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.Swarm.Identity;
using SpawnDev.Swarm.Registry;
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
    /// <summary>The name the hive owner's root key is kept under, when this browser created the hive.</summary>
    public const string OwnerKeyName = "spawngen-hive-owner";
    const string MembershipKey = "spawngen-hive-membership";
    const string NoticesKey = "spawngen-hive-notices";

    readonly SpawnJSRuntime _js;
    readonly BrowserEngine _engine;
    readonly HiveTabLeadership _leadership;
    readonly SemaphoreSlim _gate = new(1, 1);
    HiveSliceMember? _member;
    byte[]? _devicePub, _ownerPub;

    public BrowserHive(SpawnJSRuntime js, BrowserEngine engine, HiveTabLeadership leadership)
    {
        _js = js; _engine = engine; _leadership = leadership;
        // diagnostics: ?hiverelay=1 connects through the relay only (pairing and sessions), to prove the TURN path
        try { HiveDefaults.RelayOnly = (_js.Get<string>("location.search") ?? "").Contains("hiverelay=1"); } catch (Exception) { }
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
    /// True when this browser is the hive's CURRENT root (it created the hive, or took it over as a co-owner): it signs the registry, adds and
    /// removes devices. Follows the pin, so it moves with a takeover.
    /// </summary>
    public bool IsOwner => _member?.Member.PinnedRoot is { } pin && (Same(pin, _ownerPub) || Same(pin, _devicePub));

    /// <summary>True when this browser is a co-owner (listed in the registry's owners) but not the root: it can take over if the owner is lost.</summary>
    public bool IsCoOwner => !IsOwner && _devicePub is not null && _member?.Member.Registry is { } r && r.IsActiveOwner(_devicePub);

    /// <summary>The hive's devices (label, key hex, owner?) from the current registry.</summary>
    public IReadOnlyList<(string Label, string Key, bool Owner, bool Me)> Devices =>
        _member?.Member.Registry is not { } r ? [] :
        [.. r.Members.Where(m => !r.IsRevoked(m.DevicePublicKey)).Select(m => (m.Label, Hex(m.DevicePublicKey), r.IsActiveOwner(m.DevicePublicKey), Same(m.DevicePublicKey, _devicePub)))];

    /// <summary>How many active owners the hive has (the root's key counts once even if it is not a device).</summary>
    public int OwnerCount => _member?.Member.Registry is { } r ? r.Owners.Count(o => !r.IsRevoked(o.OwnerPublicKey)) : 0;

    /// <summary>The unresolved owner-takeover conflict (two valid takeovers reached this device), or null.</summary>
    public RotationConflict? Conflict => _member?.Member.Conflict;

    /// <summary>Owner changes seen on this device (newest first): takeovers, resolved conflicts, owners removed.</summary>
    public IReadOnlyList<string> Notices => StoredNotices();

    static bool Same(byte[]? a, byte[]? b) => a is not null && b is not null && a.AsSpan().SequenceEqual(b);
    static string Hex(byte[] key) => Convert.ToHexString(key).ToLowerInvariant();

    /// <summary>
    /// The tracker a hive created here names (its invites carry it): hub.spawndev.com, or the page's <c>?hivetracker=</c> (a self-hosted
    /// tracker, or a test's).
    /// </summary>
    public string TrackerUrl
    {
        get
        {
            try
            {
                var search = _js.Get<string>("location.search") ?? "";
                var q = System.Web.HttpUtility.ParseQueryString(search);
                if (q["hivetracker"] is { Length: > 0 } t) return t;
            }
            catch (Exception) { }
            return HiveDefaults.TrackerUrl;
        }
    }

    /// <summary>
    /// "Create a hive": this browser becomes the owner (a root key in IndexedDB, never exported, signs the hive's registry) and the hive's first
    /// member. Only the leader tab, and only when not in a hive. Returns null on success, else why not.
    /// </summary>
    public async Task<string?> CreateAsync(string label)
    {
        if (!_leadership.IsLeader) return "Another tab of SpawnGen holds this browser's hive membership; create it there.";
        if (_member is not null || HasMembership) return "This browser is already in a hive.";
        WasRemoved = false;
        var crypto = new BrowserWASMCrypto(_js);
        var root = await SwarmKey.LoadOrCreateAsync(crypto, OwnerKeyName);
        var device = await SwarmKey.LoadOrCreateAsync(crypto, DeviceKeyName);
        var tracker = TrackerUrl;
        var (hive, registry, membership) = await HiveCreation.CreateAsync(crypto, root, device, label, tracker);
        Keep(membership.RootPublicKey, hive, registry, tracker);
        Console.WriteLine("[hive] created a hive; this browser is its owner and first member");
        await StartAsync(crypto, membership);
        return null;
    }

    /// <summary>An "Add a device" in progress (this browser is the owner): the invite, then the device's code to compare, then the result.</summary>
    public sealed class Pairing
    {
        public required string Invite { get; init; }
        public string State { get; internal set; } = "waiting";
        public string? Code { get; internal set; }
        public string? Label { get; internal set; }
        public string? Detail { get; internal set; }
        internal TaskCompletionSource<bool>? Answer;
    }

    /// <summary>The current or last "Add a device".</summary>
    public Pairing? CurrentPairing { get; private set; }

    /// <summary>
    /// "Add a device" (this browser is the owner): issues an invite (valid <paramref name="minutes"/>) and waits for the device; the panel shows
    /// <see cref="CurrentPairing"/>. On success the owner keeps the new registry and this browser's member takes it at once.
    /// </summary>
    public async Task<string?> AddDeviceAsync(double minutes = 5, bool makeOwner = false)
    {
        var crypto = new BrowserWASMCrypto(_js);
        if (await RootKeyAsync(crypto) is not { } root || _member?.Member.Registry is not { } current || Stored() is not { } kept)
            return "This browser is not the hive's owner.";
        var shown = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        Pairing? pairing = null;
        var run = HivePairing.HostAsync(crypto, root, current.HiveId, current.ToWire(), kept.Tracker, TimeSpan.FromMinutes(minutes),
            invite => { shown.TrySetResult(Convert.ToHexString(invite.ToBytes()).ToLowerInvariant()); return Task.CompletedTask; },
            async prompt =>
            {
                var answer = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                pairing!.Code = prompt.ShortCode; pairing.Label = prompt.Label; pairing.Answer = answer; pairing.State = "confirm";
                Changed?.Invoke();
                return await answer.Task;
            }, makeOwner: makeOwner);
        if (await Task.WhenAny(shown.Task, run) != shown.Task) { var (failed, _) = await run; return $"Could not start pairing: {failed.Outcome} {failed.Detail}"; }
        CurrentPairing = pairing = new Pairing { Invite = shown.Task.Result };
        Changed?.Invoke();
        _ = FinishPairingAsync(pairing, run);
        return null;
    }

    async Task FinishPairingAsync(Pairing pairing, Task<(SpawnDev.Swarm.Pairing.PairingResult Result, byte[]? Registry)> run)
    {
        try
        {
            var (result, registry) = await run;
            // the new device as a coordinator (and a co-owner when asked), signed by the pairing host; kept as the membership's registry too
            if (result.Succeeded && registry is not null && _member is not null) await _member.AcceptRegistryAsync(registry);
            pairing.Detail = result.Succeeded ? null : $"{result.Outcome}: {result.Detail}";
            pairing.State = result.Succeeded ? "paired" : "failed";
        }
        catch (Exception e) { pairing.Detail = e.Message; pairing.State = "failed"; }
        Changed?.Invoke();
    }

    /// <summary>The key that signs as the hive's root on this browser (the creator's owner key, or the device key after a takeover), or null.</summary>
    async Task<SwarmKey?> RootKeyAsync(IPortableCrypto crypto)
    {
        if (_member?.Member.PinnedRoot is not { } pin) return null;
        if (Same(pin, _ownerPub)) return await SwarmKey.LoadAsync(crypto, OwnerKeyName);
        if (Same(pin, _devicePub)) return await SwarmKey.LoadAsync(crypto, DeviceKeyName);
        return null;
    }

    /// <summary>"Remove" (the owner): a new registry without the device, its key revoked (also as an owner). Returns null, or why not.</summary>
    public async Task<string?> RemoveDeviceAsync(string keyHex)
    {
        var crypto = new BrowserWASMCrypto(_js);
        if (await RootKeyAsync(crypto) is not { } root || _member?.Member.Registry is not { } r) return "Only the hive's owner can remove devices.";
        var key = Convert.FromHexString(keyHex);
        if (Same(key, _devicePub) || Same(key, root.PublicKey)) return "The owner cannot remove itself.";
        var label = r.Members.FirstOrDefault(m => Same(m.DevicePublicKey, key))?.Label ?? keyHex[..12];
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var next = await SwarmRegistry.CreateSignedAsync(root, r.HiveId, r.Seq + 1, [.. r.Members.Where(m => !Same(m.DevicePublicKey, key))],
            [.. r.Owners.Where(o => !Same(o.OwnerPublicKey, key))], [.. r.Revocations, new SwarmRevocation(key, now, "removed by the owner")]);
        await _member.AcceptRegistryAsync(next.ToWire());
        AddNotice($"{label} removed by this browser");
        return null;
    }

    /// <summary>
    /// "Take over as owner" (a co-owner, when the owner device is lost): rotates the hive's root to this browser's device key (Swarm 0.3.0
    /// takeover), then signs the next registry as root, the old root revoked. Returns null, or why not.
    /// </summary>
    public async Task<string?> TakeOverAsync()
    {
        if (!IsCoOwner || _member is null || _member.Member.Registry is not { } r || _devicePub is null) return "Only a co-owner can take over.";
        var crypto = new BrowserWASMCrypto(_js);
        var device = await SwarmKey.LoadAsync(crypto, DeviceKeyName);
        if (device is null) return "This browser's device key is gone.";
        var oldRoot = _member.Member.PinnedRoot;
        var rotation = await RootRotation.CreateTakeoverAsync(device, r.HiveId, oldRoot, (ulong)DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(), r.Seq);
        var decision = await _member.Member.AcceptRootRotationAsync(rotation.ToWire());
        if (decision != RegistryDecision.Accepted) return $"The takeover was refused ({decision}).";
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var owners = r.Owners.Where(o => !Same(o.OwnerPublicKey, oldRoot)).ToList();
        if (!owners.Any(o => Same(o.OwnerPublicKey, _devicePub))) owners.Add(new SwarmOwner(_devicePub, "owner", now));
        var next = await SwarmRegistry.CreateSignedAsync(device, r.HiveId, r.Seq + 1, r.Members, owners,
            [.. r.Revocations, new SwarmRevocation(oldRoot, now, "owner taken over")]);
        var accepted = await _member.AcceptRegistryAsync(next.ToWire());
        AddNotice($"this browser took over as owner (code {rotation.ComparisonCode})");
        Changed?.Invoke();
        return accepted == RegistryDecision.Accepted ? null : $"Took over, but the first registry was refused ({accepted}).";
    }

    /// <summary>The person chose which takeover is theirs (the one whose code their own device shows).</summary>
    public async Task ResolveConflictAsync(RootRotation chosen)
    {
        if (_member is null) return;
        await _member.Member.ResolveConflictAsync(chosen);
        Changed?.Invoke();
    }

    /// <summary>The owner's answer: does the new device show the same code?</summary>
    public void ConfirmPairing(bool match)
    {
        if (CurrentPairing is { Answer: { } answer } p) { p.State = "waiting"; answer.TrySetResult(match); Changed?.Invoke(); }
    }

    /// <summary>
    /// Joins the hive the invite (hex, as the owner shows it) is for: shows the 6-digit code to compare with the owner device, then keeps the
    /// membership and starts serving. Only the leader tab joins. Returns null on success, else why not.
    /// </summary>
    public async Task<string?> JoinAsync(string inviteHex, string label, Action<string> showCode, CancellationToken cancellationToken = default)
    {
        if (!_leadership.IsLeader) return "Another tab of SpawnGen holds this browser's hive membership; join there.";
        if (_member is not null) return "This browser is already in a hive.";
        byte[] invite;
        try { invite = Convert.FromHexString(inviteHex.Trim()); }
        catch (FormatException) { return "That is not an invite (copy it from the owner device's Hive panel)."; }
        var crypto = new BrowserWASMCrypto(_js);
        var key = await SwarmKey.LoadOrCreateAsync(crypto, DeviceKeyName);
        WasRemoved = false;
        Console.WriteLine("[hive] pairing with the owner device");
        var (result, membership) = await HivePairing.JoinAsync(crypto, key, invite, label, showCode, cancellationToken);
        Console.WriteLine($"[hive] pairing: {result.Outcome}");
        if (membership is null) return $"Not joined: {result.Outcome} ({result.Detail})";
        Keep(membership.RootPublicKey, membership.HiveId, membership.Registry, membership.TrackerUrl, membership.TrustState);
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
            await StartAsync(crypto, new HiveMembership(key, kept.Root, kept.Hive, kept.Registry, kept.Tracker) { TrustState = kept.Trust });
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
            // a browser cannot tell its GPU memory (SpawnDev.ILGPU's MemorySize on WebGPU is the 2 GB buffer limit): the user's setting, else 4 GB
            long budget = runtime.ModelMemoryBytes ?? runtime.DeviceMemoryBytes ?? 4L << 30;
            var peer = new SlicePeer((graph, options, observer, ct) => _engine.Queue.RunAsync(graph, options, observer, ct), Backend, runtime) { QueueAhead = () => _engine.Queue.Remaining };
            var host = new SpawnGenSkillHost(peer, budget, _engine.CachedContentIdsAsync, runtime);
            Console.WriteLine($"[hive] joining the hive as {Backend}");
            // a newer registry (the owner paired another device) is kept for the next start
            _devicePub = membership.DeviceKey.PublicKey;
            _ownerPub = (await SwarmKey.LoadAsync(crypto, OwnerKeyName))?.PublicKey;
            _member = await HiveSliceMember.StartAsync(crypto, membership, peer, host,
                keepRegistry: registry => { if (Stored() is { } k) Keep(k.Root, k.Hive, registry, k.Tracker, k.Trust); return Task.CompletedTask; },
                keepTrustState: trust => { if (Stored() is { } k) Keep(k.Root, k.Hive, k.Registry, k.Tracker, trust); return Task.CompletedTask; });
            // this page's own prompts: a sampler another member finishes sooner goes there (the offload policy)
            _engine.Queue.PlanRemote = HiveOffload.For(_member, peer, _engine.Registry, _engine, runtime).PlanForQueueAsync;
            // what this browser serves for others shows in its own Hive panel (and the console)
            var served = _member;
            peer.Serving += s => _engine.Queue.Announce(SpawnGen.Runtime.PromptQueue.ServedEvent, ServedEvents.Data(s, served.LabelOf));
            // the panel's "connected to N device(s)" follows the sessions as they open and close
            _member.SessionsChanged += () => Changed?.Invoke();
            _member.HandshakeFailed += r => { if (r.Failure == SpawnDev.Swarm.Handshake.HandshakeFailure.LocalVersionTooOld) Changed?.Invoke(); };
            // the owner removed this device (Swarm 0.3.2 pushes the registry over open sessions): its sessions are closed; forget the membership
            _member.Member.RemovedFromHive += () => _ = OnRemovedAsync();
            // owner changes are shown on every device (Data): a hostile change gets noticed
            _member.Member.RootRotated += rotation => { AddNotice($"the hive's owner changed: a co-owner took over (code {rotation.ComparisonCode})"); Changed?.Invoke(); };
            _member.Member.RotationConflicted += _ => { AddNotice("conflicting takeovers: choose which owner is yours"); Changed?.Invoke(); };
            _member.Member.ConflictResolved += (_, chosen) => { AddNotice($"takeover conflict resolved on this device (code {chosen.ComparisonCode})"); Changed?.Invoke(); };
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

    /// <summary>True once the owner removed this device from its hive (shown until the person joins or creates another).</summary>
    public bool WasRemoved { get; private set; }

    bool _leavingAsOwner;

    async Task OnRemovedAsync()
    {
        if (_leavingAsOwner) return;   // the owner's own "without me" registry: it is leaving on purpose (LeaveAsOwnerAsync)
        Console.WriteLine("[hive] this device was removed from the hive by its owner");
        AddNotice("this device was removed from the hive by its owner");
        WasRemoved = true;
        await LeaveAsync();
    }

    /// <summary>
    /// "Scan a QR code": the camera into <paramref name="video"/>, each frame decoded on the GPU (SpawnDev.ILGPU 5.4.63: the frame goes
    /// video -> texture -> binarize; nothing passes through .NET) until a pairing invite is read; the camera is stopped either way.
    /// Returns the invite's hex text, or null when cancelled.
    /// </summary>
    public async Task<string?> ScanInviteAsync(HTMLVideoElement video, CancellationToken cancellationToken)
    {
        using var navigator = _js.Get<Navigator>("navigator");
        using var devices = navigator.MediaDevices;
        using var stream = await devices.GetUserMedia(new { video = new { facingMode = "environment" }, audio = false })
            ?? throw new InvalidOperationException("The browser gave no camera stream.");
        try
        {
            video.Muted = true;
            video.PlaysInline = true;
            video.SrcObject = stream;
            await video.Play();
            var runtime = await _engine.GetAsync();
            var accelerator = runtime.Accelerator;
            using var copier = SpawnDev.ILGPU.Rendering.ExternalImageCopier.Create(accelerator);   // one staging texture for every frame
            while (!cancellationToken.IsCancellationRequested)
            {
                int w = video.VideoWidth, h = video.VideoHeight;
                if (w > 0 && h > 0
                    && await SpawnDev.ILGPU.QR.QRCode.DecodeBytesAsync(accelerator, video, w, h, copier) is { Length: > 0 } bytes
                    && HiveInvites.IsInvite(bytes))
                    return Convert.ToHexString(bytes).ToLowerInvariant();
                await Task.Delay(150, cancellationToken);
            }
            return null;
        }
        catch (OperationCanceledException) { return null; }
        finally
        {
            using (var tracks = stream.GetTracks())
                foreach (var track in tracks.ToArray()) { track.Stop(); track.Dispose(); }
            video.SrcObject = null;
        }
    }

    /// <summary>The other devices' co-owners (labels), who could take over once this owner leaves.</summary>
    public IReadOnlyList<string> CoOwnerLabels => Devices.Where(d => d.Owner && !d.Me).Select(d => d.Label).ToList();

    /// <summary>
    /// "Leave this hive" for the OWNER (TJ 2026-12-01: an owner could neither leave nor join another hive). With other devices still in it, the
    /// owner first signs a registry without itself (its key revoked), so they drop it within seconds (Swarm's registry push); a co-owner can then
    /// take over, else nobody can add or remove devices any more (the panel warned). Then the membership is forgotten, and the owner key this
    /// browser created the hive with is deleted, so "Create a hive" later makes a NEW hive (a new root, a new hive id). Returns null, or why not.
    /// </summary>
    public async Task<string?> LeaveAsOwnerAsync()
    {
        if (!IsOwner) { await LeaveAsync(); return null; }
        _leavingAsOwner = true;
        try { return await LeaveOwnedHiveAsync(); }
        finally { _leavingAsOwner = false; }
    }

    async Task<string?> LeaveOwnedHiveAsync()
    {
        var crypto = new BrowserWASMCrypto(_js);
        var root = await RootKeyAsync(crypto);
        if (root is not null && _member?.Member.Registry is { } r && _devicePub is { } me && r.Members.Any(m => !Same(m.DevicePublicKey, me)))
        {
            // the registry without this browser reaches the others only over an open session (Swarm's push); just after a reload the
            // sessions are still forming, so wait for one (a while), else the others would keep expecting this browser
            var until = DateTime.UtcNow.AddSeconds(20);
            while (_member.Sessions == 0 && DateTime.UtcNow < until) await Task.Delay(250);
            long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var next = await SwarmRegistry.CreateSignedAsync(root, r.HiveId, r.Seq + 1, [.. r.Members.Where(m => !Same(m.DevicePublicKey, me))],
                [.. r.Owners.Where(o => !Same(o.OwnerPublicKey, me))], [.. r.Revocations, new SwarmRevocation(me, now, "the owner left")]);
            var decision = await _member.AcceptRegistryAsync(next.ToWire());
            Console.WriteLine($"[hive] leaving as owner: {_member.Sessions} session(s), registry {r.Seq} -> {next.Seq}: {decision}");
            if (decision != RegistryDecision.Accepted) return $"Could not leave: the registry without this browser was refused ({decision}).";
            await Task.Delay(3000);   // the push reaches the connected devices (and they re-push) before this browser's sessions close
        }
        bool createdHere = _ownerPub is not null && _member?.Member.PinnedRoot is { } pin && Same(pin, _ownerPub);
        await LeaveAsync();
        if (createdHere)
        {
            await SwarmKey.DeleteAsync(crypto, OwnerKeyName);
            _ownerPub = null;
        }
        AddNotice("this browser left the hive it owned");
        Changed?.Invoke();
        return null;
    }

    /// <summary>"Leave the hive": stops and forgets the membership (the device key stays: joining again is the same device).</summary>
    public async Task LeaveAsync()
    {
        await StopAsync();
        try { using var storage = _js.Get<Storage>("localStorage"); storage.RemoveItem(MembershipKey); }
        catch (Exception ex) { Console.WriteLine("[hive] forgetting the membership: " + ex.Message); }
        Changed?.Invoke();
    }

    void AddNotice(string text)
    {
        var list = StoredNotices().ToList();
        list.Insert(0, $"{DateTime.Now:yyyy-MM-dd HH:mm}: {text}");
        try { using var storage = _js.Get<Storage>("localStorage"); storage.SetItem(NoticesKey, System.Text.Json.JsonSerializer.Serialize(list.Take(20))); }
        catch (Exception ex) { Console.WriteLine("[hive] keeping a notice: " + ex.Message); }
    }

    List<string> StoredNotices()
    {
        try
        {
            using var storage = _js.Get<Storage>("localStorage");
            return storage.GetItem(NoticesKey) is { Length: > 0 } json ? System.Text.Json.JsonSerializer.Deserialize<List<string>>(json) ?? [] : [];
        }
        catch (Exception) { return []; }
    }

    sealed record Kept(byte[] Root, byte[] Hive, byte[] Registry, string Tracker, byte[]? Trust);

    void Keep(byte[] root, byte[] hive, byte[] registry, string tracker, byte[]? trust = null)
    {
        var d = new Dictionary<string, string>
        {
            ["root"] = Convert.ToBase64String(root), ["hive"] = Convert.ToBase64String(hive),
            ["registry"] = Convert.ToBase64String(registry), ["tracker"] = tracker,
        };
        if (trust is not null) d["trust"] = Convert.ToBase64String(trust);
        var json = System.Text.Json.JsonSerializer.Serialize(d);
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
            return new Kept(Convert.FromBase64String(d["root"]), Convert.FromBase64String(d["hive"]), Convert.FromBase64String(d["registry"]), d["tracker"],
                d.TryGetValue("trust", out var t) ? Convert.FromBase64String(t) : null);
        }
        catch (Exception) { return null; }
    }

    public async ValueTask DisposeAsync()
    {
        if (_member is not null) await _member.DisposeAsync();
    }
}
