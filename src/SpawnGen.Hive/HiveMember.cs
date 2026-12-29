using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using SpawnDev.Hive;
using SpawnDev.Hive.Membership;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Coordination;
using SpawnDev.Swarm.Identity;
using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;

namespace SpawnGen.Hive;

/// <summary>
/// A device's hive membership as files in one folder (Swarm persists nothing itself; PLAN-Hive "Apps joining a hive"):
/// <list type="bullet">
/// <item><c>device.key</c> (PKCS#8, readable by this user only) and <c>device.pub</c>: the device's own key, created on first use, kept across
/// restarts so the registry need not change.</item>
/// <item><c>root.pub</c>, <c>hive.id</c>, <c>registry.bin</c>: the hive this device was enrolled in (pinned root, its id, the owner-signed
/// registry wire bytes); written by the owner's tooling (<see cref="HiveOwner"/>) or, later, by pairing.</item>
/// <item><c>tracker.txt</c>: the self-hosted tracker the members meet through.</item>
/// </list>
/// </summary>
public sealed class HiveIdentity
{
    public required string Folder { get; init; }
    public required SwarmKey DeviceKey { get; init; }
    public required byte[] RootPublicKey { get; init; }
    public required byte[] HiveId { get; init; }
    public required byte[] Registry { get; init; }
    public required string TrackerUrl { get; init; }

    /// <summary>
    /// The device's kept trust state (trust.bin: the pin, root rotations from owner takeovers, conflicts), or null before the first start on
    /// Hive 0.3.0. Restoring from it lets the pin follow a takeover across restarts.
    /// </summary>
    public byte[]? TrustState { get; init; }

    /// <summary>The device key of <paramref name="folder"/>: loaded, or created (and saved) on first use.</summary>
    public static async Task<SwarmKey> DeviceKeyAsync(IPortableCrypto crypto, string folder)
    {
        Directory.CreateDirectory(folder);
        string keyFile = Path.Combine(folder, "device.key"), pubFile = Path.Combine(folder, "device.pub");
        if (File.Exists(keyFile) && File.Exists(pubFile))
            return await SwarmKey.FromPrivateKeyAsync(crypto, await File.ReadAllBytesAsync(keyFile), await File.ReadAllBytesAsync(pubFile), extractable: true);
        var key = await SwarmKey.GenerateAsync(crypto, extractable: true);
        await HiveFiles.WritePrivateAsync(keyFile, await key.ExportPrivateKeyAsync());
        await File.WriteAllBytesAsync(pubFile, key.PublicKey);
        return key;
    }

    /// <summary>
    /// The membership in <paramref name="folder"/>. Throws, naming what is missing, when the device has not been enrolled yet (its public key,
    /// <c>device.pub</c>, is what the owner enrols).
    /// </summary>
    public static async Task<HiveIdentity> LoadAsync(IPortableCrypto crypto, string folder)
    {
        var key = await DeviceKeyAsync(crypto, folder);
        var missing = new[] { "root.pub", "hive.id", "registry.bin", "tracker.txt" }.Where(f => !File.Exists(Path.Combine(folder, f))).ToList();
        if (missing.Count > 0)
            throw new InvalidOperationException($"This device is not enrolled in a hive yet ({string.Join(", ", missing)} missing in {folder}). " +
                $"Its key to enrol is {Convert.ToHexString(key.PublicKey).ToLowerInvariant()} (device.pub).");
        return new HiveIdentity
        {
            Folder = folder,
            DeviceKey = key,
            RootPublicKey = await File.ReadAllBytesAsync(Path.Combine(folder, "root.pub")),
            HiveId = await File.ReadAllBytesAsync(Path.Combine(folder, "hive.id")),
            Registry = await File.ReadAllBytesAsync(Path.Combine(folder, "registry.bin")),
            TrackerUrl = (await File.ReadAllTextAsync(Path.Combine(folder, "tracker.txt"))).Trim(),
            TrustState = File.Exists(Path.Combine(folder, "trust.bin")) ? await File.ReadAllBytesAsync(Path.Combine(folder, "trust.bin")) : null,
        };
    }

    /// <summary>The membership this folder holds.</summary>
    public HiveMembership Membership => new(DeviceKey, RootPublicKey, HiveId, Registry, TrackerUrl) { TrustState = TrustState };

    /// <summary>A verifier pinned to the hive's root, holding its registry (refused when the registry does not verify).</summary>
    public Task<RegistryVerifier> VerifierAsync(IPortableCrypto crypto) => Membership.VerifierAsync(crypto);
}

/// <summary>
/// The owner device's side of a hive, until pairing ships in the apps: the root key (<c>root.key</c>, readable by this user only) and the
/// registry it signs. The SpawnGen desktop app is the natural owner (PLAN-Hive).
/// </summary>
public static class HiveOwner
{
    /// <summary>The owner folder keeps the hive's latest registry (pairing signs the next one from it), its id and its tracker.</summary>
    internal static async Task KeepAsync(string ownerFolder, byte[] hive, byte[] registry, string trackerUrl)
    {
        await File.WriteAllBytesAsync(Path.Combine(ownerFolder, "hive.id"), hive);
        await File.WriteAllBytesAsync(Path.Combine(ownerFolder, "registry.bin"), registry);
        await File.WriteAllTextAsync(Path.Combine(ownerFolder, "tracker.txt"), trackerUrl);
    }

    /// <summary>The owner's root key in <paramref name="ownerFolder"/>: loaded, or created on first use.</summary>
    public static async Task<SwarmKey> RootKeyAsync(IPortableCrypto crypto, string ownerFolder)
    {
        Directory.CreateDirectory(ownerFolder);
        string keyFile = Path.Combine(ownerFolder, "root.key"), pubFile = Path.Combine(ownerFolder, "root.pub");
        if (File.Exists(keyFile) && File.Exists(pubFile))
            return await SwarmKey.FromPrivateKeyAsync(crypto, await File.ReadAllBytesAsync(keyFile), await File.ReadAllBytesAsync(pubFile), extractable: true);
        var root = await SwarmKey.GenerateAsync(crypto, extractable: true);
        await HiveFiles.WritePrivateAsync(keyFile, await root.ExportPrivateKeyAsync());
        await File.WriteAllBytesAsync(pubFile, root.PublicKey);
        return root;
    }

    /// <summary>
    /// Signs a registry (sequence <paramref name="sequence"/>, higher than any before) enrolling <paramref name="members"/> and writes the
    /// membership files into each member's folder: root.pub, hive.id, registry.bin and tracker.txt.
    /// </summary>
    public static async Task EnrollAsync(IPortableCrypto crypto, string ownerFolder, string trackerUrl, ulong sequence,
        IReadOnlyList<(string Folder, string Label, SwarmRole Role)> members)
    {
        var root = await RootKeyAsync(crypto, ownerFolder);
        var hive = await SwarmKey.HiveIdAsync(crypto, root.PublicKey);
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var entries = new List<SwarmMember>();
        foreach (var (folder, label, role) in members)
            entries.Add(new SwarmMember((await HiveIdentity.DeviceKeyAsync(crypto, folder)).PublicKey, role, 10, label, now));
        var registry = await SwarmRegistry.CreateSignedAsync(root, hive, sequence, [.. entries], [new SwarmOwner(root.PublicKey, "owner", now)], []);
        await KeepAsync(ownerFolder, hive, registry.ToWire(), trackerUrl);
        foreach (var (folder, _, _) in members)
        {
            await File.WriteAllBytesAsync(Path.Combine(folder, "root.pub"), root.PublicKey);
            await File.WriteAllBytesAsync(Path.Combine(folder, "hive.id"), hive);
            await File.WriteAllBytesAsync(Path.Combine(folder, "registry.bin"), registry.ToWire());
            await File.WriteAllTextAsync(Path.Combine(folder, "tracker.txt"), trackerUrl);
        }
    }
}

/// <summary>
/// A new hive, wherever its owner keeps things (the browser: the root key in IndexedDB, the rest in localStorage): the owner's root key signs
/// the first registry, which enrols this device as the first member (a coordinator).
/// </summary>
public static class HiveCreation
{
    /// <summary>The hive's id, its first registry, and the membership this device starts with.</summary>
    public static async Task<(byte[] HiveId, byte[] Registry, HiveMembership Membership)> CreateAsync(IPortableCrypto crypto, SwarmKey root, SwarmKey device,
        string label, string trackerUrl)
    {
        var hive = await SwarmKey.HiveIdAsync(crypto, root.PublicKey);
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var registry = (await SwarmRegistry.CreateSignedAsync(root, hive, 1, [new SwarmMember(device.PublicKey, SwarmRole.Coordinator, 10, label, now)],
            [new SwarmOwner(root.PublicKey, "owner", now)], [])).ToWire();
        return (hive, registry, new HiveMembership(device, root.PublicKey, hive, registry, trackerUrl));
    }
}

public static partial class HiveOwnerKeys
{
    /// <summary>
    /// Signs a registry enrolling devices by their public keys (their device.pub, from other machines) and writes the membership files a
    /// member needs into <paramref name="outFolder"/> (root.pub, hive.id, registry.bin, tracker.txt), to copy into each member's folder.
    /// </summary>
    public static async Task EnrollAsync(IPortableCrypto crypto, string ownerFolder, string trackerUrl, ulong sequence,
        IReadOnlyList<(byte[] DevicePublicKey, string Label, SwarmRole Role)> members, string outFolder)
    {
        var root = await HiveOwner.RootKeyAsync(crypto, ownerFolder);
        var hive = await SwarmKey.HiveIdAsync(crypto, root.PublicKey);
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var registry = await SwarmRegistry.CreateSignedAsync(root, hive, sequence,
            [.. members.Select(m => new SwarmMember(m.DevicePublicKey, m.Role, 10, m.Label, now))], [new SwarmOwner(root.PublicKey, "owner", now)], []);
        Directory.CreateDirectory(outFolder);
        await HiveOwner.KeepAsync(ownerFolder, hive, registry.ToWire(), trackerUrl);
        await File.WriteAllBytesAsync(Path.Combine(outFolder, "root.pub"), root.PublicKey);
        await File.WriteAllBytesAsync(Path.Combine(outFolder, "hive.id"), hive);
        await File.WriteAllBytesAsync(Path.Combine(outFolder, "registry.bin"), registry.ToWire());
        await File.WriteAllTextAsync(Path.Combine(outFolder, "tracker.txt"), trackerUrl);
    }
}

static class HiveFiles
{
    /// <summary>Writes a private key file readable by this user only (POSIX mode 600; on Windows the file's ACL grants only the current user).</summary>
    public static async Task WritePrivateAsync(string path, byte[] bytes)
    {
        await File.WriteAllBytesAsync(path, bytes);
        if (!OperatingSystem.IsWindows()) { File.SetUnixFileMode(path, UnixFileMode.UserRead | UnixFileMode.UserWrite); return; }
        var info = new FileInfo(path);
        var acl = new System.Security.AccessControl.FileSecurity();
        acl.SetAccessRuleProtection(isProtected: true, preserveInheritance: false);
        var me = System.Security.Principal.WindowsIdentity.GetCurrent().User!;
        acl.AddAccessRule(new System.Security.AccessControl.FileSystemAccessRule(me, System.Security.AccessControl.FileSystemRights.FullControl,
            System.Security.AccessControl.AccessControlType.Allow));
        info.SetAccessControl(acl);
    }
}

/// <summary>
/// A SpawnGen hive member: SpawnDev.Hive's <see cref="HiveMember"/> (membership, coordinator, node, registry kept from either path) plus
/// SpawnGen's slices on every session: this device's <see cref="SlicePeer"/> serves them, a <see cref="SliceClient"/> per session sends them
/// (<see cref="HiveSliceRunner"/> finds it with <see cref="ClientFor"/>).
/// </summary>
public sealed class HiveSliceMember : IAsyncDisposable
{
    readonly ConcurrentDictionary<SwarmSession, SliceClient> _clients = new();
    HiveMember _member = null!;

    HiveSliceMember() { }

    /// <summary>The library's member underneath.</summary>
    public HiveMember Member => _member;
    public SwarmCoordinator Coordinator => _member.Coordinator;
    public HiveNode Node => _member.Node;

    /// <summary>This device's id in the hive (its public key, hex).</summary>
    public string DeviceId => _member.DeviceId;

    /// <summary>How many members this device has an open session with now.</summary>
    public int Sessions => _member.Sessions;

    /// <summary>
    /// A session opened or closed (<see cref="Sessions"/> already counts it): SpawnDev.Hive 0.3.6's HiveMember.SessionsChanged (Seven, asked
    /// 2026-12-07). A UI showing the count redraws on it: TJ saw an open Hive panel say "connected to 0 device(s)" on one device and 1 on the
    /// other, because nothing told the panel the count changed. Raised on the session's thread.
    /// </summary>
    public event Action? SessionsChanged;

    /// <summary>A device's label in the hive's registry, from its id (hex public key), or null.</summary>
    public string? LabelOf(string deviceId) =>
        _member.Registry?.Members.FirstOrDefault(m => string.Equals(Convert.ToHexString(m.DevicePublicKey), deviceId, StringComparison.OrdinalIgnoreCase))?.Label;

    /// <summary>A newer device refused this one's handshake version (LocalVersionTooOld): this device needs an update.</summary>
    public bool NeedsUpdate { get; private set; }

    /// <summary>A peer's handshake failed (Hive's HandshakeFailed).</summary>
    public event Action<SpawnDev.Swarm.Handshake.SwarmHandshakeResult>? HandshakeFailed;

    /// <summary>The client of a session to another member, for <see cref="HiveSliceRunner"/>'s session lookup.</summary>
    public SliceClient? ClientFor(SwarmSession session) => _clients.GetValueOrDefault(session);

    /// <summary>From a folder (<see cref="HiveIdentity"/>): a newer registry, from pairing or from other members, is kept in that folder.</summary>
    /// <param name="peer">This device's slice peer (with <paramref name="host"/>), or null for a member that only sends slices.</param>
    public static Task<HiveSliceMember> StartAsync(IPortableCrypto crypto, HiveIdentity identity, SlicePeer? peer, SpawnGenSkillHost? host,
        HiveNodeOptions? nodeOptions = null) =>
        StartAsync(crypto, identity.Membership, peer, host, nodeOptions, registry => File.WriteAllBytesAsync(Path.Combine(identity.Folder, "registry.bin"), registry),
            trust => File.WriteAllBytesAsync(Path.Combine(identity.Folder, "trust.bin"), trust));

    /// <param name="keepRegistry">Where a newer registry this member adopts (from pairing or from other members) is kept for its next start, or null.</param>
    public static Task<HiveSliceMember> StartAsync(IPortableCrypto crypto, HiveMembership membership, SlicePeer? peer, SpawnGenSkillHost? host,
        HiveNodeOptions? nodeOptions = null, Func<byte[], Task>? keepRegistry = null, Func<byte[], Task>? keepTrustState = null)
    {
        var self = new HiveSliceMember();
        return self.OpenAsync(crypto, membership, session =>
        {
            peer?.Attach(session);
            self._clients[session] = new SliceClient(session);
            _ = session.Closed.ContinueWith(_ => self._clients.TryRemove(session, out var _), TaskScheduler.Default);
        }, host, nodeOptions, keepRegistry, keepTrustState);
    }

    /// <summary>The same for slices that are handled somewhere else: <paramref name="attach"/> gets every session before it starts. <see cref="ClientFor"/> knows none then.</summary>
    public static Task<HiveSliceMember> StartAsync(IPortableCrypto crypto, HiveMembership membership, Action<SwarmSession> attach, IHiveSkillHost? host,
        HiveNodeOptions? nodeOptions = null, Func<byte[], Task>? keepRegistry = null, Func<byte[], Task>? keepTrustState = null) =>
        new HiveSliceMember().OpenAsync(crypto, membership, attach, host, nodeOptions, keepRegistry, keepTrustState);

    async Task<HiveSliceMember> OpenAsync(IPortableCrypto crypto, HiveMembership membership, Action<SwarmSession> attach, IHiveSkillHost? host,
        HiveNodeOptions? nodeOptions, Func<byte[], Task>? keepRegistry, Func<byte[], Task>? keepTrustState)
    {
        var self = this;
        var options = new HiveMemberOptions
        {
            KeepRegistry = keepRegistry,
            // the pin, takeovers and conflicts, kept so a restart follows an owner takeover (Hive 0.3.0)
            KeepTrustState = keepTrustState,
            RtcConfig = HiveDefaults.RtcConfig(),
            UseTrackerTurn = HiveDefaults.UseTrackerTurn,
            OnTurnWarning = warning => Console.WriteLine($"[hive] TURN: {warning}"),
            Node = nodeOptions,
            // after Swarm and Hive attach, before session.Start(): SpawnGen's slice handlers on every session
            OnSession = session =>
            {
                attach(session);
                _ = LogRouteAsync(session);
            },
        };
        self._member = await HiveMember.StartAsync(crypto, membership, host, options);
        self._member.SessionsChanged += _ => self.SessionsChanged?.Invoke();
        self._member.KeepRegistryFailed += e => Console.WriteLine($"[hive] keeping a newer registry: {e}");
        self._member.HandshakeFailed += r =>
        {
            if (r.Failure == SpawnDev.Swarm.Handshake.HandshakeFailure.LocalVersionTooOld) self.NeedsUpdate = true;
            Console.WriteLine($"[hive] a handshake failed: {r.Failure} {r.Detail}");
            self.HandshakeFailed?.Invoke(r);
        };
        return self;
    }

    /// <summary>
    /// Prints the network route a session took ("[hive] route to 1a2b3c4d5e6f: relayed (srflx - relay, udp), remote 203.0.113.7"), a few
    /// seconds after it starts and twice more later (ICE can switch pairs): how a hive across networks connects (Swarm 0.3.15,
    /// SwarmSession.GetSelectedRouteAsync; drive-hive-bs.js fails a pair that only found itself on one machine or LAN). OnSession runs
    /// before the session starts, so the route is read afterwards.
    /// </summary>
    static async Task LogRouteAsync(SwarmSession session)
    {
        foreach (var wait in new[] { 5, 25, 90 })
        {
            await Task.WhenAny(Task.Delay(TimeSpan.FromSeconds(wait)), session.Closed);
            if (session.Closed.IsCompleted) return;
            await PrintRouteAsync(session);
        }
    }

    static async Task PrintRouteAsync(SwarmSession session)
    {
        try
        {
            var route = await session.GetSelectedRouteAsync();
            var peerKey = session.PeerDevicePublicKey is { } k ? Convert.ToHexStringLower(k.ToArray())[..12] : "?";
            Console.WriteLine($"[hive] route to {peerKey}: {route?.ToString() ?? "no selected pair yet"}"
                + (route is null ? "" : $", local {route.LocalAddress ?? "unknown"}, remote {route.RemoteAddress ?? "unknown"}"));
        }
        catch (Exception e) { Console.WriteLine($"[hive] route: {e.GetType().Name}: {e.Message}"); }
    }

    /// <summary>Prints the route of every open session now (a short-lived member, such as `hive probe`, ends before the timed prints).</summary>
    public async Task LogRoutesAsync()
    {
        foreach (var session in _clients.Keys) await PrintRouteAsync(session);
    }

    /// <summary>A newer registry (the owner just paired a device): adopted by the running membership and kept (see the keep callback).</summary>
    public Task<RegistryDecision> AcceptRegistryAsync(byte[] registry) => _member.AcceptRegistryAsync(registry);

    public ValueTask DisposeAsync() => _member.DisposeAsync();
}
