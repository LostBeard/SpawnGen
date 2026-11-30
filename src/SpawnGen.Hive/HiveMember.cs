using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using SpawnDev.Hive;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Coordination;
using SpawnDev.Swarm.Identity;
using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;

namespace SpawnGen.Hive;

/// <summary>
/// What a device needs to be a hive member, wherever it is kept: its key, the hive's pinned root and id, the owner-signed registry and the
/// tracker. A folder keeps it on the desktop (<see cref="HiveIdentity"/>); the browser keeps it in IndexedDB.
/// </summary>
public sealed record HiveMembership(SwarmKey DeviceKey, byte[] RootPublicKey, byte[] HiveId, byte[] Registry, string TrackerUrl)
{
    /// <summary>A verifier pinned to the hive's root, holding its registry (refused when the registry does not verify).</summary>
    public async Task<RegistryVerifier> VerifierAsync(IPortableCrypto crypto)
    {
        var v = new RegistryVerifier(crypto, HiveId, RootPublicKey);
        var decision = await v.AcceptAsync(Registry);
        if (decision != RegistryDecision.Accepted) throw new InvalidOperationException($"The hive registry was refused ({decision}).");
        return v;
    }
}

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
        };
    }

    /// <summary>The membership this folder holds.</summary>
    public HiveMembership Membership => new(DeviceKey, RootPublicKey, HiveId, Registry, TrackerUrl);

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
/// A running hive membership: the device meets the others through the tracker (SwarmConnector), joins the coordination (SwarmCoordinator,
/// the measured 6 s lease) and the planner (HiveNode with this device's host, or none for a requester), serves slices (SlicePeer) and can send
/// them (a SliceClient per session, for <see cref="HiveSliceRunner"/>).
/// </summary>
public sealed class HiveMember : IAsyncDisposable
{
    readonly SwarmConnector _connector;
    readonly ConcurrentDictionary<SwarmSession, SliceClient> _clients = new();

    RegistryVerifier _verifier = null!;
    Func<byte[], Task>? _keep;

    HiveMember(SwarmConnector connector, SwarmCoordinator coordinator, HiveNode node)
    {
        _connector = connector;
        Coordinator = coordinator;
        Node = node;
    }

    /// <summary>The coordinator lease every SpawnGen member issues: 6 s, measured by Seven (2 s is only for desktop-only test hives).</summary>
    public static readonly TimeSpan LeaseDuration = TimeSpan.FromSeconds(6);

    public SwarmCoordinator Coordinator { get; }
    public HiveNode Node { get; }

    /// <summary>The device's sessions to other members (the client of each), for <see cref="HiveSliceRunner"/>'s session lookup.</summary>
    public SliceClient? ClientFor(SwarmSession session) => _clients.GetValueOrDefault(session);

    /// <summary>This device's id in the hive (its public key, hex).</summary>
    public string DeviceId { get; private set; } = "";

    /// <summary>How many members this device has a session with now.</summary>
    public int Sessions => _clients.Keys.Count(s => !s.Closed.IsCompleted);

    /// <param name="peer">This device's slice peer (with <paramref name="host"/>), or null for a member that only sends slices.</param>
    public static Task<HiveMember> StartAsync(IPortableCrypto crypto, HiveIdentity identity, SlicePeer? peer, SpawnGenSkillHost? host,
        HiveNodeOptions? nodeOptions = null) =>
        StartAsync(crypto, identity.Membership, peer, host, nodeOptions, registry => File.WriteAllBytesAsync(Path.Combine(identity.Folder, "registry.bin"), registry));

    /// <param name="keepRegistry">Where a newer registry this member accepts is kept for its next start (a folder, IndexedDB), or null.</param>
    public static async Task<HiveMember> StartAsync(IPortableCrypto crypto, HiveMembership identity, SlicePeer? peer, SpawnGenSkillHost? host,
        HiveNodeOptions? nodeOptions = null, Func<byte[], Task>? keepRegistry = null)
    {
        var verifier = await identity.VerifierAsync(crypto);
        // the measured 6 s lease (Swarm 0.2.9 makes it SwarmCoordinator.DefaultLeaseDuration); every member of a hive uses the same
        var coordinator = new SwarmCoordinator(crypto, identity.DeviceKey, verifier, LeaseDuration);
        var node = nodeOptions is null ? new HiveNode(coordinator, identity.DeviceKey.PublicKey, host) : new HiveNode(coordinator, identity.DeviceKey.PublicKey, host, nodeOptions);
        HiveMember? member = null;
        var connector = new SwarmConnector(crypto, identity.DeviceKey, verifier, identity.TrackerUrl)
        {
            OnSession = session =>
            {
                coordinator.Attach(session);
                node.Attach(session);
                peer?.Attach(session);
                var client = new SliceClient(session);
                session.Start();
                member!._clients[session] = client;
                _ = session.Closed.ContinueWith(closed => member._clients.TryRemove(session, out var _), TaskScheduler.Default);
                return Task.CompletedTask;
            },
        };
        member = new HiveMember(connector, coordinator, node) { _verifier = verifier, _keep = keepRegistry, DeviceId = Convert.ToHexString(identity.DeviceKey.PublicKey).ToLowerInvariant() };
        coordinator.Start();
        node.Start();
        await connector.StartAsync();
        return member;
    }

    /// <summary>
    /// A newer registry (the owner just paired a device): accepted into the running membership (members then learn it from each other) and
    /// kept in this device's folder for its next start. Refused when it does not verify or is not newer.
    /// </summary>
    public async Task<RegistryDecision> AcceptRegistryAsync(byte[] registry)
    {
        var decision = await _verifier.AcceptAsync(registry);
        if (decision == RegistryDecision.Accepted && _keep is not null) await _keep(registry);
        return decision;
    }

    public async ValueTask DisposeAsync()
    {
        Node.Dispose();
        Coordinator.Dispose();
        await _connector.DisposeAsync();
    }
}
