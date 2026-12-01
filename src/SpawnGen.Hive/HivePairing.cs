using SpawnDev.Hive.Membership;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Pairing;
using SpawnDev.Swarm.Registry;

namespace SpawnGen.Hive;

/// <summary>
/// Pairing a device into a hive (Swarm 0.2.9: through the tracker, a 6-digit code compared on both devices) and keeping the result in the
/// SpawnGen folders: the owner's folder gets the new registry; the new device's folder gets the pinned root, the hive id, the registry and
/// the tracker the invite named, so <see cref="HiveIdentity.LoadAsync"/> starts it as a member.
/// </summary>
public static class HivePairing
{
    /// <summary>
    /// The owner side: issues an invite (valid for <paramref name="validFor"/>) for the hive kept in <paramref name="ownerFolder"/>, starts
    /// listening for the device that scans it, hands the invite to <paramref name="show"/> (as a QR code, or its bytes), and asks
    /// <paramref name="confirm"/> to compare the 6-digit codes. On success the owner folder keeps the new registry.
    /// </summary>
    public static async Task<PairingResult> HostAsync(IPortableCrypto crypto, string ownerFolder, TimeSpan validFor, Func<PairingInvite, Task> show,
        Func<PairingPrompt, Task<bool>> confirm, CancellationToken cancellationToken = default)
    {
        var root = await HiveOwner.RootKeyAsync(crypto, ownerFolder);
        var hive = await File.ReadAllBytesAsync(Path.Combine(ownerFolder, "hive.id"), cancellationToken);
        var tracker = (await File.ReadAllTextAsync(Path.Combine(ownerFolder, "tracker.txt"), cancellationToken)).Trim();
        var verifier = new RegistryVerifier(crypto, hive, root.PublicKey);
        var decision = await verifier.AcceptAsync(await File.ReadAllBytesAsync(Path.Combine(ownerFolder, "registry.bin"), cancellationToken));
        if (decision != RegistryDecision.Accepted) throw new InvalidOperationException($"The owner's registry in {ownerFolder} was refused ({decision}).");
        var host = new PairingHost(crypto, root, verifier);
        var invite = host.CreateInvite(validFor, tracker);
        var listening = host.ListenAsync(invite, confirm, HiveDefaults.RtcConfig(), cancellationToken: cancellationToken);   // listening before the invite is shown
        await show(invite);
        var result = await listening;
        if (result.Succeeded) await HiveOwner.KeepAsync(ownerFolder, hive, verifier.Current!.ToWire(), tracker);
        return result;
    }

    /// <summary>
    /// The new device's side: joins with <paramref name="invite"/> (the scanned QR's bytes), shows the 6-digit code with <paramref name="showCode"/>,
    /// and on success writes the membership into <paramref name="folder"/>.
    /// </summary>
    public static async Task<PairingResult> JoinAsync(IPortableCrypto crypto, string folder, byte[] invite, string label, Action<string> showCode,
        CancellationToken cancellationToken = default)
    {
        var (result, membership) = await JoinAsync(crypto, await HiveIdentity.DeviceKeyAsync(crypto, folder), invite, label, showCode, cancellationToken);
        if (membership is null) return result;
        await File.WriteAllBytesAsync(Path.Combine(folder, "root.pub"), membership.RootPublicKey, cancellationToken);
        await File.WriteAllBytesAsync(Path.Combine(folder, "hive.id"), membership.HiveId, cancellationToken);
        await File.WriteAllBytesAsync(Path.Combine(folder, "registry.bin"), membership.Registry, cancellationToken);
        await File.WriteAllTextAsync(Path.Combine(folder, "tracker.txt"), membership.TrackerUrl, cancellationToken);
        return result;
    }

    /// <summary>
    /// The new device's side with a key it already holds (the browser's, kept in IndexedDB): on success the membership to start with
    /// <see cref="HiveSliceMember.StartAsync(IPortableCrypto, HiveMembership, SlicePeer?, SpawnGenSkillHost?, SpawnDev.Hive.HiveNodeOptions?, Func{byte[], Task}?)"/>
    /// and to keep.
    /// </summary>
    public static async Task<(PairingResult Result, HiveMembership? Membership)> JoinAsync(IPortableCrypto crypto, SpawnDev.Swarm.Identity.SwarmKey deviceKey,
        byte[] invite, string label, Action<string> showCode, CancellationToken cancellationToken = default)
    {
        var scanned = PairingInvite.FromBytes(invite);
        var (result, verifier) = await PairingGuest.JoinViaTrackerAsync(crypto, scanned, deviceKey, label, showCode, HiveDefaults.RtcConfig(), cancellationToken: cancellationToken);
        if (!result.Succeeded || verifier?.Current is null) return (result, null);
        return (result, new HiveMembership(deviceKey, verifier.PinnedRoot, verifier.HiveId, verifier.Current.ToWire(), scanned.TrackerUrl!));
    }
}
