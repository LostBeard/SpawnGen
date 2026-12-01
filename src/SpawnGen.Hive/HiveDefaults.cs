using SpawnDev.RTC;

namespace SpawnGen.Hive;

/// <summary>
/// Where SpawnGen's hive devices meet unless told otherwise (TJ, 2026-12-01): hub.spawndev.com, the SpawnDev model hub, which is also a
/// WebTorrent signal server (SpawnDev.WebTorrent.ServerApp) and answers STUN on UDP 3478. The tracker only introduces devices; sessions are
/// direct WebRTC, and STUN lets devices behind different home routers find a path to each other.
/// </summary>
public static class HiveDefaults
{
    /// <summary>The tracker devices meet through (pairing and sessions).</summary>
    public const string TrackerUrl = "wss://hub.spawndev.com:44365/announce";

    /// <summary>The STUN server sessions use to find their public address.</summary>
    public const string StunUrl = "stun:hub.spawndev.com:3478";

    /// <summary>A fresh RTC config with the hub's STUN (each session may mutate its own copy).</summary>
    public static RTCPeerConnectionConfig RtcConfig() => new() { IceServers = [new RTCIceServerConfig { Urls = [StunUrl] }] };
}
