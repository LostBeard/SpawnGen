using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;

namespace SpawnGen.Hive;

/// <summary>
/// What a slice needs of the connection to another device, and nothing more: its messages, its end and who is there. <see cref="SwarmSliceSession"/> is the
/// real one. In a browser the connections can only live in the page (WebRTC does not exist in a worker) while the engine runs in a worker: there the page
/// hands the messages on, and the worker's slices see a session like any other.
/// </summary>
public interface ISliceSession
{
    /// <summary>The other device's id in the hive: its public key as lower case hex.</summary>
    string PeerId { get; }
    /// <summary>Completes when the connection has ended, with the reason in words.</summary>
    Task<string> Closed { get; }
    /// <summary>The handler of one message type (<see cref="SliceWire"/>'s), before the session starts. A session runs its handlers one at a time.</summary>
    void Register(ushort type, Func<byte[], Task> handler);
    Task SendAsync(ushort type, ReadOnlyMemory<byte> payload, SwarmChannelKind channel, CancellationToken cancellationToken = default);
}

/// <summary>A Swarm session as slices use it: only members that may work for the hive (<see cref="SwarmRole.Worker"/>) reach the handlers.</summary>
public sealed class SwarmSliceSession : ISliceSession
{
    readonly SwarmSession _session;

    public SwarmSliceSession(SwarmSession session)
    {
        _session = session;
        SliceWire.Reserve(session);
        Closed = session.Closed.ContinueWith(t => t.IsCompletedSuccessfully ? $"{t.Result}" : t.Exception?.InnerException?.Message ?? "closed", TaskScheduler.Default);
    }

    public string PeerId => Convert.ToHexString(_session.PeerDevicePublicKey).ToLowerInvariant();
    public Task<string> Closed { get; }
    public void Register(ushort type, Func<byte[], Task> handler) => _session.Register(type, SwarmRole.Worker, m => handler(m.Payload));
    public Task SendAsync(ushort type, ReadOnlyMemory<byte> payload, SwarmChannelKind channel, CancellationToken cancellationToken = default) =>
        _session.SendAsync(type, payload, channel, cancellationToken);
}
