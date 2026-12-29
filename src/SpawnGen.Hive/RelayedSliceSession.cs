using System.Collections.Concurrent;
using SpawnDev.Swarm.Transport;

namespace SpawnGen.Hive;

/// <summary>
/// A session whose connection lives somewhere else: in a browser the page has it, and the engine's worker sees this one. Whoever holds the connection
/// hands every message of <see cref="SliceWire.MessageTypes"/> to <see cref="DeliverAsync"/>, waits for it before the next one (so a slow engine slows the
/// sender down, as with a session of its own), and calls <see cref="End"/> when the connection is gone.
/// </summary>
/// <param name="send">Sends one message to the other device through the holder of the connection.</param>
public sealed class RelayedSliceSession(string peerId, Func<ushort, ReadOnlyMemory<byte>, SwarmChannelKind, CancellationToken, Task> send) : ISliceSession
{
    readonly ConcurrentDictionary<ushort, Func<byte[], Task>> _handlers = new();
    readonly SemaphoreSlim _one = new(1, 1);
    readonly TaskCompletionSource<string> _closed = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public string PeerId => peerId;
    public Task<string> Closed => _closed.Task;

    public void Register(ushort type, Func<byte[], Task> handler)
    {
        if (!_handlers.TryAdd(type, handler)) throw new InvalidOperationException($"Message type 0x{type:X} already has a handler.");
    }

    public Task SendAsync(ushort type, ReadOnlyMemory<byte> payload, SwarmChannelKind channel, CancellationToken cancellationToken = default) =>
        _closed.Task.IsCompleted ? Task.FromException(new InvalidOperationException($"The session to the peer is closed ({_closed.Task.Result}).")) : send(type, payload, channel, cancellationToken);

    /// <summary>Runs the handler of a message that arrived; completes when it is through. A type nobody registered is left out, as a newer peer may send one.</summary>
    public async Task DeliverAsync(ushort type, byte[] payload)
    {
        if (!_handlers.TryGetValue(type, out var handler)) return;
        await _one.WaitAsync().ConfigureAwait(false);
        try { if (!_closed.Task.IsCompleted) await handler(payload).ConfigureAwait(false); }
        finally { _one.Release(); }
    }

    /// <summary>The connection has ended: pending slices fail with <paramref name="reason"/>, running ones for the peer stop. Later calls change nothing.</summary>
    public void End(string reason) => _closed.TrySetResult(reason);
}
