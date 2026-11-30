using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnGen.Studio.Run;

/// <summary>
/// Which tab holds this browser's hive membership (PLAN-Hive "Apps joining a hive", SpawnGen phase 1). Browser workers cannot hold WebRTC, so
/// ONE tab per origin is the Swarm member: every tab asks for the Web Lock "spawngen-hive"; the tab that holds it is the leader (it keeps the
/// lock until it closes, then the next waiting tab gets it). The leader runs prompts' remote work and serves the hive with this page's engine;
/// the other tabs run their own prompts locally (decided with Data, docs/PLANS.md: no relay between tabs).
/// "Move it here" (<see cref="AskToLead"/>): a waiting tab asks over the BroadcastChannel "spawngen-hive" (a word, no data); the leader stops its
/// membership (<see cref="Releasing"/>), releases the lock and queues for it again, so the asking tab, already waiting, takes it.
/// </summary>
public sealed class HiveLeadership(SpawnJSRuntime js) : IAsyncDisposable
{
    public const string LockName = "spawngen-hive";
    const string TakeMessage = "take";
    TaskCompletionSource _release = new(TaskCreationOptions.RunContinuationsAsynchronously);
    BroadcastChannel? _channel;
    bool _started, _disposed, _handingOver;

    /// <summary>True while this tab holds the lock.</summary>
    public bool IsLeader { get; private set; }

    /// <summary>Raised when this tab becomes, or stops being, the leader.</summary>
    public event Action? Changed;

    /// <summary>Awaited before this tab hands the lock to another (stop the membership there first).</summary>
    public event Func<Task>? Releasing;

    /// <summary>Asks for the lock (once per tab). Returns at once; <see cref="Changed"/> fires when this tab becomes the leader.</summary>
    public void Start()
    {
        if (_started) return;
        _started = true;
        _channel = new BroadcastChannel(LockName);
        _channel.OnMessage += OnMessage;
        RequestLock();
    }

    void RequestLock()
    {
        using var navigator = js.Get<Navigator>("navigator");
        using var locks = navigator.Locks;
        _ = locks.Request(LockName, async () =>
        {
            _release = new(TaskCreationOptions.RunContinuationsAsynchronously);
            IsLeader = true;
            Changed?.Invoke();
            await _release.Task;   // held until this tab goes away, hands over, or the service is disposed
            IsLeader = false;
            Changed?.Invoke();
            // queued again behind the tab that asked (it was already waiting), so this tab can lead again later
            if (_handingOver && !_disposed) { _handingOver = false; _ = Task.Run(RequestLock); }
        });
    }

    /// <summary>"Move it here": asks the leading tab to hand the membership to this one (it does nothing in the leader).</summary>
    public void AskToLead()
    {
        if (!IsLeader) _channel?.PostMessage(TakeMessage);
    }

    void OnMessage(MessageEvent e)
    {
        using (e)
        {
            if (IsLeader && !_handingOver && e.GetData<string>() == TakeMessage) _ = HandOverAsync();
        }
    }

    async Task HandOverAsync()
    {
        _handingOver = true;
        try { if (Releasing is { } releasing) await releasing(); }
        catch (Exception ex) { Console.WriteLine("[hive] stopping before the handover: " + ex.Message); }
        _release.TrySetResult();
    }

    public ValueTask DisposeAsync()
    {
        _disposed = true;
        _release.TrySetResult();
        if (_channel is not null) { _channel.OnMessage -= OnMessage; _channel.Close(); _channel.Dispose(); }
        return ValueTask.CompletedTask;
    }
}
