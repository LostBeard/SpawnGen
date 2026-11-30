using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnGen.Studio.Run;

/// <summary>
/// Which tab holds this browser's hive membership (PLAN-Hive "Apps joining a hive", SpawnGen phase 1). Browser workers cannot hold WebRTC, so
/// ONE tab per origin is the Swarm member: every tab asks for the Web Lock "spawngen-hive"; the tab that holds it is the leader (it keeps the
/// lock until it closes, then the next waiting tab gets it). The leader runs prompts' remote work and serves the hive with this page's engine;
/// the other tabs run their own prompts locally.
/// </summary>
public sealed class HiveLeadership(SpawnJSRuntime js) : IAsyncDisposable
{
    public const string LockName = "spawngen-hive";
    readonly TaskCompletionSource _release = new(TaskCreationOptions.RunContinuationsAsynchronously);
    bool _started;

    /// <summary>True while this tab holds the lock.</summary>
    public bool IsLeader { get; private set; }

    /// <summary>Raised when this tab becomes, or stops being, the leader.</summary>
    public event Action? Changed;

    /// <summary>Asks for the lock (once per tab). Returns at once; <see cref="Changed"/> fires when this tab becomes the leader.</summary>
    public void Start()
    {
        if (_started) return;
        _started = true;
        using var navigator = js.Get<Navigator>("navigator");
        using var locks = navigator.Locks;
        _ = locks.Request(LockName, async () =>
        {
            IsLeader = true;
            Changed?.Invoke();
            await _release.Task;   // held until this tab goes away (or the service is disposed)
            IsLeader = false;
            Changed?.Invoke();
        });
    }

    public ValueTask DisposeAsync()
    {
        _release.TrySetResult();
        return ValueTask.CompletedTask;
    }
}
