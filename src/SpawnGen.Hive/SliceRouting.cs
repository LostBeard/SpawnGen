using SpawnDev.Hive;
using SpawnDev.Hive.Planning;
using SpawnDev.Swarm.Transport;

namespace SpawnGen.Hive;

/// <summary>The device a slice should run on, picked by the hive's router. Disposing it gives the pick back (it counts as a request on the way until then).</summary>
public interface ISliceRoute : IDisposable
{
    /// <summary>The picked device's id.</summary>
    string PeerId { get; }
    /// <summary>This device finishes first: nothing is sent.</summary>
    bool Here { get; }
    /// <summary>The way to the picked device; null when it is this one, or when the connection to it is gone.</summary>
    SliceClient? Client { get; }
    /// <summary>Every device the router weighed, with its estimates (what the UI says about the pick).</summary>
    IReadOnlyList<HiveRouteEstimate> Candidates { get; }
}

/// <summary>
/// What sending slices needs of the hive's router: a pick, and how it went. <see cref="HiveNodeRouter"/> is the real one. An engine in a browser's worker asks
/// the page, where the hive's node and its connections live (see <see cref="ISliceSession"/>).
/// </summary>
public interface ISliceRouter
{
    /// <param name="seconds">The expected seconds on the reference device.</param>
    /// <param name="exclude">Device ids that already failed this request.</param>
    Task<ISliceRoute> PickAsync(HiveSkill skill, double seconds, Guid requestId, long transferBytes, IReadOnlyCollection<string> exclude, CancellationToken cancellationToken);
    /// <summary>The measured link, which weighs the next picks.</summary>
    void ReportTransfer(string peerId, long bytes, TimeSpan time);
    /// <summary>The device could not serve the skill it was picked for.</summary>
    void ReportStale(string peerId, string skillKey);
}

/// <summary>The router of a <see cref="HiveNode"/> in the same process, with the <see cref="SliceClient"/> of each of its sessions.</summary>
public sealed class HiveNodeRouter(HiveNode node, Func<SwarmSession, SliceClient?> clientFor) : ISliceRouter
{
    public async Task<ISliceRoute> PickAsync(HiveSkill skill, double seconds, Guid requestId, long transferBytes, IReadOnlyCollection<string> exclude, CancellationToken cancellationToken) =>
        new Route(await node.PickAsync(skill, seconds, requestId, transferBytes, exclude, cancellationToken).ConfigureAwait(false), clientFor);

    public void ReportTransfer(string peerId, long bytes, TimeSpan time) => node.ReportTransfer(peerId, bytes, time);
    public void ReportStale(string peerId, string skillKey) => node.ReportStale(peerId, skillKey);

    sealed class Route(HiveRoute route, Func<SwarmSession, SliceClient?> clientFor) : ISliceRoute
    {
        public string PeerId => route.PeerId;
        public bool Here => route.Session is null;
        public SliceClient? Client => route.Session is { } session ? clientFor(session) : null;
        public IReadOnlyList<HiveRouteEstimate> Candidates => route.Candidates;
        public void Dispose() => route.Dispose();
    }
}
