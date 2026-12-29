namespace SpawnGen.Studio.Run;

/// <summary>What the canvas shows about the run in progress: the node that is executing, how far along it is, and the nodes that failed.</summary>
public sealed class RunVisuals
{
    public int? ExecutingNode { get; set; }
    public double ProgressValue { get; set; }
    public double ProgressMax { get; set; }
    /// <summary>Node id to the message shown on it (a failed node, or a node the server refused to run).</summary>
    public Dictionary<int, string> Errors { get; } = [];

    /// <summary>App Builder, input step: widgets are outlined as pickable; the picked ones (in app order) carry their number.</summary>
    public bool ShowAppInputs { get; set; }
    public List<(int Node, string Widget)> AppInputs { get; } = [];

    /// <summary>App Builder, output step: output nodes are outlined as pickable; the picked ones (in app order) carry their number.</summary>
    public bool ShowAppOutputs { get; set; }
    public List<int> AppOutputs { get; } = [];
    public HashSet<int> AppOutputCandidates { get; } = [];

    public double Fraction => ProgressMax > 0 ? Math.Clamp(ProgressValue / ProgressMax, 0, 1) : 0;

    /// <summary>
    /// In a hive: where each node of the last planned prompt runs (TJ, 2026-12-07: label nodes with the device they run on). Replaced by the next
    /// plan, kept after the run so the person can see where things ran. Empty outside a hive.
    /// </summary>
    public Dictionary<int, (string Device, bool Here, string? Reason)> Placement { get; } = [];

    /// <summary>Progress of nodes running on other devices, by node (they run alongside the node this device is executing).</summary>
    public Dictionary<int, (double Value, double Max)> NodeProgress { get; } = [];

    /// <summary>What another device said last, without steps: the node it is on, and its words (null: it just started on it).</summary>
    public (int Node, string? Text)? RemoteStatus { get; set; }

    /// <summary>The nodes other devices are working on right now, with their steps, in node order (one that has done all its steps is left out).</summary>
    public IEnumerable<(int Node, string Device, double Value, double Max)> RemoteWork =>
        NodeProgress.Where(p => p.Value.Max > 0 && p.Value.Value < p.Value.Max && Placement.TryGetValue(p.Key, out var place) && !place.Here)
            .OrderBy(p => p.Key).Select(p => (p.Key, Placement[p.Key].Device, p.Value.Value, p.Value.Max));

    /// <summary>
    /// What the status bar says about the run's nodes: "KSampler on desktop 7/20", and beside a node of this device what others do meanwhile:
    /// "VAE Decode; KSampler on desktop 7/20". <paramref name="executing"/> is the running node's title, null when none runs; <paramref name="detail"/> what
    /// this device says about it (" 3/8", ": Downloading ...").
    /// </summary>
    public string? Work(string? executing, string detail, Func<int, string> title)
    {
        var remote = RemoteWork.ToList();
        var parts = new List<string>();
        if (executing is not null)
        {
            var own = remote.FirstOrDefault(r => r.Node == ExecutingNode);
            bool elsewhere = ExecutingNode is { } id && Placement.TryGetValue(id, out var place) && !place.Here;
            parts.Add(elsewhere ? $"{executing} on {Placement[ExecutingNode!.Value].Device}{(own.Max > 0 ? $" {own.Value:0}/{own.Max:0}" : RemoteStatus is { } said ? ": " + (said.Node == ExecutingNode ? said.Text ?? "working" : title(said.Node) + (said.Text is null ? "" : ", " + said.Text)) : detail)}" : executing + detail);
        }
        parts.AddRange(remote.Where(r => executing is null || r.Node != ExecutingNode).Select(r => $"{title(r.Node)} on {r.Device} {r.Value:0}/{r.Max:0}"));
        return parts.Count > 0 ? string.Join("; ", parts) : null;
    }

    /// <summary>How far the other devices' work is, for the progress bar while this device has nothing to show; null when nothing runs there.</summary>
    public double? RemoteFraction => RemoteWork.ToList() is { Count: > 0 } work ? work.Sum(w => w.Value / w.Max) / work.Count : null;

    public void BeginRun()
    {
        ExecutingNode = null;
        ProgressValue = ProgressMax = 0;
        Errors.Clear();
        NodeProgress.Clear();
        RemoteStatus = null;
    }

    public void EndRun()
    {
        ExecutingNode = null;
        ProgressValue = ProgressMax = 0;
        NodeProgress.Clear();
        RemoteStatus = null;
    }
}
