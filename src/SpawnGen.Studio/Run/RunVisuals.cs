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

    public void BeginRun()
    {
        ExecutingNode = null;
        ProgressValue = ProgressMax = 0;
        Errors.Clear();
        NodeProgress.Clear();
    }

    public void EndRun()
    {
        ExecutingNode = null;
        ProgressValue = ProgressMax = 0;
        NodeProgress.Clear();
    }
}
