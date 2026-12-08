namespace SpawnGen.Nodes.ML;

/// <summary>Diagnostic switches the Studio sets from its URL.</summary>
public static class MlDiagnostics
{
    /// <summary>
    /// ?unetprofile=1: the next UNet call of an ONNX checkpoint is run again as a captured plan and replayed once with GPU timestamps
    /// (SpawnDev.ILGPU.ML's SessionGraphCapture.ProfileReplayAsync, WebGPU), and the GPU milliseconds by kernel print as [unetprofile] lines:
    /// where a call's GPU time goes, without the per-node syncs that swamp it in the browser (2026-12-08, for Tuvok's browser kernels).
    /// </summary>
    public static bool ProfileNextUNetCall { get; set; }

    /// <summary>
    /// ?unetreplay=1 (with ?unetprofile=1): no timestamps; the call is captured WITHOUT KeepDrains and replayed plainly twice, the output read
    /// after each, so a replay that hangs the device shows there and not in the profiler (Tuvok 2026-12-08: does a plain replay of a big graph
    /// submit everything at once?).
    /// </summary>
    public static bool PlainReplayOnly { get; set; }

    /// <summary>?unetreplaydrains=1: the plain replays above with KeepDrains on (Tuvok: splits pinned memory from the drains themselves).</summary>
    public static bool PlainReplayKeepDrains { get; set; }
}
