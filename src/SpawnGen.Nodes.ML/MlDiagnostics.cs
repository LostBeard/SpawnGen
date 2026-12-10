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

    /// <summary>
    /// ?unetreplaycheck=1 (with ?unetprofile=1): the KeepDrains replay's output against the eager call's, bit for bit, on two different latents
    /// (Tuvok 2026-12-08: the capture contract is 0 differing values; capture + KeepDrains is ~9% faster per call in Chrome).
    /// </summary>
    public static bool ReplayCheck { get; set; }

    /// <summary>
    /// ?unetcapture=1: an ONNX checkpoint's UNet calls in a sampler run go through one SessionGraphCapture per input shape, with KeepDrains
    /// (replays matched eager calls bit for bit on SD 1.5 768, ?unetreplaycheck=1). Opt-in: it does not pay. Measured 2026-12-08, Chrome on an
    /// RTX 2060, KSampler with warm shaders: 512 b1 30.2 s eager vs 29.4 s captured; 768 b2 116.9 vs 122.4 s. A warm eager call and a replay both
    /// take ~1.46 s at 768, and the capture run costs ~5 s once.
    /// </summary>
    public static bool CaptureUNet { get; set; }

    /// <summary>?webpprofile=1: Save Animated WEBP prints SpawnDev.Codecs' per-stage times of its libwebp alpha path ([webpprofile] lines).</summary>
    public static bool WebpProfile { get; set; }

    /// <summary>?nodetimes=1: nodes that report stages print them with the wall clock at the report ([ltx] lines).</summary>
    public static bool StageLog { get; set; }
}
