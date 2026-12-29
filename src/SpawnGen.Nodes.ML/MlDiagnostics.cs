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
    /// ?unetts=N: the Nth UNet call from now (1 = the next) runs eagerly with SpawnDev.ILGPU's per-dispatch GPU timestamps; the per-kernel
    /// table prints, then every dispatch of <see cref="UNetTimestampKernels"/> in order with its time and grid ([unetts] lines; Tuvok
    /// 2026-12-11: the per-shape rate of the 3x3 conv and the D40 attention). 0 = off.
    /// </summary>
    public static int UNetTimestampsAtCall { get; set; }

    /// <summary>
    /// ?unetwall=1: each UNet call prints its host times ([unetwall] lines): how long RunAsync takes to return (the host queuing the call's
    /// dispatches) and how long reading the output then waits (the GPU finishing), so host and GPU time can be told apart (Tuvok 2026-12-11:
    /// a GPU saving of 31 ms per call did not show in the wall clock).
    /// </summary>
    public static bool UNetWall { get; set; }

    /// <summary>The ONNX VAE's working memory is released after each decode (default); ?vaerelease=0 keeps it (comparisons).</summary>
    public static bool ReleaseVaePool { get; set; } = true;

    internal static int UNetWallCalls;

    /// <summary>The kernels whose every dispatch ?unetts lists (a kernel name containing any of these).</summary>
    public static string[] UNetTimestampKernels { get; set; } = ["Conv2DImplicitGemmLarge3x3", "CrossD40Rb"];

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

    /// <summary>?ltxbudget=MB: the accelerator's DeviceMemoryBudgetBytes, set before an LTX run (Tuvok's A/B: a smaller decode working set).</summary>
    public static long? DeviceBudgetBytes { get; set; }

    /// <summary>?ltxstats=1: LTX-Video prints [LtxStats] lines (each latent frame's mean and spatial sd after every denoise step, the upscaler and the
    /// second pass; LtxPipeline.LatentFrameStats, ML 5.8.67): a flat (broken) latent frame shows sd near 0 (TJ's 2026-12-13 grid clip).</summary>
    public static bool LtxStats { get; set; }

    /// <summary>?ltxrgba=1 / 0: LTX-Video always / never returns packed RGBA8 frames (LtxRequest.DeviceRgbaFrames); unset: when only savers read them.</summary>
    public static bool? LtxRgba { get; set; }

    /// <summary>?webpalpha=m0 / exact: Save Animated WEBP's lossy alpha coding at libwebp method 0, or Codecs' exact-75 coder (diagnostics only).</summary>
    public static string? WebpAlpha { get; set; }

    /// <summary>?meshpieces=N: threads of one piece of the mesh nodes' nearest-triangle search (<see cref="MlRuntime"/> sets it), to compare sizes.</summary>
    public static int? MeshThreadsPerSubmit { get; set; }

    /// <summary>?dispatchtimes=1: Image to 3D (TRELLIS.2) runs with per-dispatch GPU timestamps ([decodets] lines): how near a single dispatch comes to Windows' 2 s limit.</summary>
    public static bool DispatchTimes { get; set; }

    /// <summary>?ltxdecodets=1: LTX's decode runs with SpawnDev.ILGPU's eager per-dispatch GPU timestamps ([decodets] lines).</summary>
    public static bool DecodeTimestamps { get; set; }

    /// <summary>
    /// Collects SpawnDev.ILGPU 5.4.70's per-dispatch GPU timestamps (WebGPU, batched path) from start to stop, draining every 3 minutes so a
    /// long decode stays bounded and leaves a summary so far even when the run never finishes (Tuvok 2026-12-10, the slow LTX decode).
    /// Prints per kernel: count, total / mean / max ms, % of GPU time; and the slowest 20 dispatches with their grids. Never throws.
    /// </summary>
    public sealed class TimestampCollector
    {
        readonly SpawnDev.ILGPU.WebGPU.WebGPUAccelerator _acc;
        readonly List<SpawnDev.ILGPU.WebGPU.DispatchTimestamp> _all = [];
        readonly System.Threading.Timer _timer;
        readonly string _label;
        bool _draining;

        TimestampCollector(SpawnDev.ILGPU.WebGPU.WebGPUAccelerator acc, string label)
        {
            _acc = acc;
            _label = label;
            // timer drains take only what is already timed (SpawnDev.ILGPU 5.4.70-local.2: waitForPending: false returns at once; 5.4.70-local.1's
            // drain waited for the queue and never returned during a long decode); the final drain waits for the rest
            _timer = new System.Threading.Timer(_ => _ = DrainAsync(true, waitForPending: false), null, 180_000, 180_000);
        }

        public static TimestampCollector? Start(ILGPU.Runtime.Accelerator acc, string label, bool periodic = true)
        {
            if (acc is not SpawnDev.ILGPU.WebGPU.WebGPUAccelerator webgpu) { Console.WriteLine("[decodets] not a WebGPU accelerator: no timestamps"); return null; }
            SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.EnableDispatchTimestamps = true;
            Console.WriteLine($"[decodets] {label}: timestamps on");
            var collector = new TimestampCollector(webgpu, label);
            if (!periodic) collector._timer.Change(System.Threading.Timeout.Infinite, System.Threading.Timeout.Infinite);
            return collector;
        }

        /// <summary>The last drain, the per-kernel table, and (when given) every dispatch of the kernels named, in order, with time and grid.</summary>
        public async Task StopAsync(string[]? listKernels = null)
        {
            _timer.Dispose();
            SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.EnableDispatchTimestamps = false;
            await DrainAsync(false, waitForPending: true);
            Print("final");
            if (listKernels is null) return;
            try
            {
                int index = 0;
                foreach (var d in _all)
                {
                    index++;
                    if (listKernels.Any(k => d.Kernel.Contains(k, StringComparison.Ordinal)))
                        Console.WriteLine($"[decodets] #{index,5} {d.GpuNs / 1e6,8:F3} ms  grid {d.WorkgroupsX}x{d.WorkgroupsY}x{d.WorkgroupsZ} group {d.GroupSize}  {d.Kernel}");
                }
            }
            catch (Exception e) { Console.WriteLine($"[decodets] list failed: {e.GetType().Name}: {e.Message}"); }
        }

        async Task DrainAsync(bool print, bool waitForPending)
        {
            if (_draining) return;
            _draining = true;
            try
            {
                var report = await _acc.DrainDispatchTimestampsAsync(waitForPending);
                if (!report.Supported) { Console.WriteLine($"[decodets] not supported: {report.Error}"); return; }
                _all.AddRange(report.Dispatches);
                if (print) Print("so far");
            }
            catch (Exception e) { Console.WriteLine($"[decodets] drain failed: {e.GetType().Name}: {e.Message}"); }
            finally { _draining = false; }
        }

        void Print(string when)
        {
            try
            {
                double total = _all.Sum(d => d.GpuNs) / 1e6;
                Console.WriteLine($"[decodets] {_label} {when}: {_all.Count} dispatches, {total:F0} ms of GPU time");
                foreach (var g in _all.GroupBy(d => d.Kernel).Select(g => (Kernel: g.Key, Count: g.Count(), Ms: g.Sum(d => d.GpuNs) / 1e6, Max: g.Max(d => d.GpuNs) / 1e6))
                    .OrderByDescending(g => g.Ms).Take(25))
                    Console.WriteLine($"[decodets]   {g.Ms,9:F1} ms {g.Count,6}x mean {g.Ms / g.Count,8:F3} max {g.Max,8:F2} ({(total > 0 ? g.Ms * 100 / total : 0):F1}%)  {g.Kernel}");
                Console.WriteLine($"[decodets] {_label} slowest dispatches:");
                foreach (var d in _all.OrderByDescending(d => d.GpuNs).Take(20))
                    Console.WriteLine($"[decodets]   {d.GpuNs / 1e6,8:F2} ms  grid {d.WorkgroupsX}x{d.WorkgroupsY}x{d.WorkgroupsZ} group {d.GroupSize}  {d.Kernel}");
            }
            catch (Exception e) { Console.WriteLine($"[decodets] print failed: {e.GetType().Name}: {e.Message}"); }
        }
    }

    /// <summary>
    /// The device's memory as the libraries see it (for a planner's budget): free memory, the budget and what is allocated, the buffer limit.
    /// By reflection, so a member a backend or package version lacks prints "n/a" instead of failing the build.
    /// </summary>
    public static string MemoryReport(ILGPU.Runtime.Accelerator acc)
    {
        // never throws: it runs inside a node's progress handler, where an exception fails the run (2026-12-10: a property with no getter did)
        static string Prop(object? o, string name)
        {
            try
            {
                var prop = o?.GetType().GetProperty(name);
                if (prop is null || !prop.CanRead || prop.GetIndexParameters().Length > 0) return "n/a";
                return prop.GetValue(o) is { } v ? (v is long l ? Mib(l) : v.ToString()!) : "null";
            }
            catch (Exception e) { return "(" + e.GetType().Name + ")"; }
        }
        static string Mib(long bytes) => $"{bytes / 1048576.0:F0} MiB";
        try
        {
            bool reports = acc.TryGetFreeMemory(out long free);
            object? native = null;
            try { native = acc.GetType().GetProperty("NativeAccelerator") is { CanRead: true } np ? np.GetValue(acc) : null; } catch (Exception) { }
            return $"TryGetFreeMemory {reports} {(reports ? Mib(free) : "")}; DeviceMemoryBudgetBytes {Prop(acc, "DeviceMemoryBudgetBytes")}; "
                + $"AllocatedDeviceBytes {Prop(acc, "AllocatedDeviceBytes")}; MaxBufferLengthInBytes {Prop(acc, "MaxBufferLengthInBytes")} / native {Prop(native, "MaxBufferLengthInBytes")}";
        }
        catch (Exception e) { return "memory report failed: " + e.GetType().Name + ": " + e.Message; }
    }
}
