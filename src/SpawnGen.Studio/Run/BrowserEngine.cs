using System.Text.Json.Nodes;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;
using SpawnGen.Runtime;

namespace SpawnGen.Studio.Run;

/// <summary>
/// Runs graphs inside this page, on the browser's GPU (WebGPU). The same run queue, nodes and events as the server; models stream from the model
/// host into the browser's origin-private storage once and stay there, and results are kept in memory.
/// </summary>
public sealed class BrowserEngine : IEngineClient, IMlRuntimeProvider, IServiceProvider
{
    readonly SpawnJSRuntime _js;
    readonly HttpClient _http;
    readonly RunEventBus _bus = new();
    // Results stay in JS (AGENTS.md rule 4): a GPU encoder's file goes from the device into a Uint8Array, a host node's file is copied in once
    // and its .NET array dropped; .NET reads one back only when a node loads it.
    readonly MemoryResultStore _results = new(
        data => new JsBytes((Uint8Array)data),
        async view => new JsBytes(await view.CopyToHostUint8ArrayAsync())); // ILGPU 5.4.41's view overload (Data, 2026-11-20): exactly the view, into JS

    /// <summary>A result held in a JS Uint8Array.</summary>
    sealed class JsBytes(Uint8Array data) : StoredBytes
    {
        public Uint8Array Data { get; } = data;
        public override long Length => Data.Length;
        public override byte[] Read() => (byte[])Data;

        /// <summary>A header: only those bytes come to .NET.</summary>
        public override byte[] Read(long offset, int count)
        {
            using var part = Data.Slice(offset, offset + count);
            return (byte[])part;
        }

        /// <summary>The file to the GPU straight from JS (Load Image's GPU decode): it never comes to .NET.</summary>
        public override MemoryBuffer1D<byte, Stride1D.Dense> Upload(Accelerator accelerator)
        {
            var buffer = accelerator.Allocate1D<byte>(Data.Length);
            try
            {
                SpawnDev.Codecs.DeviceTransfer.Upload(buffer.View, Data); // IBrowserMemoryBuffer.CopyFromJS: JS -> GPU
                return buffer;
            }
            catch
            {
                buffer.Dispose();
                throw;
            }
        }
    }
    // Input files stay in JS too: an upload or a dropped file is read in JS (a File's ArrayBuffer) and kept there; a file made in .NET is
    // copied in once. Load Image's picture and the canvas's blob URL take the JS bytes as they are.
    readonly MemoryInputStore _inputs = new(data => new JsBytes((Uint8Array)data));

    /// <summary>The pictures uploaded to this engine (Load Image reads them when this engine runs).</summary>
    public IInputStore Inputs => _inputs;
    readonly PromptQueue _queue;
    IReadOnlyList<string> _lastRunModels = [];

    /// <summary>This page's run queue: a hive slice runs through it in turn with the page's own prompts (PromptQueue.RunAsync).</summary>
    public PromptQueue Queue => _queue;
    Task<MlRuntime>? _runtime;

    /// <summary>The nodes this page knows (the hive's offload planner reads their schemas).</summary>
    public NodeRegistry Registry { get; }

    public BrowserEngine(SpawnJSRuntime js, HttpClient http, NodeRegistry registry)
    {
        Registry = registry;
        _js = js;
        _http = http;
        InputFiles.Store = _inputs;
        _example = AddExamplePictureAsync();
        _hosted = RegisterHostedModelsAsync();
        // WebP, GIF and BMP for Load Image decode on the page's GPU (SpawnDev.Codecs over WebGPU), opened on the first such picture.
        CodecsImages.Install(async () => (await GetAsync()).Accelerator);
        CodecsAudio.Install(async () => (await GetAsync()).Accelerator);
        _bus.Published += e =>
        {
            if (_perOp) ReportPerOpTimings(e.Type);
            if (_nodeTimes) ReportNodeTimes(e.Type, e.Data);
            if (_nodeTimes && e.Type == "node_status") ReportStage(e.Data["message"]?.GetValue<string>());
            EventReceived?.Invoke(new JsonObject { ["type"] = e.Type, ["data"] = e.Data.DeepClone() });
        };
        _queue = new PromptQueue(registry, this, _bus) {
            BeforeRun = async () => { await ReplaceLostDeviceAsync(); await ApplyModelMemoryAsync(); await TrimModelCacheAsync(); }, RunFailed = NoteLostDevice,
            // A browser's GPU memory cannot be measured, and a page that keeps every workflow's models loses the device sooner or later:
            // a workflow that reuses none of the earlier one's models frees them before it loads its own.
            UnrelatedPromptStarting = async () => { if (_runtime is { IsCompletedSuccessfully: true } task && task.Result.FreeHandedOutModels() > 0) await MlRuntime.ReportHeapAsync("after freeing the earlier workflow's models"); },
            RunSucceeded = () => { if (_runtime is { IsCompletedSuccessfully: true } task) task.Result.PromptSucceeded(); _ = MlRuntime.ReportHeapAsync("after a prompt"); },
            // With a GPU memory budget (Settings) the models are kept by the library's manager: each prompt leases what it uses, and the
            // leases end with the prompt, whatever its end.
            // asked at the start of every prompt: the models it loads are tagged with its workflow (tab)
            ReacquireModels = () =>
            {
                _promptTag = _queue!.RunningWorkflow;
                if (_runtime is { IsCompletedSuccessfully: true } task) task.Result.PromptTag = _promptTag;
                return _modelMemoryBytes is not null;
            },
            AfterRun = async () =>
            {
                if (_runtime is not { IsCompletedSuccessfully: true } task) { _lastRunModels = []; return; }
                _lastRunModels = await task.Result.EndPromptAsync();
                SaveModelSizes(task.Result);
            },
            // a hive slice's direct run reports the models it leased (this tab's hive host advertises what is really loaded)
            RunModels = () => _lastRunModels,
        };
        // Debug switch: open the page with ?perop=1 to make the library wait for every GPU op and record how long each took (slow), and print the
        // slowest ones to the console when a run ends. For finding the single op that overruns a GPU watchdog.
        try { _perOp = _js.Get<string>("location.search")?.Contains("perop=1") == true; } catch (Exception) { }
        try { _nodeTimes = _js.Get<string>("location.search")?.Contains("nodetimes=1") == true; } catch (Exception) { }
        // With ?nodetimes=1 each warm-up release prints the .NET heap before and after; ?warmup=off turns SpawnDev.ILGPU.ML's releases off (to compare).
        MlRuntime.ReportWarmUps = _nodeTimes;
        SpawnGen.Nodes.Core.OutputFiles.ReportSaveTimes = _nodeTimes;
        // with ?nodetimes=1 each node's time includes its own GPU work (the GPU is drained after each node; slower, so only then)
        if (_nodeTimes) _queue.AfterEachNode = async () => { if (_runtime is { IsCompletedSuccessfully: true } r) await r.Result.Accelerator.SynchronizeAsync(); };
        try { _warmCodecsOff = _js.Get<string>("location.search")?.Contains("warmcodecs=off") == true; } catch (Exception) { }
        // ?heap=1: each node that brings tensors into the .NET heap prints a [heap] line (PLANS S5: none should)
        try { SpawnGen.Engine.Execution.PromptExecutor.ReportHostTensors = _js.Get<string>("location.search")?.Contains("heap=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.StageLog = _js.Get<string>("location.search")?.Contains("nodetimes=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.DecodeTimestamps = _js.Get<string>("location.search")?.Contains("ltxdecodets=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.LtxStats = _js.Get<string>("location.search")?.Contains("ltxstats=1") == true; } catch (Exception) { }
        try
        {
            var q = _js.Get<string>("location.search") ?? "";
            SpawnGen.Nodes.ML.MlDiagnostics.LtxRgba = q.Contains("ltxrgba=1") ? true : q.Contains("ltxrgba=0") ? false : null;
        }
        catch (Exception) { }
        try
        {
            var mb = System.Text.RegularExpressions.Regex.Match(_js.Get<string>("location.search") ?? "", @"ltxbudget=(\d+)");
            if (mb.Success) SpawnGen.Nodes.ML.MlDiagnostics.DeviceBudgetBytes = long.Parse(mb.Groups[1].Value) * 1048576L;
        }
        catch (Exception) { }
        // ?ltxyield=F: SpawnDev.ILGPU.ML's LtxDiT.BrowserYieldFlops = F (default 1e12; 0 = no GPU waits inside a denoise step). Tuvok's A/B for
        // TJ's 2026-12-13 grid clip (WebGPU only; CUDA clean): does the mid-step wait / submit pattern matter?
        try
        {
            var y = System.Text.RegularExpressions.Regex.Match(_js.Get<string>("location.search") ?? "", @"ltxyield=([0-9.eE+]+)");
            if (y.Success)
            {
                SpawnDev.ILGPU.ML.Ltx.LtxDiT.BrowserYieldFlops = double.Parse(y.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
                Console.WriteLine($"[ml] LtxDiT.BrowserYieldFlops = {SpawnDev.ILGPU.ML.Ltx.LtxDiT.BrowserYieldFlops}");
            }
        }
        catch (Exception) { }
        // ?ltxpairs=N: SpawnDev.ILGPU.ML's DiTKernels.MaxAttentionPairsPerDispatch = 2^N (default 2^28; Tuvok's A/B for the LTX page block, 12-10)
        try
        {
            var pairs = System.Text.RegularExpressions.Regex.Match(_js.Get<string>("location.search") ?? "", @"ltxpairs=(\d+)");
            if (pairs.Success)
            {
                SpawnDev.ILGPU.ML.Trellis2.DiTKernels.MaxAttentionPairsPerDispatch = 1L << int.Parse(pairs.Groups[1].Value);
                Console.WriteLine($"[ml] DiTKernels.MaxAttentionPairsPerDispatch = 2^{pairs.Groups[1].Value}");
            }
        }
        catch (Exception) { }
        // ?unetprofile=1: the first UNet call of an ONNX checkpoint prints its GPU time by kernel ([unetprofile] lines)
        try { SpawnGen.Nodes.ML.MlDiagnostics.ProfileNextUNetCall = _js.Get<string>("location.search")?.Contains("unetprofile=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.UNetWall = _js.Get<string>("location.search")?.Contains("unetwall=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.ReleaseVaePool = _js.Get<string>("location.search")?.Contains("vaerelease=0") != true; } catch (Exception) { }
        try
        {
            var ts = System.Text.RegularExpressions.Regex.Match(_js.Get<string>("location.search") ?? "", @"unetts=(\d+)");
            if (ts.Success) SpawnGen.Nodes.ML.MlDiagnostics.UNetTimestampsAtCall = int.Parse(ts.Groups[1].Value);
        }
        catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.PlainReplayOnly = _js.Get<string>("location.search")?.Contains("unetreplay=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.PlainReplayKeepDrains = _js.Get<string>("location.search")?.Contains("unetreplaydrains=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.ReplayCheck = _js.Get<string>("location.search")?.Contains("unetreplaycheck=1") == true; } catch (Exception) { }
        try { SpawnGen.Nodes.ML.MlDiagnostics.CaptureUNet = _js.Get<string>("location.search")?.Contains("unetcapture=1") == true; } catch (Exception) { }
        // ?webpprofile=1 and ?webppace=flush,wait: SpawnDev.Codecs' libwebp alpha path diagnostics (Geordi, 2026-12-09)
        try
        {
            var search = _js.Get<string>("location.search") ?? "";
            SpawnGen.Nodes.ML.MlDiagnostics.WebpProfile = search.Contains("webpprofile=1");
            var alpha = System.Text.RegularExpressions.Regex.Match(search, @"webpalpha=(m0|exact)");
            SpawnGen.Nodes.ML.MlDiagnostics.WebpAlpha = alpha.Success ? alpha.Groups[1].Value : null;
            var pace = System.Text.RegularExpressions.Regex.Match(search, @"webppace=(\d+),(\d+)");
            if (pace.Success)
            {
                SpawnDev.Codecs.Images.WebP.WebPLosslessEncoderGpu.LibwebpReplayPacing = (int.Parse(pace.Groups[1].Value), int.Parse(pace.Groups[2].Value));
                Console.WriteLine($"[webpprofile] LibwebpReplayPacing = {SpawnDev.Codecs.Images.WebP.WebPLosslessEncoderGpu.LibwebpReplayPacing}");
            }
        }
        catch (Exception) { }
        // ?convlargemin=N: SpawnDev.ILGPU.ML's tile count from which a conv takes the 128x128 kernel (its default 64; Tuvok's experiment, 12-08)
        try
        {
            var m = System.Text.RegularExpressions.Regex.Match(_js.Get<string>("location.search") ?? "", @"convlargemin=(\d+)");
            if (m.Success) { SpawnDev.ILGPU.ML.Conv2DKernel.LargeTileMinGroups = int.Parse(m.Groups[1].Value); Console.WriteLine($"[ml] Conv2DKernel.LargeTileMinGroups = {m.Groups[1].Value}"); }
        }
        catch (Exception) { }
        try { if (_js.Get<string>("location.search")?.Contains("warmup=off") == true) SpawnDev.ILGPU.ML.CompilerCachePolicy.ReleaseAfterWarmup = false; } catch (Exception) { }
        // Test switch: ?testhooks=1 adds window.spawngenLoseGpu(), which destroys the engine's WebGPU device (a real device loss, as a GPU reset
        // gives), and window.spawngenRefuseDevices(n), which makes the next n attempts to open a device fail (as the browser does for some
        // seconds after a driver reset), for tools/studio-browser-test/drive-device-lost.js.
        try
        {
            if (_js.Get<string>("location.search")?.Contains("testhooks=1") == true)
            {
                _js.Set("spawngenLoseGpu", new ActionCallback(LoseDeviceForTest));
                _js.Set("spawngenRefuseDevices", new ActionCallback<int>(n => _refuseDevicesForTest = n));
                // window.spawngenForgetResults(): every cached node output goes, the loaded models stay: the same workflow queued again
                // then runs every node (drive-site-examples.js's second pass shows which models were still loaded).
                _js.Set("spawngenForgetResults", new ActionCallback(() => _queue.ClearResults()));
            }
        }
        catch (Exception) { }
    }

    bool _deviceLost;
    /// <summary>Set when a lost device is being replaced: until a new one opens, opening is retried (<see cref="CreateRuntimeAsync"/>).</summary>
    bool _reopening;
    int _refuseDevicesForTest;
    const int ReopenTries = 8, ReopenWaitMs = 2000;

    /// <summary>
    /// A run that failed because the device was lost (the browser's own words: "device was lost" / "device has been lost") marks it, whether or
    /// not the accelerator's lost flag has caught up (measured 2026-11-19: after GPUDevice.destroy() a run failed on a mapAsync with "The Device
    /// was lost" while IsDeviceLost was still false).
    /// </summary>
    void NoteLostDevice(Exception error)
    {
        for (Exception? e = error; e is not null; e = e.InnerException)
            if (System.Text.RegularExpressions.Regex.IsMatch(e.Message, @"device (was|has been|is) lost", System.Text.RegularExpressions.RegexOptions.IgnoreCase))
            {
                _deviceLost = true;
                Console.WriteLine("[gpu] a run failed on a lost WebGPU device: the next run opens a new one");
                return;
            }
    }

    void LoseDeviceForTest()
    {
        if (_runtime is { IsCompletedSuccessfully: true } task && task.Result.Accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator gpu)
        {
            Console.WriteLine("[gpu] test hook: destroying the WebGPU device");
            gpu.NativeAccelerator.NativeDevice?.Destroy();
        }
    }

    // With ?nodetimes=1: each new stage a node reports (its status text with the counters taken out: "FLUX.2 Klein: text encoder", "... transformer")
    // is printed with the run's clock, so a run that dies (a lost GPU device) leaves the name of the stage it was in on the console.
    string? _lastStage;
    void ReportStage(string? message)
    {
        if (string.IsNullOrEmpty(message)) return;
        string stage = System.Text.RegularExpressions.Regex.Replace(message, @"[\d.,/%]+", "#");
        if (stage == _lastStage) return;
        _lastStage = stage;
        Console.WriteLine($"[stage] {_runClock.Elapsed.TotalSeconds:F1} s  {message}");
    }

    readonly bool _perOp;

    // Debug switch: ?nodetimes=1 prints each node's time when it hands over to the next one, and the run's total. A node that leaves its work on
    // the GPU returns before the GPU is done: that time shows in the next node that waits (the total is exact).
    readonly bool _nodeTimes;
    readonly System.Diagnostics.Stopwatch _runClock = new();
    string? _timedNode;
    double _timedFrom;

    void ReportNodeTimes(string eventType, JsonNode? data)
    {
        double now = _runClock.Elapsed.TotalMilliseconds;
        if (eventType == "execution_start") { _runClock.Restart(); _timedNode = null; return; }
        if (eventType is not ("executing" or "execution_success" or "execution_error")) return;
        if (_timedNode is { } done) Console.WriteLine($"[nodetimes] node {done}: {now - _timedFrom:F0} ms");
        _timedNode = eventType == "executing" ? (string?)data?["node"] : null;
        _timedFrom = now;
        if (eventType != "executing") Console.WriteLine($"[nodetimes] run: {now:F0} ms ({eventType})");
    }

    /// <summary>Done when the examples' Load Image picture is in this page's inputs (or could not be fetched); the input listing waits for it.</summary>
    readonly Task _example;
    readonly Task _hosted;

    /// <summary>
    /// The model files ComfyUI's templates name (model-catalog.json next to the page): the loaders list them, and they come from Hugging Face on
    /// first use (StreamingModelSource: stored in the browser when there is room, streamed when not). Offline, the loaders list what is cached.
    /// </summary>
    async Task RegisterHostedModelsAsync()
    {
        try { Console.WriteLine($"[models] {HostedModels.LoadJson(await _http.GetStringAsync("model-catalog.json"))} hosted model files listed"); }
        catch (Exception ex) when (ex is HttpRequestException or System.Text.Json.JsonException) { Console.WriteLine("[models] model-catalog.json: " + ex.Message); }
    }

    /// <summary>The examples' Load Image pictures, put in the inputs when missing (see <see cref="AddExamplePictureAsync"/>).</summary>
    internal static readonly string[] ExamplePictures = ["example.png", "example_inpaint.png", "example_castle.glb"];

    /// <summary>
    /// The examples' Load Image pictures (ComfyUI ships input/example.png the same way): <see cref="ExamplePictures"/> from the page's own
    /// examples folder, made with FLUX.2 Klein 4B (Apache-2.0; docs/EXAMPLE-PICTURE.md), as this page's inputs. example_inpaint.png is example.png
    /// with the coat transparent, so the Inpainting example has a mask out of the box. example_castle.glb is the toy castle of tools/example-castle. Offline or missing, the inputs are simply without them.
    /// </summary>
    async Task AddExamplePictureAsync()
    {
        foreach (var name in ExamplePictures)
        {
            try
            {
                if (_inputs.Exists(name)) continue;
                // fetched in JS, so the picture never comes to .NET (the page's base href, as HttpClient's base address)
                using var response = await _js.Fetch("examples/" + name);
                if (!response.Ok) continue;
                using var buffer = await response.ArrayBuffer();
                if (!_inputs.Exists(name)) await _inputs.SaveAsync(name, new JsBytes(new Uint8Array(buffer)));
            }
            catch (Exception) { } // offline: the inputs are simply without them
        }
    }

    void ReportPerOpTimings(string eventType)
    {
        if (eventType == "execution_start")
        {
            GraphExecutor.PerOpSync = true;
            GraphExecutor.CapturedNodeTimingsMs = new Dictionary<string, double>();
        }
        else if (eventType is "execution_success" or "execution_error" && GraphExecutor.CapturedNodeTimingsMs is { } timings)
        {
            var last = timings.Keys.LastOrDefault();
            Console.WriteLine($"[perop] {timings.Count} ops timed; last op recorded: {last}");
            foreach (var (op, ms) in timings.OrderByDescending(t => t.Value).Take(12))
                Console.WriteLine($"[perop] {ms,9:F0} ms  {op}");
        }
    }

    public string Name => "This browser (WebGPU)";

    public event Action<JsonObject>? EventReceived;

    /// <summary>True when the browser exposes WebGPU (it needs a secure context: https or localhost).</summary>
    public bool WebGpuAvailable
    {
        get
        {
            try
            {
                using var navigator = _js.Get<Navigator>("navigator");
                return navigator.Gpu is not null;
            }
            catch (Exception) { return false; }
        }
    }

    // ---- services the nodes ask for ----

    public object? GetService(Type serviceType)
    {
        if (serviceType == typeof(IResultStore)) return _results;
        if (serviceType == typeof(IMlRuntimeProvider)) return this;
        if (serviceType == typeof(IPictureEncoder)) return _pictureEncoder ??= new GpuPictureEncoder(this);
        if (serviceType == typeof(IPictureDecoder)) return _pictureDecoder ??= new GpuPictureDecoder(this);
        return null;
    }

    GpuPictureEncoder? _pictureEncoder;
    GpuPictureDecoder? _pictureDecoder;

    /// <summary>Opens the GPU on first use (the first ML node to run asks for it) and keeps it.</summary>
    public Task<MlRuntime> GetAsync()
    {
        // A failed open is not kept: the next run tries again. Found 2026-11-23 (RX 590): a driver reset lost the device, the next run's
        // requestDevice was refused (DXGI_ERROR_DEVICE_REMOVED, the driver still resetting), and that failure answered every later run.
        if (_runtime is { IsFaulted: true } or { IsCanceled: true }) _runtime = null;
        return _runtime ??= CreateRuntimeAsync();
    }

    /// <summary>
    /// Before each prompt: when the WebGPU device was lost (a GPU reset, a driver timeout, the GPU out of memory), every later dispatch throws, so
    /// the runtime and its models are dropped and the next ML node opens a new device; cached node outputs go too (they may hold models on the
    /// lost device). Found 2026-11-19 on the live site: after one loss every later example failed until the page was reloaded.
    /// </summary>
    async Task ReplaceLostDeviceAsync()
    {
        if (_runtime is not { IsCompletedSuccessfully: true } task) return;
        bool lost = _deviceLost || task.Result.Accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator { IsDeviceLost: true };
        if (!lost) return;
        _deviceLost = false;
        _runtime = null;
        _reopening = true;
        Console.WriteLine("[gpu] the WebGPU device was lost: opening a new one for this run");
        try { task.Result.DeviceLost(); task.Result.Dispose(); } catch (Exception ex) { Console.WriteLine("[gpu] releasing the lost device: " + ex.Message); }
        _queue.ClearResults();
        await Task.CompletedTask;
    }

    async Task<MlRuntime> CreateRuntimeAsync()
    {
        // After a device loss the browser can refuse a new device for some seconds (the driver is still resetting): wait and try again
        // before failing the run. A first open is tried once, so a browser without WebGPU says so at once.
        int tries = _reopening ? ReopenTries : 1;
        // SpawnDev.ILGPU's shader store (OPFS): the WGSL this page generates is kept for the next visit, for every library on the page (Codecs'
        // warm-up has no ML session, so ML's own store, which imports at a session's creation, never covered it). Set before the accelerator
        // is created; ?shadercache=off for comparisons.
        try { SpawnDev.ILGPU.PersistentShaderCache.Enabled = _js.Get<string>("location.search")?.Contains("shadercache=off") != true; } catch (Exception) { }
        // ?shadercache=clear: the store is emptied first, so this visit is a cold start with the store on (what every visitor gets after a deploy:
        // the store's name includes the app's build id)
        try
        {
            if (_js.Get<string>("location.search")?.Contains("shadercache=clear") == true)
            {
                await SpawnDev.ILGPU.PersistentShaderCache.ClearAsync();
                Console.WriteLine("[shadercache] cleared");
            }
        }
        catch (Exception ex) { Console.WriteLine("[shadercache] clear failed: " + ex.Message); }
        // ?shadercache=none: neither SpawnDev.ILGPU's store nor SpawnDev.ILGPU.ML's own (ShaderCacheStore) is used: every kernel is generated
        try
        {
            if (_js.Get<string>("location.search")?.Contains("shadercache=none") == true)
            {
                SpawnDev.ILGPU.PersistentShaderCache.Enabled = false;
                SpawnDev.ILGPU.ML.ShaderCacheStore.Enabled = false;
                Console.WriteLine("[shadercache] none: both stores off");
            }
        }
        catch (Exception ex) { Console.WriteLine("[shadercache] none failed: " + ex.Message); }
        // ?shaderexportms=N: the store waits N ms of quiet before writing (first and later writes), to tell its write from the shader generation
        try
        {
            var q = System.Text.RegularExpressions.Regex.Match(_js.Get<string>("location.search") ?? "", @"shaderexportms=(\d+)");
            if (q.Success)
            {
                int ms = int.Parse(q.Groups[1].Value);
                SpawnDev.ILGPU.PersistentShaderCache.FirstExportQuietMs = ms;
                SpawnDev.ILGPU.PersistentShaderCache.ExportQuietMs = ms;
                Console.WriteLine($"[shadercache] export after {ms} ms of quiet");
            }
        }
        catch (Exception ex) { Console.WriteLine("[shadercache] export delay failed: " + ex.Message); }
        ILGPU.Runtime.Accelerator accelerator;
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                if (_refuseDevicesForTest > 0) { _refuseDevicesForTest--; throw new InvalidOperationException("test hook: the browser refused a new GPU device"); }
                var builder = MLContext.Create();
                await builder.AllAcceleratorsAsync();
                var context = builder.ToContext();
                accelerator = await context.CreatePreferredAcceleratorAsync()
                    ?? throw new InvalidOperationException("This browser has no GPU the engine can use (it needs WebGPU).");
                break;
            }
            catch (Exception ex) when (attempt < tries)
            {
                Console.WriteLine($"[gpu] no new device yet ({ex.Message.Split((char)10)[0]}); trying again in {ReopenWaitMs / 1000} s (attempt {attempt} of {tries})");
                await Task.Delay(ReopenWaitMs);
            }
        }
        _reopening = false;
        // Which backend the engine got: a browser without WebGPU runs on WebGL (or Wasm), and a report has to say which.
        Console.WriteLine($"[gpu] backend {accelerator.AcceleratorType}: {accelerator.Name}");
        // Model files stream into the origin-private file system and are reused on the next visit, never held whole in memory.
        // Every model, whatever its size: cached in the browser when there is room, streamed from the model host when not (StreamingModelSource).
        var source = _modelSource = new StreamingModelSource(Hub) { MaxCacheBytes = _maxCacheBytes };
        Console.WriteLine(_maxCacheBytes is { } cap ? $"[models] cache limit {cap / 1e9:0.##} GB (Settings)" : "[models] no cache limit (Settings)");
        _ = AskForPersistentStorageAsync();
        // Which files stream (no room in the browser's storage) and how far: the run's status shows downloads, not streams.
        source.Streaming += (file, bytes) => Console.WriteLine($"[models] streaming {file} ({bytes / 1e9:F2} GB): no room to store it in this browser");
        source.CacheFallback += file => Console.WriteLine($"[models] the browser refused to store {file}: it streams from now on");
        long lastLogged = 0;
        source.OnProgress += (read, length) =>
        {
            long step = Math.Max(length / 10, 1);
            if (read / step != lastLogged / step || read >= length) { lastLogged = read; Console.WriteLine($"[models] streamed {read / 1e9:F2} of {length / 1e9:F2} GB"); }
        };
        var runtime = new MlRuntime(source, accelerator) { ModelMemoryBytes = _modelMemoryBytes, PromptTag = _promptTag };
        runtime.ModelDropped += _ => _queue.DropModelResults();   // no node output may hand a dropped model to a later prompt
        // the sizes measured in earlier sessions of this browser: a known model keeps the others loaded on its first load
        try
        {
            using (var storage = _js.Get<SpawnDev.SpawnJS.JSObjects.Storage>("localStorage")) _savedModelSizes = storage.GetItem(ModelSizesKey);
            int known = runtime.SeedModelSizes(_savedModelSizes);
            if (known > 0 && _modelMemoryBytes is not null) Console.WriteLine($"[models] {known} model sizes known from earlier sessions");
        }
        catch (Exception ex) { Console.WriteLine("[models] reading the saved model sizes: " + ex.Message); }
        Console.WriteLine(_modelMemoryBytes is { } budget ? $"[models] GPU memory for models: {budget / 1e9:0.##} GB (Settings): kept while they fit" : "[models] no GPU memory budget (Settings): one workflow's models at a time");
        // an open WebGPU accelerator has its device; watch it for loss
        if (accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator { NativeAccelerator.NativeDevice: { } device }) _ = WatchDeviceAsync(device, runtime);
        return runtime;
    }

    bool _askedForPersistence;
    StreamingModelSource? _modelSource;
    long? _maxCacheBytes;

    /// <summary>The model cache limit in bytes (null: none), from the Studio's settings; applies to the next model the engine loads.</summary>
    long? _modelMemoryBytes;
    string? _promptTag;
    const string ModelSizesKey = "spawngen.modelsizes";
    string? _savedModelSizes;

    /// <summary>Keeps the measured model sizes in the browser's storage when they changed (only with a budget: without one nothing is measured).</summary>
    void SaveModelSizes(MlRuntime runtime)
    {
        if (!runtime.KeepsModelsByBudget) return;
        try
        {
            var json = runtime.ModelSizesJson();
            if (json == _savedModelSizes || json == "{}") return;
            using var storage = _js.Get<SpawnDev.SpawnJS.JSObjects.Storage>("localStorage");
            storage.SetItem(ModelSizesKey, _savedModelSizes = json);
        }
        catch (Exception ex) { Console.WriteLine("[models] saving the model sizes: " + ex.Message); }
    }

    /// <summary>
    /// GPU memory the loaded models may keep (Settings); null = none set: one workflow's models at a time. A change takes effect at the
    /// start of the next prompt (<see cref="ApplyModelMemoryAsync"/>), never in the middle of a run.
    /// </summary>
    public long? ModelMemoryBytes { get => _modelMemoryBytes; set => _modelMemoryBytes = value; }

    /// <summary>
    /// Gives the runtime the budget of Settings before a prompt. Switching between "one workflow at a time" and a budget frees every
    /// loaded model first (the two ways of keeping models do not mix), so each loads again on its next use.
    /// </summary>
    async Task ApplyModelMemoryAsync()
    {
        if (_runtime is not { IsCompletedSuccessfully: true } task || task.Result.ModelMemoryBytes == _modelMemoryBytes) return;
        var runtime = task.Result;
        if ((runtime.ModelMemoryBytes is null) != (_modelMemoryBytes is null))
        {
            _queue.ClearResults();
            runtime.FreeHandedOutModels();
            await runtime.Residency.ReleaseAllAsync();
        }
        runtime.ModelMemoryBytes = _modelMemoryBytes;
        Console.WriteLine(_modelMemoryBytes is { } budget ? $"[models] GPU memory for models: {budget / 1e9:0.##} GB (Settings): kept while they fit" : "[models] no GPU memory budget (Settings): one workflow's models at a time");
    }

    public long? MaxCacheBytes
    {
        get => _maxCacheBytes;
        set { _maxCacheBytes = value; _trimPending = true; if (_modelSource is { } source) source.MaxCacheBytes = value; }
    }

    bool _trimPending = true;

    /// <summary>
    /// Brings the stored models down to the limit, the ones used longest ago first, once after the page starts and after each change of the
    /// limit. The library applies the limit only when a new download needs room, so a cache that was already over it (filled before the limit
    /// existed, or under a higher one: 42 GB against 24 on 2026-11-24) stayed over it while every load was a cache hit. Runs at the start of a
    /// prompt, before any node reads a model file, so nothing in use is removed.
    /// </summary>
    async Task TrimModelCacheAsync()
    {
        if (!_trimPending) return;
        _trimPending = false;
        if (_maxCacheBytes is not { } cap) return;
        try
        {
            var (held, freed) = await Hub.Cache.TrimAsync(cap, []);
            if (freed > 0)
                Console.WriteLine($"[models] removed {freed / 1e9:0.##} GB of stored models, the ones used longest ago: {held / 1e9:0.##} GB kept (limit {cap / 1e9:0.##} GB)");
        }
        catch (Exception ex) { Console.WriteLine("[models] trimming the stored models: " + ex.Message); }
    }

    /// <summary>
    /// Asks the browser, once, to keep this site's storage (the downloaded models) instead of clearing it when the disk runs low. A browser
    /// may clear a site's storage that is not persistent at any time, a running page's included: on 2026-11-24 Chrome emptied the cache of a
    /// page in the middle of a row of examples, and every later model load failed with "A requested file or directory could not be found".
    /// The browser decides (Chrome grants it to sites the visitor uses often or has installed); the answer is printed either way.
    /// </summary>
    async Task AskForPersistentStorageAsync()
    {
        if (_askedForPersistence) return;
        _askedForPersistence = true;
        try
        {
            using var navigator = _js.Get<Navigator>("navigator");
            using var storage = navigator.Storage;
            if (storage is null) return;
            bool persistent = await storage.Persisted() || await storage.Persist();
            Console.WriteLine(persistent
                ? "[models] this site's storage is persistent: the browser keeps downloaded models"
                : "[models] the browser did not make this site's storage persistent: it may clear downloaded models when the disk runs low");
        }
        catch (Exception ex) { Console.WriteLine("[models] asking for persistent storage: " + ex.Message); }
    }

    /// <summary>The device's lost promise: once it resolves, the next run opens a new device (<see cref="ReplaceLostDeviceAsync"/>).</summary>
    async Task WatchDeviceAsync(SpawnDev.SpawnJS.JSObjects.GPUDevice device, MlRuntime runtime)
    {
        try
        {
            var info = await device.Lost;
            if (_runtime is { IsCompletedSuccessfully: true } current && ReferenceEquals(current.Result, runtime)) _deviceLost = true;
            Console.WriteLine($"[gpu] the WebGPU device was lost ({info?.Reason}: {info?.Message}); the next run opens a new one");
        }
        catch (Exception ex) { Console.WriteLine("[gpu] watching the device: " + ex.Message); }
    }

    HubModelSource? _hub;
    /// <summary>The browser's model source, shared by the runtime and the model manager (it can list and delete the cache without opening the GPU).</summary>
    HubModelSource Hub => _hub ??= new HubModelSource(_js, _http);

    readonly SemaphoreSlim _warmGate = new(1, 1);
    // ?warmcodecs=off: no idle preparing of encoders (the control for measuring what it saves)
    bool _warmCodecsOff;
    SpawnGen.Nodes.ML.CodecsAudio.Work _warmedAudio;
    readonly HashSet<int> _warmedWebP = [];
    bool _warmedVideo;

    /// <summary>
    /// Prepares the encoders of <paramref name="plan"/> that this page has not prepared yet, while no prompt is queued or running (a prompt that
    /// starts meanwhile simply waits for the GPU as it would for any work). Each encoder is prepared once per page; failures are logged.
    /// </summary>
    public async Task WarmCodecsAsync(SpawnGen.Nodes.ML.CodecWarmUp.Plan plan)
    {
        // one at a time; a plan that arrives meanwhile waits its turn (it was dropped at first, so a page that restored another tab never
        // prepared the workflow it then opened)
        if (_queue.Remaining > 0 || _warmCodecsOff) return;
        await _warmGate.WaitAsync();
        try
        {
            var todo = new SpawnGen.Nodes.ML.CodecWarmUp.Plan(plan.Audio & ~_warmedAudio, [.. plan.WebPLossyMethods.Where(m => !_warmedWebP.Contains(m))],
                plan.Video && !_warmedVideo);
            if (todo.IsEmpty) return;
            var clock = System.Diagnostics.Stopwatch.StartNew();
            await SpawnGen.Nodes.ML.CodecWarmUp.RunAsync((await GetAsync()).Accelerator, todo);
            _warmedAudio |= todo.Audio;
            foreach (var m in todo.WebPLossyMethods) _warmedWebP.Add(m);
            _warmedVideo |= todo.Video;
            Console.WriteLine($"[warmup] codecs ready for this workflow ({todo.Audio}; WebP lossy methods {string.Join(",", todo.WebPLossyMethods)}{(todo.Video ? "; video loading" : "")}) in {clock.ElapsedMilliseconds} ms");
        }
        catch (Exception e) { Console.WriteLine("[warmup] codecs: " + e.Message); }
        finally { _warmGate.Release(); }
    }

    /// <summary>
    /// The content ids ("sha256:...") of the model files fully downloaded in this browser's cache (ML 5.8.59: HubModelSource.ListCachedFilesAsync,
    /// read from the cache alone), for the hive: a device advertises what it holds, so the router counts a download only where one is needed
    /// (before, a browser said it held nothing and a fresh device looked as ready as one with the weights).
    /// </summary>
    public async Task<IReadOnlyList<string>> CachedContentIdsAsync()
    {
        try { return [.. (await Hub.ListCachedFilesAsync()).Select(f => f.ContentId).OfType<string>().Distinct()]; }
        catch (Exception e) { Console.WriteLine("[hive] listing the cached models: " + e.Message); return []; }
    }

    public async Task<SpawnGen.Runtime.ModelCacheInfo> GetModelCacheAsync()
    {
        try
        {
            var files = (await Hub.Store.ListAsync()).Select(e => new SpawnGen.Runtime.CachedModelFile(e.Key, e.SizeBytes, e.Complete)).OrderByDescending(f => f.Size).ToList();
            var downloads = Hub.ActiveDownloads.Select(d => new SpawnGen.Runtime.ModelDownload(d.Key, d.BytesReceived, d.TotalBytes, d.BytesPerSecond)).ToList();
            return new(files, files.Sum(f => f.Size), downloads);
        }
        catch (Exception ex) when (ex is InvalidOperationException or SpawnDev.SpawnJS.JSObjects.JSException or NotSupportedException) { return new([], 0, []); }
    }

    public Task RemoveCachedModelAsync(string key) => Hub.Store.RemoveAsync(key);

    public Task ClearModelCacheAsync() => Hub.Store.ClearAsync();

    // ---- IEngineClient ----

    public Task<QueueResult> QueueAsync(string promptJson, string? workflowJson = null, bool front = false, string? previewMethod = null, IReadOnlyList<string>? targets = null,
        IReadOnlyDictionary<string, string>? settings = null, string? workflow = null)
    {
        PromptGraph graph;
        try { graph = PromptJson.Parse(promptJson); }
        catch (Exception ex) when (ex is System.Text.Json.JsonException or InvalidDataException or FormatException)
        {
            return Task.FromResult(new QueueResult(false, null, "That prompt cannot be read: " + ex.Message, new Dictionary<int, string>()));
        }
        try
        {
            var item = _queue.Enqueue(graph, "browser", workflowJson is null ? null : new Dictionary<string, string> { ["workflow"] = workflowJson }, front, previewMethod, targets,
                ExtraData(settings, workflow));
            // Output nodes left out (what they need does not validate) are reported while the rest runs, as on the server.
            return Task.FromResult(new QueueResult(true, item.Id, null, PerNode(item.Skipped.SelectMany(f => f.Result.Errors))));
        }
        catch (PromptValidationException ex)
        {
            var message = ex.Result.Errors is [{ Code: PromptAdmission.NoOutputsCode }] ? "Prompt has no outputs" : "Prompt outputs failed validation";
            return Task.FromResult(new QueueResult(false, null, message, PerNode(ex.Result.Errors)));
        }
    }

    static Dictionary<int, string> PerNode(IEnumerable<ValidationError> errors)
    {
        var perNode = new Dictionary<int, string>();
        foreach (var group in errors.Distinct().Where(e => int.TryParse(e.NodeId, out _)).GroupBy(e => int.Parse(e.NodeId!)))
            perNode[group.Key] = string.Join("; ", group.Select(e => e.Message));
        return perNode;
    }

    public Task InterruptAsync()
    {
        _queue.Interrupt();
        return Task.CompletedTask;
    }

    public Task CancelQueuedAsync(string promptId)
    {
        _queue.Remove(p => p.Id == promptId);
        return Task.CompletedTask;
    }

    /// <summary>A prompt's extra_data: the run settings and the workflow (tab) it belongs to; null when there is neither.</summary>
    static JsonObject? ExtraData(IReadOnlyDictionary<string, string>? settings, string? workflow)
    {
        if (settings is null && string.IsNullOrEmpty(workflow)) return null;
        var extra = new JsonObject();
        if (settings is not null) extra["spawngen_settings"] = SettingsJson(settings);
        if (!string.IsNullOrEmpty(workflow)) extra[PromptQueue.WorkflowKey] = workflow;
        return extra;
    }

    /// <summary>A closed tab: with a GPU memory budget, the idle models only that workflow used are dropped.</summary>
    public async Task ReleaseWorkflowAsync(string workflow)
    {
        if (_runtime is { IsCompletedSuccessfully: true } task) await task.Result.ReleaseWorkflowAsync(workflow);
    }

    /// <summary>Run settings as the spawngen_settings object of extra_data.</summary>
    internal static JsonObject SettingsJson(IReadOnlyDictionary<string, string> settings) =>
        new(settings.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)JsonValue.Create(kv.Value))));

    readonly System.Threading.Lock _urlGate = new();
    readonly Dictionary<(string Type, string Folder, string Name), (object Data, string Url)> _urls = [];

    /// <summary>
    /// Results live in memory here: the URL is a blob URL of the file's bytes, made once per file (TJ, 2026-11-19: a base64 data URL built in .NET
    /// for every view made the LTX example's WEBP slow to show). A file written again under the same name gets a new URL and the old one is revoked.
    /// "" when there is no such file.
    /// </summary>
    public string ViewUrl(string filename, string? subfolder, string? type)
    {
        var key = (type ?? "output", subfolder ?? "", filename);
        // A result's blob is made from its JS bytes (nothing crosses into .NET); an input file is still a .NET array (the input store is next).
        object? bytes = key.Item1 == "input" ? ReadInput(string.IsNullOrEmpty(subfolder) ? filename : $"{subfolder}/{filename}") : _results.GetStored(key.Item1, filename, key.Item2);
        if (bytes is null) return "";
        lock (_urlGate)
        {
            if (_urls.TryGetValue(key, out var known) && ReferenceEquals(known.Data, bytes)) return known.Url;
            using var blob = bytes switch
            {
                JsBytes js => new Blob(new TypedArray[] { js.Data }, new BlobOptions { Type = MediaType(filename) }),
                StoredBytes stored => new Blob(new[] { stored.Read() }, new BlobOptions { Type = MediaType(filename) }),
                _ => new Blob(new[] { (byte[])bytes }, new BlobOptions { Type = MediaType(filename) }),
            };
            var url = URL.CreateObjectURL(blob);
            if (known.Url is { } stale) URL.RevokeObjectURL(stale);
            _urls[key] = (bytes, url);
            return url;
        }
    }

    /// <summary>
    /// An input file's bytes, or null when there is none: a workflow's example.png this page never had must not throw out of a render (the App
    /// Builder's preview threw FileNotFoundException for it, TJ 2026-11-18).
    /// </summary>
    StoredBytes? ReadInput(string path)
    {
        if (path.Length == 0 || !_inputs.Exists(path)) return null;
        try { return _inputs.OpenAsync(path).GetAwaiter().GetResult(); }
        catch (Exception ex) when (ex is FileNotFoundException or UnauthorizedAccessException) { return null; } // a folder of that name
    }

    static string MediaType(string filename) => Path.GetExtension(filename).ToLowerInvariant() switch
    {
        ".wav" => "audio/wav", ".flac" => "audio/flac", ".mp3" => "audio/mpeg", ".opus" => "audio/ogg", ".glb" => "model/gltf-binary", ".jpg" or ".jpeg" => "image/jpeg", ".webp" => "image/webp", ".gif" => "image/gif", ".bmp" => "image/bmp",
        // video (Load Video's inputs: an uploaded .mp4 was labelled image/png, 2026-12-15)
        ".mp4" or ".m4v" => "video/mp4", ".webm" => "video/webm", ".mkv" => "video/x-matroska", ".mov" => "video/quicktime", ".ivf" => "video/x-ivf", ".ogv" => "video/ogg", ".avi" => "video/x-msvideo", ".mpeg" or ".mpg" => "video/mpeg", ".3gp" => "video/3gpp", ".wmv" => "video/x-ms-wmv", 
        _ => "image/png",
    };

    /// <summary>
    /// The file is read in JS (its ArrayBuffer) and kept there: the upload never comes to .NET. A taken name follows ComfyUI's /upload/image
    /// (measured 2026-11-20, as the server does): the same bytes there are reused, else "name (1).ext", "name (2).ext" ... until a name holds
    /// the same bytes or is free.
    /// </summary>
    public async Task<string?> UploadFileAsync(string name, Blob file, string type = "input")
    {
        if (type is not ("input" or "output" or "temp")) return null;
        using var buffer = await file.ArrayBuffer();
        var data = new JsBytes(new Uint8Array(buffer));
        name = Path.GetFileName(name);
        string stem = Path.GetFileNameWithoutExtension(name), ext = Path.GetExtension(name);
        Func<string, Task<StoredBytes?>> existing = type == "input"
            ? async n => _inputs.Exists(n) ? await _inputs.OpenAsync(n) : null
            : n => Task.FromResult(_results.GetStored(type, n, ""));
        for (int i = 1; await existing(name) is { } there; i++)
        {
            if (await SameBytesAsync(there, data)) return name;
            name = $"{stem} ({i}){ext}";
        }
        return type == "input" ? await _inputs.SaveAsync(name, data) : (await _results.WriteStoredAsync(type, "", name, data)).Filename;
    }

    /// <summary>Whether two stored files hold the same bytes: JS files are compared by their SHA-256 digests in JS (32 bytes come to .NET, the files do not).</summary>
    async Task<bool> SameBytesAsync(StoredBytes a, StoredBytes b)
    {
        if (a.Length != b.Length) return false;
        if (a is not JsBytes ja || b is not JsBytes jb) return a.Read().AsSpan().SequenceEqual(b.Read());
        using var window = _js.WindowThis;
        using var crypto = window!.Crypto;
        using var subtle = crypto.Subtle;
        using var da = await subtle.Digest("SHA-256", ja.Data);
        using var db = await subtle.Digest("SHA-256", jb.Data);
        using var ua = new Uint8Array(da);
        using var ub = new Uint8Array(db);
        return ((byte[])ua).AsSpan().SequenceEqual((byte[])ub);
    }

    public async Task<IReadOnlyList<string>> ListInputImagesAsync()
    {
        await _example;
        return _inputs.List();
    }

    public Task<IReadOnlyList<string>> ListInputFoldersAsync() => Task.FromResult(_inputs.Folders());

    public Task<IReadOnlyList<string>> ListOutputFilesAsync() =>
        Task.FromResult<IReadOnlyList<string>>([.. _results.FilesNewestFirst("output").Select(n => n + " [output]")]);
}
