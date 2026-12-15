using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.StableDiffusion;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// A checkpoint as an Optimum-style ONNX export (text_encoder, unet, vae_decoder, vae_encoder folders), run by the library's ONNX graph executor.
/// The sub-models have fixed shapes (batch 1, 77 tokens, 64x64 latent); the UNet and VAE are recompiled for other sizes by the session on first run.
/// </summary>
internal sealed class OnnxCheckpointModels : ICheckpointModels
{
    readonly MlRuntime _runtime;
    readonly string _repoId;
    readonly object _encoderGate = new();
    Task<InferenceSession>? _vaeEncoder;

    OnnxCheckpointModels(MlRuntime runtime, string repoId, InferenceSession textEncoder, InferenceSession unet, InferenceSession vae, int textWidth)
    {
        _runtime = runtime;
        _repoId = repoId;
        TextEncoder = textEncoder;
        Unet = unet;
        Vae = vae;
        TextWidth = textWidth;
    }

    public InferenceSession TextEncoder { get; }
    public InferenceSession Unet { get; }
    public InferenceSession Vae { get; }
    public int TextWidth { get; }
    /// <summary>The exports SpawnGen knows are SD 1.x (CLIP-L, 768 wide) or SD 2.x (OpenCLIP-H, 1024: SD 2.1, SD-Turbo), all eps-prediction.</summary>
    public SdFamily Family => TextWidth == 1024 ? SdFamily.SD2 : SdFamily.SD1;
    public PredictionType Prediction => PredictionType.Eps;

    public async Task<TextEncoding> EncodeAsync(int[] ids, int[]? ids2, int? layer, CancellationToken cancellationToken)
    {
        // The export's text encoder ends at the layer the model was trained with (diffusers drops SD 2.x's last layer): it cannot read another one.
        int defaultLayer = Family == SdFamily.SD1 ? -1 : -2;
        if (layer is { } l && l != defaultLayer)
            throw new NotSupportedException($"This ONNX checkpoint's text encoder only gives CLIP layer {defaultLayer}; CLIP Set Last Layer {l} needs the model as a .safetensors checkpoint.");
        ids = ClipPadding.Pad(ids, ClipPadding.ForTextWidth(TextWidth));
        var acc = _runtime.Accelerator;
        var (buf, tokens) = GpuHelpers.Upload(acc, ids.Select(t => (float)t).ToArray(), [1, ids.Length]);
        using (buf)
        {
            var outputs = await TextEncoder.RunAsync(new Dictionary<string, Tensor> { [TextEncoder.InputNames[0]] = tokens });
            var embeddings = outputs[TextEncoder.OutputNames[0]];
            int count = embeddings.Shape.Aggregate(1, (x, y) => x * y);
            return new TextEncoding(await GpuHelpers.ReadAsync(acc, embeddings, count), embeddings.Shape.ToArray(), null);
        }
    }

    public UNetRun BeginRun(Accelerator accelerator) => new Run(Unet, accelerator);

    // An ONNX export has no weights SpawnGen can patch: LoRAs and merges need a .safetensors checkpoint.
    SpawnDev.ILGPU.ML.StableDiffusion.SdUNet? ICheckpointModels.UNet => null;
    SpawnDev.ILGPU.ML.StableDiffusion.SdTextEncoder? ICheckpointModels.TextEncoder => null;
    SpawnDev.ILGPU.ML.StableDiffusion.SdVae? ICheckpointModels.Vae => null;
    SpawnDev.ILGPU.ML.StableDiffusion.SdCheckpoint? ICheckpointModels.File => null;
    SpawnDev.ILGPU.ML.Hub.IModelSource ICheckpointModels.Source => _runtime.ModelSource;

    sealed class Run(InferenceSession unet, Accelerator acc) : UNetRun
    {
        readonly Dictionary<CondEntry, (MemoryBuffer1D<float, Stride1D.Dense> Buffer, Tensor Tensor)> _uploaded = new(ReferenceEqualityComparer.Instance);
        // ?unetcapture=1: one capture for the run's input shapes. A second shape (a longer prompt's embeddings) drops it and the run stays eager:
        // a normal run of the session between replays would recycle the captured buffers (SpawnDev.ILGPU.ML: capture once, replay many).
        SpawnDev.ILGPU.ML.Graph.SessionGraphCapture? _capture;
        string? _captureShapes;
        bool _captureOff;

        public override async Task<float[]> PredictAsync(float[] input, int h, int w, float timestep, CondEntry entry, IReadOnlyList<ControlCall>? controls,
            UNetOptions options, float[]? concat, CancellationToken cancellationToken)
        {
            if (controls is { Count: > 0 })
                throw new NotSupportedException("ControlNets steer single-file checkpoints; this is an ONNX export. Load the model as a .safetensors checkpoint.");
            if (!options.IsNone)
                throw new NotSupportedException("UNet patches (FreeU, PAG, SAG, HyperTile, deep shrink, ToMe) work on single-file checkpoints; this is an ONNX export. Load the model as a .safetensors checkpoint.");
            if (!_uploaded.TryGetValue(entry, out var cond))
                _uploaded[entry] = cond = GpuHelpers.Upload(acc, entry.Embeddings, entry.Shape);
            var (sampleBuf, sampleTensor) = GpuHelpers.Upload(acc, input, [1, Checkpoint.LatentChannels, h, w]);
            var (tBuf, tTensor) = GpuHelpers.Upload(acc, [timestep], [1]);
            using (sampleBuf)
            using (tBuf)
            {
                var inputs = new Dictionary<string, Tensor>
                {
                    [unet.InputNames[0]] = sampleTensor,
                    [unet.InputNames[1]] = tTensor,
                    [unet.InputNames[2]] = cond.Tensor,
                };
                var clock = System.Diagnostics.Stopwatch.StartNew();
                Dictionary<string, Tensor> outputs;
                var shapes = string.Join(";", inputs.Values.Select(t => string.Join("x", t.Shape)));
                // ?unetts=N: the Nth call from now runs eagerly with per-dispatch timestamps (the capture is left as it is for the other calls)
                MlDiagnostics.TimestampCollector? unetTimes = null;
                if (MlDiagnostics.UNetTimestampsAtCall > 0 && OperatingSystem.IsBrowser() && --MlDiagnostics.UNetTimestampsAtCall == 0)
                    unetTimes = MlDiagnostics.TimestampCollector.Start(acc, $"UNet call {shapes}", periodic: false);
                if (unetTimes is not null) outputs = await unet.RunAsync(inputs);
                else if (MlDiagnostics.CaptureUNet && OperatingSystem.IsBrowser() && !_captureOff && (_captureShapes is null || _captureShapes == shapes))
                {
                    _captureShapes = shapes;
                    _capture ??= new SpawnDev.ILGPU.ML.Graph.SessionGraphCapture(unet, acc) { KeepDrains = true };
                    outputs = await _capture.RunAsync(inputs);
                }
                else
                {
                    if (_capture is not null) { _capture.Dispose(); _capture = null; _captureOff = true; }
                    outputs = await unet.RunAsync(inputs);
                }
                long runMs = clock.ElapsedMilliseconds;
                var noise = await GpuHelpers.ReadAsync(acc, outputs[unet.OutputNames[0]], input.Length);
                if (MlDiagnostics.UNetWall)
                    Console.WriteLine($"[unetwall] call {++MlDiagnostics.UNetWallCalls} {shapes}: run {runMs} ms, read {clock.ElapsedMilliseconds - runMs} ms, total {clock.ElapsedMilliseconds} ms");
                if (unetTimes is not null) await unetTimes.StopAsync(MlDiagnostics.UNetTimestampKernels);
                if (MlDiagnostics.ProfileNextUNetCall)
                {
                    MlDiagnostics.ProfileNextUNetCall = false;
                    Console.WriteLine($"[unetprofile] one call, {string.Join("x", sampleTensor.Shape)}: {clock.ElapsedMilliseconds} ms run + read");
                    try
                    {
                        if (MlDiagnostics.ReplayCheck)
                        {
                            // latent B: A with a different, deterministic perturbation, so the two calls' outputs differ (the check is not vacuous)
                            var other = (float[])input.Clone();
                            var random = new Random(7);
                            for (int i = 0; i < other.Length; i++) other[i] += (float)(random.NextDouble() - 0.5);
                            var (bBuf, bTensor) = GpuHelpers.Upload(acc, other, [1, Checkpoint.LatentChannels, h, w]);
                            using (bBuf)
                            {
                                var inputsB = new Dictionary<string, Tensor>(inputs) { [unet.InputNames[0]] = bTensor };
                                var eagerB = await GpuHelpers.ReadAsync(acc, (await unet.RunAsync(inputsB))[unet.OutputNames[0]], input.Length);
                                using var check = new SpawnDev.ILGPU.ML.Graph.SessionGraphCapture(unet, acc) { KeepDrains = true };
                                async Task<float[]> Captured(Dictionary<string, Tensor> x) => await GpuHelpers.ReadAsync(acc, (await check.RunAsync(x))[unet.OutputNames[0]], input.Length);
                                static int Differ(float[] a, float[] b) { int n = 0; for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) n++; return n; }
                                var capA = await Captured(inputs);    // the capture run
                                var repA = await Captured(inputs);    // replays, A then B then A again
                                var repB = await Captured(inputsB);
                                var repA2 = await Captured(inputs);
                                Console.WriteLine($"[unetprofile] replay check ({check.CaptureStatus}, replayed {check.LastRunReplayed}), {input.Length} values each: "
                                    + $"eager A vs eager B differ {Differ(noise, eagerB)}; capture run A vs eager A {Differ(capA, noise)}; replay A {Differ(repA, noise)}; "
                                    + $"replay B vs eager B {Differ(repB, eagerB)}; replay A again {Differ(repA2, noise)}");
                            }
                            return noise;
                        }
                        if (MlDiagnostics.PlainReplayOnly)
                        {
                            using var plain = new SpawnDev.ILGPU.ML.Graph.SessionGraphCapture(unet, acc) { KeepDrains = MlDiagnostics.PlainReplayKeepDrains };
                            for (int i = 0; i < 3; i++)
                            {
                                var t = System.Diagnostics.Stopwatch.StartNew();
                                var o = await plain.RunAsync(inputs);
                                await GpuHelpers.ReadAsync(acc, o[unet.OutputNames[0]], input.Length);
                                Console.WriteLine($"[unetprofile] plain (KeepDrains {MlDiagnostics.PlainReplayKeepDrains}) {(i == 0 ? "capture" : "replay")} {i}: {t.ElapsedMilliseconds} ms, {plain.CaptureStatus}, replayed {plain.LastRunReplayed}, split {plain.LastReplaySplit}, pinned {plain.CapturePinnedBytes / 1048576.0:F0} MB");
                            }
                            return noise;
                        }
                        using var capture = new SpawnDev.ILGPU.ML.Graph.SessionGraphCapture(unet, acc) { KeepDrains = true };
                        await capture.RunAsync(inputs);   // capture
                        await capture.RunAsync(inputs);   // a replay, so the profiled one is warm
                        Console.WriteLine($"[unetprofile] capture: {capture.CaptureStatus}, {capture.DispatchCount} dispatches");
                        string? profile = capture.ProfileReplayAsync() is { } profiling ? await profiling : null;   // the library annotates the Task as nullable
                        Console.WriteLine($"[unetprofile] {profile ?? "null (no WebGPU plan or no timestamp-query)"}");
                    }
                    catch (Exception e) { Console.WriteLine($"[unetprofile] failed: {e.GetType().Name}: {e.Message}"); }
                }
                return noise;
            }
        }

        public override void Dispose()
        {
            foreach (var (buf, _) in _uploaded.Values) buf.Dispose();
            _uploaded.Clear();
            _capture?.Dispose();
            _capture = null;
        }
    }

    public async Task<float[]> DecodeAsync(float[] latent, int h, int w, CancellationToken cancellationToken)
    {
        var acc = _runtime.Accelerator;
        var (buf, tensor) = GpuHelpers.Upload(acc, latent, [1, Checkpoint.LatentChannels, h, w]);
        using (buf)
        {
            var outputs = await Vae.RunAsync(new Dictionary<string, Tensor> { [Vae.InputNames[0]] = tensor });
            var picture = await GpuHelpers.ReadAsync(acc, outputs[Vae.OutputNames[0]], 3 * h * 8 * w * 8);
            ReleaseVaeWorkingMemory(h, w);
            return picture;
        }
    }

    public bool DecodesOnDevice => true;

    /// <summary>
    /// The VAE runs once a prompt, so its pool's planned reuse never engages and its size buckets keep every activation of the decode: at
    /// 768x768 about 6 GB stays allocated after the decode (measured 2026-12-12 on the RTX 2060: the card at 11.8 of 12 GB from the first
    /// decode on, and every later prompt slower). After the picture is copied out, the decoder's free buffers go back to the device
    /// (SpawnDev.ILGPU.ML's GraphExecutor.ReleaseWorkingMemory: pending work is flushed first, weights and live tensors stay); the next
    /// decode allocates again, which costs far less than holding them. The UNet keeps its pool (it runs every step).
    /// </summary>
    void ReleaseVaeWorkingMemory(int h, int w)
    {
        if (!MlDiagnostics.ReleaseVaePool) return;
        long freed = Vae.Executor.ReleaseWorkingMemory();
        if (MlDiagnostics.StageLog) Console.WriteLine($"[vae] {w * 8}x{h * 8} decode: released {freed / 1048576} MB of working memory");
    }

    /// <summary>The ONNX VAE on the device: the latent view goes in as it is, the picture is copied (x 1, exact) out of the session's pooled output.</summary>
    public async Task DecodeOnDeviceAsync(ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense> latent, int h, int w, ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense> image,
        CancellationToken cancellationToken = default)
    {
        var outputs = await Vae.RunAsync(new Dictionary<string, Tensor> { [Vae.InputNames[0]] = new Tensor(latent, [1, Checkpoint.LatentChannels, h, w]) });
        int count = 3 * h * 8 * w * 8;
        GpuHelpers.CopyOut(_runtime.Accelerator, outputs[Vae.OutputNames[0]], image.SubView(0, count), count);
        ReleaseVaeWorkingMemory(h, w);
    }

    public async Task<float[]> EncodeImageAsync(float[] image, int H, int W, CancellationToken cancellationToken)
    {
        var acc = _runtime.Accelerator;
        var session = await GetVaeEncoderAsync();
        var (buf, tensor) = GpuHelpers.Upload(acc, image, [1, 3, H, W]);
        using (buf)
        {
            var outputs = await session.RunAsync(new Dictionary<string, Tensor> { [session.InputNames[0]] = tensor });
            return await GpuHelpers.ReadAsync(acc, outputs[session.OutputNames[0]], Checkpoint.LatentChannels * (H / 8) * (W / 8));
        }
    }

    /// <summary>The VAE encoder (pixels to latents), loaded on first use: text-to-image never needs it.</summary>
    Task<InferenceSession> GetVaeEncoderAsync()
    {
        lock (_encoderGate)
            return _vaeEncoder ??= LoadVaeEncoderAsync();
    }

    async Task<InferenceSession> LoadVaeEncoderAsync()
    {
        await using var m = await _runtime.ModelSource.OpenAsync(_repoId, "vae_encoder/model.onnx");
        var session = await InferenceSession.CreateFromOnnxStreamAsync(_runtime.Accelerator, m,
            inputShapes: new Dictionary<string, int[]> { ["sample"] = [1, 3, 512, 512] });
        session.CacheShapeReadbacks = false; // the encoder is run at whatever size the picture has
        // These exports sample the posterior inside the graph (a RandomNormalLike node; the output is "latent_sample"), so two encodes
        // of one picture differed in nearly every latent value by about 1e-2 and image to image was not repeatable for a fixed seed
        // (found 2026-11-26; ComfyUI's VAE Encode gives the same latent every time). At the mean the encode is the posterior mean.
        session.RandomAtMean = true;
        return session;
    }

    /// <summary>The files a checkpoint folder's load opens (ModelIdentity names a hive skill by them).</summary>
    internal static IEnumerable<string> Files(MlRuntime.CheckpointInfo info)
    {
        yield return TextEncoderFile;
        yield return UnetFile;
        if (info.UnetExternalData is { } data) yield return data;
        yield return VaeDecoderFile;
    }

    const string TextEncoderFile = "text_encoder/model.onnx", UnetFile = "unet/model.onnx", VaeDecoderFile = "vae_decoder/model.onnx";

    internal static async Task<OnnxCheckpointModels> LoadAsync(MlRuntime runtime, string repoId, MlRuntime.CheckpointInfo info, Action<string, int>? onProgress)
    {
        var source = runtime.ModelSource;
        var acc = runtime.Accelerator;
        onProgress?.Invoke("text_encoder", 0);
        InferenceSession? te = null, unet = null, vae = null;
        // A load that fails part way (a download refused, a lost device) disposes the sessions it already built: left to the finalizer, their
        // GPU buffers are released at a later GC while a queued upload may still name them, breaking the NEXT run (Tuvok 2026-12-15).
        try
        {
        await using (var m = await source.OpenAsync(repoId, TextEncoderFile))
            te = await InferenceSession.CreateFromOnnxStreamAsync(acc, m,
                onProgress: (s, p) => onProgress?.Invoke($"text_encoder:{s}", p),
                inputShapes: new Dictionary<string, int[]> { ["input_ids"] = [1, Checkpoint.TokenCount] });
        onProgress?.Invoke("unet", 0);
        await using var unetData = info.UnetExternalData is null ? null : await source.OpenAsync(repoId, info.UnetExternalData);
        await using (var m = await source.OpenAsync(repoId, UnetFile))
            unet = await InferenceSession.CreateFromOnnxStreamAsync(acc, m, externalDataStream: unetData,
                onProgress: (s, p) => onProgress?.Invoke($"unet:{s}", p),
                inputShapes: new Dictionary<string, int[]>
                {
                    ["sample"] = [1, Checkpoint.LatentChannels, 64, 64],
                    ["timestep"] = [1],
                    ["encoder_hidden_states"] = [1, Checkpoint.TokenCount, info.TextWidth],
                });
        onProgress?.Invoke("vae_decoder", 0);
        await using (var m = await source.OpenAsync(repoId, VaeDecoderFile))
            vae = await InferenceSession.CreateFromOnnxStreamAsync(acc, m,
                onProgress: (s, p) => onProgress?.Invoke($"vae_decoder:{s}", p),
                inputShapes: new Dictionary<string, int[]> { ["latent_sample"] = [1, Checkpoint.LatentChannels, 64, 64] });
        }
        catch
        {
            vae?.Dispose(); unet?.Dispose(); te?.Dispose();
            throw;
        }

        // Shapes are fixed across runs, so later runs can serve shape-constant readbacks from a CPU cache.
        te.CacheShapeReadbacks = true;
        unet.CacheShapeReadbacks = true;
        vae.CacheShapeReadbacks = true;
        onProgress?.Invoke("done", 100);
        return new OnnxCheckpointModels(runtime, repoId, te, unet, vae, info.TextWidth);
    }

    public void Dispose()
    {
        TextEncoder.Dispose();
        Unet.Dispose();
        Vae.Dispose();
        if (_vaeEncoder is { IsCompletedSuccessfully: true }) _vaeEncoder.Result.Dispose();
    }
}
