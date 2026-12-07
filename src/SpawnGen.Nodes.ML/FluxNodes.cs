using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Flux2;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// FLUX.2 klein 4B (Black Forest Labs, Apache-2.0) from the library's 4-bit / 8-bit export: text to image, and picture editing or composing when reference pictures are given.
/// One node for the whole model, because the library runs its three stages (Qwen3 text encoder, flow transformer, VAE) one after the other on the GPU and streams the big two in per run.
/// </summary>
[Node(Category = "sampling", DisplayName = "FLUX.2 Klein")]
public sealed class Flux2Klein
{
    internal const string Repo = "LostBeard/FLUX.2-klein-4B-q4-ILGPU";

    public static string[] Weights() => ["4-bit", "8-bit"];

    /// <summary>
    /// Draws <paramref name="batchSize"/> pictures of the prompt (seeds <paramref name="seed"/>, +1, ...). With <paramref name="referenceImages"/> (up to 10) the prompt says what to do with them
    /// ("give the knight a red plume") and the picture takes the first one's proportions; width and height are then ignored. The klein model is distilled for 4 steps.
    /// </summary>
    public async Task<ImageBatch> ExecuteAsync(NodeContext context, IServiceProvider services,
        [Input(Multiline = true)] string prompt = "",
        [Input(Min = 64, Max = 2048, Step = 16)] int width = 512,
        [Input(Min = 64, Max = 2048, Step = 16)] int height = 512,
        [Input(Min = 1, Max = 16)] int steps = 4,
        long seed = 0,
        [Input(Min = 1, Max = 16)] int batchSize = 1,
        [Input(OptionsProvider = nameof(Weights))] string weights = "4-bit",
        ImageBatch? referenceImages = null)
    {
        if (string.IsNullOrWhiteSpace(prompt)) throw new ArgumentException("The prompt is empty.", nameof(prompt));
        if (width % 16 != 0 || height % 16 != 0) throw new ArgumentException($"FLUX.2 needs sides that are multiples of 16, got {width}x{height}.");
        int bits = weights == "8-bit" ? 8 : 4;
        var runtime = await GpuHelpers.RuntimeAsync(services);
        var pipeline = await runtime.GetOrLoadPipelineAsync($"flux2:{Repo}:{bits}", async () =>
        {
            string? last = null;
            var p = await Flux2Pipeline.CreateAsync(runtime.Accelerator, runtime.ModelSource, Repo, 512, (stage, pct) =>
            {
                if (stage != last) { last = stage; context.Status($"Loading FLUX.2 Klein: {stage}"); }
            }, context.CancellationToken, bits);
            p.KeepTransformerResident = true;
            return p;
        });

        if (referenceImages is not null && referenceImages.Batch > Flux2Pipeline.MaxReferences)
            throw new ArgumentException($"At most {Flux2Pipeline.MaxReferences} reference pictures, got {referenceImages.Batch}.");
        var owned = new List<IDisposable>();
        using var release = new DisposeAll(owned);
        var references = await FluxPictures.ReferencesAsync(referenceImages, runtime.Accelerator, owned);

        var request = new Flux2Request
        {
            Prompt = prompt,
            Width = references is null ? width : 0,
            Height = references is null ? height : 0,
            Steps = steps,
            References = references,
            DeviceImage = true,
            Progress = (stage, step, total) =>
            {
                context.CancellationToken.ThrowIfCancellationRequested();
                context.Status($"FLUX.2 Klein: {stage} {step}/{total}");
            },
        };
        var seeds = Enumerable.Range(0, batchSize).Select(i => (int)((seed + i) & 0x7fffffff)).ToArray();
        int done = 0;
        context.Progress(0, batchSize);
        var images = await pipeline.RunManyAsync(request, seeds, (_, _) => { context.Progress(++done, batchSize); return Task.CompletedTask; });
        await runtime.Accelerator.SynchronizeAsync();   // the reference copies are disposed on return
        return await FluxPictures.ImagesAsync(images, runtime.Accelerator);
    }
}

/// <summary>
/// FLUX 3 Image Klein 5.6B (Black Forest Labs, FLUX Kommunity License: non-commercial) from the library's 4-bit / 8-bit export: 16 steps, trained on full scene captions
/// (a few sentences describing subject, setting, light and style do far better than a short phrase), up to 10 reference pictures to edit or combine.
/// </summary>
[Node(Category = "sampling", DisplayName = "FLUX 3 Klein")]
public sealed class Flux3Klein
{
    const string Repo = "LostBeard/flux-3-image-klein-q4-ILGPU";

    public static string[] Weights() => ["4-bit", "8-bit"];

    public async Task<ImageBatch> ExecuteAsync(NodeContext context, IServiceProvider services,
        [Input(Multiline = true)] string caption = "",
        [Input(Min = 64, Max = 2048, Step = 16)] int width = 512,
        [Input(Min = 64, Max = 2048, Step = 16)] int height = 512,
        [Input(Min = 1, Max = 64)] int steps = 16,
        long seed = 0,
        [Input(Min = 1, Max = 16)] int batchSize = 1,
        [Input(OptionsProvider = nameof(Weights))] string weights = "4-bit",
        ImageBatch? referenceImages = null)
    {
        if (string.IsNullOrWhiteSpace(caption)) throw new ArgumentException("The caption is empty.", nameof(caption));
        if (width % 16 != 0 || height % 16 != 0) throw new ArgumentException($"FLUX 3 needs sides that are multiples of 16, got {width}x{height}.");
        int bits = weights == "8-bit" ? 8 : 4;
        var runtime = await GpuHelpers.RuntimeAsync(services);
        var pipeline = await runtime.GetOrLoadPipelineAsync($"flux3:{Repo}:{bits}", async () =>
        {
            string? last = null;
            var p = await SpawnDev.ILGPU.ML.Flux3.Flux3Pipeline.CreateAsync(runtime.Accelerator, runtime.ModelSource, Repo, (stage, pct) =>
            {
                if (stage != last) { last = stage; context.Status($"Loading FLUX 3 Klein: {stage}"); }
            }, context.CancellationToken, bits);
            p.KeepTransformerResident = true;
            return p;
        });

        if (referenceImages is not null && referenceImages.Batch > SpawnDev.ILGPU.ML.Flux3.Flux3Pipeline.MaxReferences)
            throw new ArgumentException($"At most {SpawnDev.ILGPU.ML.Flux3.Flux3Pipeline.MaxReferences} reference pictures, got {referenceImages.Batch}.");
        var owned = new List<IDisposable>();
        using var release = new DisposeAll(owned);
        var references = await FluxPictures.ReferencesAsync(referenceImages, runtime.Accelerator, owned);

        var images = new List<Flux2Image>();
        context.Progress(0, batchSize);
        for (int i = 0; i < batchSize; i++)
        {
            context.CancellationToken.ThrowIfCancellationRequested();
            int run = i;
            images.Add(await pipeline.RunAsync(new SpawnDev.ILGPU.ML.Flux3.Flux3Request
            {
                Caption = caption, Seed = (int)((seed + i) & 0x7fffffff), Width = references is null ? width : 0, Height = references is null ? height : 0,
                Steps = steps, References = references, DeviceImage = true,
                Progress = (stage, step, total) =>
                {
                    context.CancellationToken.ThrowIfCancellationRequested();
                    context.Status($"FLUX 3 Klein {run + 1}/{batchSize}: {stage} {step}/{total}");
                },
            }));
            context.Progress(i + 1, batchSize);
        }

        await runtime.Accelerator.SynchronizeAsync();   // the reference copies are disposed on return
        return await FluxPictures.ImagesAsync(images, runtime.Accelerator);
    }
}

/// <summary>
/// FLUX.2 / FLUX 3 pictures on the device (ML 5.8.59; TJ 2026-12-07: no bulk data through the .NET heap): the references go in as device views
/// (Flux2ReferenceImage.FromDevice: ComfyUI's IMAGE [H, W, 3] 0..1; an RGBA or grey picture made RGB in a kernel first), and the pictures come
/// out as device buffers (DeviceImage), one buffer per picture as the parts of the IMAGE batch. Before, both went through 8-bit bytes and a
/// .NET pixel loop.
/// </summary>
static class FluxPictures
{
    public static async Task<IReadOnlyList<Flux2ReferenceImage>?> ReferencesAsync(ImageBatch? pictures, ILGPU.Runtime.Accelerator accelerator, List<IDisposable> owned)
    {
        if (pictures is null) return null;
        long pixels = (long)pictures.Width * pictures.Height;
        var list = new List<Flux2ReferenceImage>();
        foreach (var (_, items, view) in await pictures.DevicePartsAsync(accelerator))
            for (int i = 0; i < items; i++)
            {
                var one = view.SubView(i * pixels * pictures.Channels, pixels * pictures.Channels);
                if (pictures.Channels != 3)
                {
                    var rgb = accelerator.Allocate1D<float>(pixels * 3);
                    owned.Add(rgb);
                    ImageKernels.ToRgb(accelerator, one, pictures.Channels, rgb.View);
                    one = rgb.View;
                }
                list.Add(Flux2ReferenceImage.FromDevice(one, pictures.Width, pictures.Height));
            }
        return list;
    }

    /// <summary>
    /// The pictures as one IMAGE batch: copied on the device into one buffer when the batch fits one (what most device nodes read), else each
    /// picture's buffer taken over as one part.
    /// </summary>
    public static async Task<ImageBatch> ImagesAsync(IReadOnlyList<Flux2Image> images, ILGPU.Runtime.Accelerator accelerator)
    {
        try
        {
            var parts = images.Select(i => i.TakeDeviceImage() ?? throw new InvalidOperationException("The pipeline returned no device picture (DeviceImage was not set).")).ToList();
            int h = images[0].Height, w = images[0].Width;
            long item = (long)h * w * 3;
            if (parts.Count == 1 || item * parts.Count * sizeof(float) > accelerator.MaxBufferLengthInBytes)
                return ImageBatch.FromDeviceParts(h, w, 3, parts);
            var one = accelerator.Allocate1D<float>(item * parts.Count);
            for (int i = 0; i < parts.Count; i++) one.View.SubView(i * item, item).CopyFrom(parts[i].View.SubView(0, item));
            await accelerator.SynchronizeAsync();   // the copies must finish before the parts are freed (WebGPU batches, Wasm queues)
            foreach (var p in parts) p.Dispose();
            return ImageBatch.FromDevice(parts.Count, h, w, 3, one);
        }
        finally { foreach (var i in images) i.Dispose(); }
    }
}
