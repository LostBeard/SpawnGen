using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Png;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// Save Image's PNG on the GPU (AGENTS.md rule 4): the picture becomes RGBA8 in <see cref="ImageKernels.ToRgba8"/> (ComfyUI's truncation) and
/// Codecs' PNG encoder writes the file into a device buffer; the text chunks (the prompt, the workflow) are the only host-built bytes.
/// </summary>
public sealed class GpuPictureEncoder(IServiceProvider services) : IPictureEncoder
{
    static readonly ConditionalWeakTable<Accelerator, PngEncoderGpu> Encoders = new();

    public async Task<(MemoryBuffer1D<byte, Stride1D.Dense> File, long Length)?> EncodePngAsync(ImageBatch images, int index, IReadOnlyDictionary<string, string>? text)
    {
        if (images.Channels is not (3 or 4)) return null;
        var accelerator = (await GpuHelpers.RuntimeAsync(services)).Accelerator;
        int w = images.Width, h = images.Height, ch = images.Channels;
        long pixels = (long)w * h;
        var clock = MlRuntime.ReportWarmUps ? System.Diagnostics.Stopwatch.StartNew() : null;   // ?nodetimes=1: where a save's time goes
        MemoryBuffer1D<int, Stride1D.Dense>? rgba = null;
        ArrayView1D<byte, Stride1D.Dense> bytes;
        // a clip held as packed RGBA8 (LTX's DeviceRgbaFrames, in ComfyUI's truncation): the picture's bytes as they are
        var packed = images.DeviceAccelerator == accelerator ? images.PackedRgbaParts?.FirstOrDefault(p => index < p.FirstItem + p.Items) : null;
        if (packed is { Items: > 0 } part) bytes = part.View.SubView((index - part.FirstItem) * pixels, pixels).BaseView.Cast<byte>();
        else
        {
            var picture = await images.ItemViewAsync(accelerator, index);   // one picture, also of a batch held in parts
            rgba = accelerator.Allocate1D<int>(pixels);
            ImageKernels.ToRgba8(accelerator, picture, ch, rgba.View);
            bytes = rgba.View.BaseView.Cast<byte>();
        }
        using var ownedRgba = rgba;
        double toRgba = 0;
        if (clock is not null) { await accelerator.SynchronizeAsync(); toRgba = clock.Elapsed.TotalMilliseconds; }
        var options = new PngEncodeOptions
        {
            ColorMode = ch == 3 ? PngColorMode.Rgb : PngColorMode.Rgba, // never Auto: Pillow writes RGB / RGBA for ComfyUI, even for a grey picture
            TextChunks = text,
        };
        var file = accelerator.Allocate1D<byte>(PngEncoderGpu.GetMaxEncodedSize(w, h, options));
        try
        {
            var encoder = Encoders.GetValue(accelerator, a => new PngEncoderGpu(a));
            int length = await encoder.EncodeAsync(bytes, w, h, file.View, options);
            if (clock is not null)
                Console.WriteLine($"[png] picture {index}: {w}x{h}, RGBA {toRgba:0} ms, encode {clock.Elapsed.TotalMilliseconds - toRgba:0} ms, {length / 1024} KB, text {text?.Sum(t => t.Value.Length) ?? 0} chars");
            return (file, length);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }
}
