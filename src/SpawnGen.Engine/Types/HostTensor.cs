using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

using SpawnGen.Engine.Nodes;

namespace SpawnGen.Engine.Types;

/// <summary>
/// A dense float32 tensor (IMAGE, LATENT, MASK) held on the host (<see cref="Data"/>), on an accelerator (<see cref="View"/>: an owned ILGPU buffer),
/// or both. AGENTS.md rule 4 (TJ, 2026-11-19): a GPU node's output stays on the GPU and the next GPU node takes it there; only a host node's inputs
/// are copied to the host, once (the executor awaits <see cref="ToHostAsync"/> before a node not marked <see cref="Nodes.DeviceTensorsAttribute"/>
/// runs). A tensor is not changed after the node that made it returns it. <see cref="Dispose"/> frees the device buffer (the result cache does when
/// no entry holds the tensor any more).
/// </summary>
public class HostTensor : IDisposable
{
    float[]? _data;
    MemoryBuffer1D<float, Stride1D.Dense>? _device;
    // a tensor too big for one device buffer: consecutive buffers of whole items (axis 0), in order (then _device is null)
    MemoryBuffer1D<float, Stride1D.Dense>[]? _parts;
    int[]? _partItems;
    // an IMAGE held as packed RGBA8 frames (one int per pixel; SpawnDev.ILGPU.ML's DeviceRgbaParts): a quarter of the float frames' memory, so a
    // big clip's decode plans far fewer tiles (2026-12-10, TJ's LTX 1344x960 x 257: 3,080 tiles with float frames). The savers read it as it
    // is; a node that needs float values gets them unpacked once (byte / 255) on first use, and both forms are kept from then on
    MemoryBuffer1D<int, Stride1D.Dense>[]? _rgba;
    int[]? _rgbaItems;
    Task? _toHost;
    bool _disposed;

    public HostTensor(int[] shape, float[]? data = null)
    {
        Shape = shape;
        Length = CheckedLength(shape);
        _data = data ?? new float[Length];
        if (_data.Length != Length)
            throw new ArgumentException($"Data length {_data.Length} does not match shape [{string.Join(",", shape)}].", nameof(data));
    }

    /// <summary>A tensor whose values are in <paramref name="device"/> (owned from now on: disposed with the tensor).</summary>
    protected HostTensor(int[] shape, MemoryBuffer1D<float, Stride1D.Dense> device)
    {
        Shape = shape;
        Length = CheckedLength(shape);
        if (device.Length < Length)
            throw new ArgumentException($"The device buffer holds {device.Length} values; shape [{string.Join(",", shape)}] needs {Length}.", nameof(device));
        _device = device;
    }

    /// <summary>
    /// A tensor whose values are in several device buffers (owned from now on), each holding whole items along the first axis (a video's frames),
    /// in order: a clip larger than the device's largest single buffer (TJ, 2026-12-07: LTX-Video at 1344x960 x 185 frames is 2.86 GB of frames,
    /// past WebGPU's 2 GB). <paramref name="itemsPerPart"/> gives each buffer's item count.
    /// </summary>
    protected HostTensor(int[] shape, IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>> parts, IReadOnlyList<int> itemsPerPart)
    {
        Shape = shape;
        Length = CheckedLength(shape);
        if (parts.Count == 0 || parts.Count != itemsPerPart.Count) throw new ArgumentException("Give one item count per part, and at least one part.", nameof(itemsPerPart));
        if (itemsPerPart.Sum() != shape[0]) throw new ArgumentException($"The parts hold {itemsPerPart.Sum()} items; shape [{string.Join(",", shape)}] has {shape[0]}.", nameof(itemsPerPart));
        long item = ItemLength;
        for (int i = 0; i < parts.Count; i++)
            if (parts[i].Length < item * itemsPerPart[i])
                throw new ArgumentException($"Part {i} holds {parts[i].Length} values; its {itemsPerPart[i]} item(s) need {item * itemsPerPart[i]}.", nameof(parts));
        if (parts.Count == 1) _device = parts[0];
        else { _parts = [.. parts]; _partItems = [.. itemsPerPart]; }
    }

    /// <summary>
    /// A 3-channel IMAGE whose pixels are packed RGBA8 in consecutive device buffers of whole items (owned from now on); see
    /// <see cref="PackedRgbaParts"/>.
    /// </summary>
    protected HostTensor(int[] shape, IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>> rgbaParts, IReadOnlyList<int> itemsPerPart)
    {
        Shape = shape;
        Length = CheckedLength(shape);
        if (shape.Length != 4 || shape[3] != 3) throw new ArgumentException("Packed RGBA frames make a 3-channel IMAGE [n, h, w, 3].", nameof(shape));
        if (rgbaParts.Count == 0 || rgbaParts.Count != itemsPerPart.Count) throw new ArgumentException("Give one item count per part, and at least one part.", nameof(itemsPerPart));
        if (itemsPerPart.Sum() != shape[0]) throw new ArgumentException($"The parts hold {itemsPerPart.Sum()} items; shape [{string.Join(",", shape)}] has {shape[0]}.", nameof(itemsPerPart));
        long pixels = (long)shape[1] * shape[2];
        for (int i = 0; i < rgbaParts.Count; i++)
            if (rgbaParts[i].Length < pixels * itemsPerPart[i])
                throw new ArgumentException($"Part {i} holds {rgbaParts[i].Length} pixels; its {itemsPerPart[i]} item(s) need {pixels * itemsPerPart[i]}.", nameof(rgbaParts));
        _rgba = [.. rgbaParts]; _rgbaItems = [.. itemsPerPart];
    }

    /// <summary>
    /// The pixels as packed RGBA8 device views of whole items (first item, item count, one int per pixel, little-endian R, G, B, A), when the
    /// tensor was made from packed frames; else null. They are exactly ComfyUI's saved bytes, so a saver encodes them without a conversion.
    /// </summary>
    public IReadOnlyList<(int FirstItem, int Items, ArrayView1D<int, Stride1D.Dense> View)>? PackedRgbaParts
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_rgba is not { } parts) return null;
            long pixels = (long)Shape[1] * Shape[2];
            var list = new List<(int, int, ArrayView1D<int, Stride1D.Dense>)>();
            int first = 0;
            for (int i = 0; i < parts.Length; i++) { list.Add((first, _rgbaItems![i], parts[i].View.SubView(0, pixels * _rgbaItems[i]))); first += _rgbaItems[i]; }
            return list;
        }
    }

    /// <summary>Packed frames to float values on their own device (once): the float parts match the packed parts, item for item.</summary>
    void UnpackRgba()
    {
        if (_rgba is not { } packed || _device is not null || _parts is not null) return;
        long pixels = (long)Shape[1] * Shape[2];
        var floats = new MemoryBuffer1D<float, Stride1D.Dense>[packed.Length];
        try
        {
            for (int i = 0; i < packed.Length; i++)
            {
                var accelerator = packed[i].Accelerator;
                floats[i] = accelerator.Allocate1D<float>(pixels * 3 * _rgbaItems![i]);
                RgbaKernels.ToRgb(accelerator, packed[i].View.SubView(0, pixels * _rgbaItems[i]), floats[i].View);
            }
        }
        catch { foreach (var f in floats) f?.Dispose(); throw; }
        if (floats.Length == 1) _device = floats[0];
        else { _parts = floats; _partItems = [.. _rgbaItems!]; }
    }

    /// <summary>The values of one item (one picture of a batch, one frame of a clip).</summary>
    public long ItemLength => Shape[0] == 0 ? 0 : Length / Shape[0];

    /// <summary>Whether the device values are split over several buffers (see <see cref="DevicePartsAsync"/>); <see cref="View"/> then throws.</summary>
    public bool IsSplit => _parts is not null;

    /// <summary>
    /// The device values as consecutive whole-item views (first item, item count, view), for a node that works item by item: one view for a tensor
    /// in one buffer, one per buffer for a split one. A host tensor is uploaded first, split by the device's largest single buffer when it must be.
    /// </summary>
    public async Task<IReadOnlyList<(int FirstItem, int Items, ArrayView1D<float, Stride1D.Dense> View)>> DevicePartsAsync(Accelerator accelerator)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_rgba is { } packed && packed[0].Accelerator == accelerator) UnpackRgba();
        if (_parts is { } parts && parts[0].Accelerator == accelerator)
        {
            var list = new List<(int, int, ArrayView1D<float, Stride1D.Dense>)>();
            int first = 0;
            for (int i = 0; i < parts.Length; i++) { list.Add((first, _partItems![i], parts[i].View.SubView(0, ItemLength * _partItems[i]))); first += _partItems[i]; }
            return list;
        }
        if (_device is { } d && d.Accelerator == accelerator) return [(0, Shape[0], View)];
        if (_data is null) await ToHostAsync().ConfigureAwait(false);
        long limit = accelerator.MaxBufferLengthInBytes / sizeof(float);
        if (Length <= limit) return [(0, Shape[0], await ToDeviceAsync(accelerator).ConfigureAwait(false))];
        // too big for one buffer: upload in whole-item parts
        int perPart = (int)Math.Max(1, limit / Math.Max(1, ItemLength));
        var uploaded = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        var items = new List<int>();
        for (int first = 0; first < Shape[0]; first += perPart)
        {
            int n = Math.Min(perPart, Shape[0] - first);
            var buffer = accelerator.Allocate1D<float>(ItemLength * n);
            buffer.View.BaseView.CopyFromCPU(new ReadOnlySpan<float>(_data!, (int)(first * ItemLength), (int)(n * ItemLength)));
            uploaded.Add(buffer); items.Add(n);
        }
        DisposeDevice();
        _parts = [.. uploaded]; _partItems = [.. items];
        return await DevicePartsAsync(accelerator).ConfigureAwait(false);
    }

    /// <summary>One item's values on the device (one picture of a batch, one frame of a clip), whether the tensor is in one buffer or in parts.</summary>
    public async Task<ArrayView1D<float, Stride1D.Dense>> ItemViewAsync(Accelerator accelerator, int index)
    {
        if ((uint)index >= (uint)Shape[0]) throw new ArgumentOutOfRangeException(nameof(index), $"{this} has {Shape[0]} items.");
        foreach (var (first, items, view) in await DevicePartsAsync(accelerator).ConfigureAwait(false))
            if (index < first + items) return view.SubView((index - first) * ItemLength, ItemLength);
        throw new InvalidOperationException($"{this}: item {index} is in no part.");
    }

    void DisposeDevice()
    {
        _device?.Dispose();
        _device = null;
        if (_parts is { } parts) foreach (var p in parts) p.Dispose();
        _parts = null; _partItems = null;
    }

    static int CheckedLength(int[] shape)
    {
        var length = 1L;
        foreach (var d in shape) length *= d;
        if (length > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(shape), "Tensor is too large.");
        return (int)length;
    }

    public int[] Shape { get; }

    /// <summary>The number of values.</summary>
    public int Length { get; }

    /// <summary>
    /// The values on the host. A device-only tensor throws: a node that reads values on the host is not marked <see cref="Nodes.DeviceTensorsAttribute"/>
    /// (the executor then brings its inputs over first), or a device-aware node awaits <see cref="ToHostAsync"/> itself.
    /// </summary>
    public float[] Data => _data ?? throw new InvalidOperationException(_disposed
        ? $"{this} was disposed."
        : $"{this} is on the GPU only: await ToHostAsync() before reading Data (the executor does for nodes not marked [DeviceTensors]).");

    /// <summary>Whether the values are on the host (<see cref="Data"/> may be read).</summary>
    public bool OnHost => _data is not null;

    /// <summary>Whether the values are on an accelerator.</summary>
    public bool OnDevice => _device is not null || _parts is not null || _rgba is not null;

    /// <summary>The accelerator holding the values, or null.</summary>
    public Accelerator? DeviceAccelerator => _device?.Accelerator ?? _parts?[0].Accelerator ?? _rgba?[0].Accelerator;

    /// <summary>
    /// The values on the device (exactly <see cref="Length"/> long); throws when the tensor is not on a device (see <see cref="ToDeviceAsync"/>), or when
    /// it is split over several buffers (a node that takes such a tensor works on <see cref="DevicePartsAsync"/>).
    /// </summary>
    public ArrayView1D<float, Stride1D.Dense> View =>
        _device is { } d ? d.View.SubView(0, Length)
        : _parts is { } parts ? throw SplitError(parts.Length)
        : _rgba is not null ? throw new InvalidOperationException($"{this} is held as packed RGBA frames: await ToDeviceAsync(accelerator) or DevicePartsAsync(accelerator) for its float values.")
        : throw new InvalidOperationException($"{this} is not on a device: await ToDeviceAsync(accelerator) first.");

    InvalidOperationException SplitError(int count) => new(
        $"{this} is {(long)Length * sizeof(float) / (1 << 20)} MB, more than the GPU's largest single buffer, so it is held in {count} parts of whole frames. "
        + "This node reads it as one buffer and cannot take it yet (a node that takes such a clip works part by part).");

    /// <summary>Brings the values to the host (one copy; the device buffer stays). Does nothing when they are there already.</summary>
    public Task ToHostAsync()
    {
        if (_data is not null) return Task.CompletedTask;
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _toHost ??= CopyDownAsync();
    }

    async Task CopyDownAsync()
    {
        UnpackRgba();
        if (_parts is { } parts)
        {
            var data = new float[Length];
            long offset = 0;
            for (int i = 0; i < parts.Length; i++)
            {
                long n = ItemLength * _partItems![i];
                var piece = await parts[i].View.SubView(0, n).CopyToHostAsync().ConfigureAwait(false);
                Array.Copy(piece, 0, data, offset, n);
                offset += n;
            }
            _data = data;
            return;
        }
        var device = _device ?? throw new InvalidOperationException($"{this} has no values.");
        _data = await device.View.SubView(0, Length).CopyToHostAsync().ConfigureAwait(false);
    }

    /// <summary>
    /// The values on <paramref name="accelerator"/>: the tensor's own buffer when it is there, else one upload from the host (kept for later
    /// nodes). A tensor on another accelerator (after a lost device) is brought to the host first.
    /// </summary>
    public async Task<ArrayView1D<float, Stride1D.Dense>> ToDeviceAsync(Accelerator accelerator)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_rgba is { } packed && packed[0].Accelerator == accelerator) UnpackRgba();
        if (_device is { } d && d.Accelerator == accelerator) return View;
        if (_parts is { } parts && parts[0].Accelerator == accelerator) throw SplitError(parts.Length);
        if (_data is null) await ToHostAsync().ConfigureAwait(false);
        var fresh = accelerator.Allocate1D(_data!);   // past the largest single buffer this throws (SpawnDev.ILGPU's BufferTooLargeException)
        DisposeDevice();
        _device = fresh;
        return View;
    }

    /// <summary>
    /// The tensors this one carries (a latent's noise mask and its parts' masks): the executor brings them to the host with it, and they live as
    /// long as it does.
    /// </summary>
    public virtual IEnumerable<HostTensor> Carried => [];

    /// <summary>Frees the device buffer. The host values, when there are any, stay readable; a device-only tensor is gone.</summary>
    public void Dispose()
    {
        if (_device is null && _parts is null && _rgba is null) return;
        DisposeDevice();
        if (_rgba is { } packed) foreach (var p in packed) p.Dispose();
        _rgba = null; _rgbaItems = null;
        if (_data is null) _disposed = true;
        GC.SuppressFinalize(this);
    }

    /// <summary>The kind and shape ("ImageBatch [1, 512, 512, 3]"): how Preview as Text shows a tensor, also inside a list.</summary>
    public override string ToString() => $"{GetType().Name} [{string.Join(", ", Shape)}]";
}

/// <summary>
/// A value that holds tensors without being one (a VIDEO holds its frames): <see cref="Execution.Tensors.In"/> walks into it, so the executor
/// brings them to the host for a host node like any other input.
/// </summary>
public interface ICarriesTensors
{
    IEnumerable<HostTensor> Tensors { get; }
}

/// <summary>A batch of images, NHWC, RGB(A), values in 0..1 (same layout as ComfyUI's IMAGE).</summary>
[Socket("IMAGE")]
public sealed class ImageBatch : HostTensor
{
    public ImageBatch(int batch, int height, int width, int channels = 3, float[]? data = null)
        : base([batch, height, width, channels], data) { }

    ImageBatch(int batch, int height, int width, int channels, MemoryBuffer1D<float, Stride1D.Dense> device)
        : base([batch, height, width, channels], device) { }

    ImageBatch(int batch, int height, int width, int channels, IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>> parts, IReadOnlyList<int> items)
        : base([batch, height, width, channels], parts, items) { }

    /// <summary>Pictures whose values are in <paramref name="device"/> (NHWC, 0..1; owned from now on).</summary>
    public static ImageBatch FromDevice(int batch, int height, int width, int channels, MemoryBuffer1D<float, Stride1D.Dense> device) =>
        new(batch, height, width, channels, device);

    /// <summary>
    /// Pictures (a clip's frames) in consecutive device buffers of whole pictures (owned from now on), as a library returns a clip larger than one
    /// buffer (SpawnDev.ILGPU.ML's DeviceFrameParts); each buffer's picture count is its length / (height x width x channels).
    /// </summary>
    public static ImageBatch FromDeviceParts(int height, int width, int channels, IReadOnlyList<MemoryBuffer1D<float, Stride1D.Dense>> parts)
    {
        long item = (long)height * width * channels;
        var items = parts.Select(p => (int)(p.Length / item)).ToList();
        return new(items.Sum(), height, width, channels, parts, items);
    }

    /// <summary>
    /// A 3-channel clip whose frames are packed RGBA8 (one int per pixel, little-endian R, G, B, A; alpha 255) in consecutive device buffers of
    /// whole frames (owned from now on), as SpawnDev.ILGPU.ML's DeviceRgbaParts returns them: the savers read the bytes as they are, other nodes
    /// get float values (byte / 255) unpacked on first use. Each buffer's frame count is its length / (height x width).
    /// </summary>
    public static ImageBatch FromDeviceRgbaParts(int height, int width, IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>> parts)
    {
        long pixels = (long)height * width;
        var items = parts.Select(p => (int)(p.Length / pixels)).ToList();
        return new(items.Sum(), height, width, parts, items);
    }

    ImageBatch(int batch, int height, int width, IReadOnlyList<MemoryBuffer1D<int, Stride1D.Dense>> rgbaParts, IReadOnlyList<int> items)
        : base([batch, height, width, 3], rgbaParts, items) { }

    public int Batch => Shape[0];
    public int Height => Shape[1];
    public int Width => Shape[2];
    public int Channels => Shape[3];
}

/// <summary>
/// A batch of latents, NCHW, or NCFHW for a video model's latents (frames between channels and height), or NCL for an audio model's (ACE-Step:
/// [batch, 64, frames]; LTX-2's audio: [batch, 8, frames, 16] typed "audio"), the same layouts as ComfyUI's LATENT "samples", or LTX-2's audio +
/// video latent (ComfyUI's NestedTensor), held packed as [batch, 1, values] with its parts' shapes. Only nodes marked
/// <see cref="VideoLatentsAttribute"/> are given a video latent, only nodes marked <see cref="AudioLatentsAttribute"/> an audio latent and only
/// nodes marked <see cref="NestedLatentsAttribute"/> an audio + video one; the others refuse them before they run.
/// </summary>
[Socket("LATENT")]
public sealed class LatentBatch : HostTensor
{
    public LatentBatch(int batch, int channels, int height, int width, float[]? data = null)
        : base([batch, channels, height, width], data) { }

    /// <summary>A video latent [batch, channels, frames, height, width].</summary>
    public LatentBatch(int batch, int channels, int frames, int height, int width, float[]? data = null)
        : base([batch, channels, frames, height, width], data) { }

    /// <summary>A latent of any layout above (the keys, mask and parts are set with an object initializer).</summary>
    public LatentBatch(int[] shape, float[]? data = null) : base(shape, data) { }

    LatentBatch(int[] shape, MemoryBuffer1D<float, Stride1D.Dense> device) : base(shape, device) { }

    /// <summary>A latent whose values are in <paramref name="device"/> (owned from now on); keys, mask and parts as with the other constructors.</summary>
    public static LatentBatch FromDevice(int[] shape, MemoryBuffer1D<float, Stride1D.Dense> device) => new(shape, device);

    /// <summary>The noise mask and the parts' masks.</summary>
    public override IEnumerable<HostTensor> Carried =>
        (NoiseMask is { } m ? [m] : Array.Empty<HostTensor>()).Concat(PartMasks?.OfType<HostTensor>() ?? []);

    /// <summary>An audio latent [batch, channels, length] (ComfyUI's 3-D LATENT; ACE-Step 1.5: 64 channels, 25 frames per second).</summary>
    public static LatentBatch Audio(int batch, int channels, int length, float[]? data = null) => new([batch, channels, length], data);

    public int Batch => Shape[0];
    public int Channels => Shape[1];
    /// <summary>The rows: a 3-D latent (ACE-Step's audio, a packed audio + video one) has one (its length is the <see cref="Width"/>).</summary>
    public int Height => Shape.Length == 3 ? 1 : Shape[^2];
    public int Width => Shape[^1];

    /// <summary>Whether this is an audio latent: 3-D (batch, channels, length: ACE-Step) or 4-D typed "audio" (LTX-2: batch, channels, frames, bins).</summary>
    public bool IsAudio => !IsNested && (Shape.Length == 3 || (Shape.Length == 4 && Type == "audio"));

    /// <summary>Whether this is a video latent (5-D, with a frames dimension).</summary>
    public bool IsVideo => !IsNested && Shape.Length == 5;

    /// <summary>Whether this is an audio + video latent (LTX-2's; ComfyUI's NestedTensor), packed as [batch, 1, values]; <see cref="Parts"/> has the parts' shapes.</summary>
    public bool IsNested => Parts is not null;

    /// <summary>The parts' shapes of a packed audio + video latent, in order (each with this latent's batch); null for any other latent.</summary>
    public IReadOnlyList<int[]>? Parts { get; init; }

    /// <summary>
    /// A packed audio + video latent's noise mask, per part in <see cref="Parts"/>' order, each as that part's own <see cref="NoiseMask"/> (the video
    /// part's frames stacked); a null entry is all ones (ComfyUI's audio part of the mask is all ones, measured). Null: no noise mask.
    /// </summary>
    public IReadOnlyList<MaskBatch?>? PartMasks { get; init; }

    /// <summary>ComfyUI's LATENT "type" key ("audio" on ACE-Step's and LTX-2's audio latents and on what LTX-2's audio + video nodes pass on).</summary>
    public string? Type { get; init; }

    /// <summary>ComfyUI's LATENT "downscale_ratio_spacial" key (LTX-2's video latents: 32).</summary>
    public int? DownscaleRatioSpacial { get; init; }

    /// <summary>ComfyUI's LATENT "downscale_ratio_temporal" key (ACE-Step 1.5's audio latent: 1764).</summary>
    public int? DownscaleRatioTemporal { get; init; }

    /// <summary>
    /// LTX-2's audio + video latent from its parts (same batch), packed per batch item: the video part's values, then the audio part's, the order
    /// ComfyUI's model input has (measured: [batch, 1, video + audio values]). The keys are the parts' merged, the audio part's winning.
    /// </summary>
    public static LatentBatch Nested(LatentBatch video, LatentBatch audio)
    {
        if (video.Batch != audio.Batch) throw new ArgumentException($"The video latent's batch ({video.Batch}) and the audio latent's ({audio.Batch}) differ.");
        int vn = video.ItemSize, an = audio.ItemSize, b = video.Batch;
        var data = new float[b * (vn + an)];
        for (int i = 0; i < b; i++)
        {
            Array.Copy(video.Data, i * vn, data, i * (vn + an), vn);
            Array.Copy(audio.Data, i * an, data, i * (vn + an) + vn, an);
        }
        // ComfyUI's NestedTensor noise mask (measured with a keyframe guide, 2026-11-18): the video part's per-frame mask and the audio part's all ones.
        if (audio.NoiseMask is not null) throw new NotSupportedException("An audio latent with a noise mask in an audio + video latent is not measured yet in SpawnGen.");
        return new LatentBatch([b, 1, vn + an], data)
        {
            Parts = [[.. video.Shape], [.. audio.Shape]],
            PartMasks = video.NoiseMask is null ? null : [video.NoiseMask, null],
            Type = audio.Type ?? video.Type,
            DownscaleRatioSpacial = audio.DownscaleRatioSpacial ?? video.DownscaleRatioSpacial,
            DownscaleRatioTemporal = audio.DownscaleRatioTemporal ?? video.DownscaleRatioTemporal,
        };
    }

    /// <summary>The parts of a packed audio + video latent, each carrying this latent's keys (as ComfyUI's Separate AV Latent gives them, measured).</summary>
    public IReadOnlyList<LatentBatch> SplitParts()
    {
        if (Parts is null) throw new InvalidOperationException("This latent is not an audio + video latent.");
        int b = Batch, total = Width, offset = 0;
        var parts = new List<LatentBatch>();
        foreach (var shape in Parts)
        {
            int n = 1;
            for (int d = 1; d < shape.Length; d++) n *= shape[d];
            var data = new float[b * n];
            for (int i = 0; i < b; i++) Array.Copy(Data, i * total + offset, data, i * n, n);
            parts.Add(new LatentBatch([b, .. shape[1..]], data)
            {
                Type = Type, DownscaleRatioSpacial = DownscaleRatioSpacial, DownscaleRatioTemporal = DownscaleRatioTemporal,
                NoiseMask = PartMasks is { } masks ? masks[parts.Count] : null,
            });
            offset += n;
        }
        return parts;
    }

    /// <summary>The latent frames of a video latent; 1 for a picture latent.</summary>
    public int Frames => IsVideo ? Shape[2] : 1;

    /// <summary>One batch item's values: channels x frames x height x width.</summary>
    public int ItemSize => Channels * Frames * Height * Width;

    /// <summary>An empty latent shaped like <paramref name="template"/> (picture or video) with another batch size and these values.</summary>
    public static LatentBatch Shaped(LatentBatch template, int batch, float[]? data = null) =>
        new([batch, .. template.Shape[1..]], data)
        {
            Parts = template.Parts?.Select(p => (int[])[batch, .. p[1..]]).ToArray(),
            PartMasks = template.PartMasks,
            Type = template.Type, DownscaleRatioSpacial = template.DownscaleRatioSpacial, DownscaleRatioTemporal = template.DownscaleRatioTemporal,
        };

    /// <summary>A copy of these values with <paramref name="source"/>'s noise mask, batch indexes and keys (ComfyUI's nodes copy the LATENT dict).</summary>
    public LatentBatch With(LatentBatch source) =>
        new LatentBatch(Shape, Data)
        {
            NoiseMask = source.NoiseMask, BatchIndex = source.BatchIndex, Parts = Parts ?? source.Parts, PartMasks = source.PartMasks,
            Type = source.Type, DownscaleRatioSpacial = source.DownscaleRatioSpacial, DownscaleRatioTemporal = source.DownscaleRatioTemporal,
        };

    /// <summary>
    /// Optional inpainting mask at latent size (batch, h, w): 1 = this area is regenerated, 0 = it is kept. Set by Set Latent Noise Mask. A video
    /// latent's has its frames stacked (batch, frames x h, w), as ComfyUI's [batch, 1, frames, h, w].
    /// </summary>
    public MaskBatch? NoiseMask { get; init; }

    /// <summary>
    /// ComfyUI's <c>batch_index</c>: which noise of the seed each picture starts from (null = picture i gets noise i). Get Latent From Batch keeps a picture's
    /// original noise this way, and Latent Batch Seed Behavior "fixed" gives the whole batch one noise.
    /// </summary>
    public int[]? BatchIndex { get; init; }
}

/// <summary>A batch of masks, NHW (batch, height, width), values 0..1 (same layout as ComfyUI's MASK). 1 = selected.</summary>
[Socket("MASK")]
public sealed class MaskBatch : HostTensor
{
    public MaskBatch(int batch, int height, int width, float[]? data = null) : base([batch, height, width], data) { }

    MaskBatch(int batch, int height, int width, MemoryBuffer1D<float, Stride1D.Dense> device) : base([batch, height, width], device) { }

    /// <summary>Masks whose values are in <paramref name="device"/> (NHW, 0..1; owned from now on).</summary>
    public static MaskBatch FromDevice(int batch, int height, int width, MemoryBuffer1D<float, Stride1D.Dense> device) => new(batch, height, width, device);

    public int Batch => Shape[0];
    public int Height => Shape[1];
    public int Width => Shape[2];

    public static MaskBatch Filled(int batch, int height, int width, float value)
    {
        var m = new MaskBatch(batch, height, width);
        Array.Fill(m.Data, value);
        return m;
    }
}
