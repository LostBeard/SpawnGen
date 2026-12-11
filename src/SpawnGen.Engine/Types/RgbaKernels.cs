using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnGen.Engine.Types;

/// <summary>
/// Packed RGBA8 (one int per pixel, little-endian R, G, B, A: the layout SpawnDev.ILGPU.ML's DeviceRgbaParts and the encoders use) to IMAGE's
/// float RGB in 0..1 on the device, for an <see cref="ImageBatch"/> held as packed frames when a node needs its float values.
/// </summary>
static class RgbaKernels
{
    static readonly ConditionalWeakTable<Accelerator, Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>> ToRgbKernels = new();

    /// <summary><paramref name="rgba"/> (one int per pixel) to <paramref name="rgb"/> (3 floats per pixel, byte / 255; alpha dropped).</summary>
    public static void ToRgb(Accelerator accelerator, ArrayView1D<int, Stride1D.Dense> rgba, ArrayView1D<float, Stride1D.Dense> rgb)
    {
        if (rgba.Length * 3 != rgb.Length) throw new ArgumentException($"{rgba.Length} pixels do not fill {rgb.Length} RGB values.");
        if (rgb.Length > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(rgb), "Too many values for one launch.");
        ToRgbKernels.GetValue(accelerator, a => a.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ToRgbKernel))
            ((int)rgb.Length, rgba, rgb);
    }

    static void ToRgbKernel(Index1D i, ArrayView1D<int, Stride1D.Dense> rgba, ArrayView1D<float, Stride1D.Dense> rgb)
    {
        long p = i.X / 3, k = i.X % 3;
        int b = (rgba[p] >> (int)(8 * k)) & 0xFF;
        rgb[i] = b / 255f;
    }
}
