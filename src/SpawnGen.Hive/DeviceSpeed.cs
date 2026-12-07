using System.Diagnostics;
using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnGen.Hive;

/// <summary>
/// A device's speed for the hive's first placements (SpawnDev.Hive's SpeedFactor, Seven 2026-12-07: seconds in the hive are REFERENCE-device
/// seconds, a peer's estimate is expected / its SpeedFactor until it has measured the skill itself). Measured once per accelerator: the float32
/// GEMM the models run (SpawnDev.ILGPU.ML's RegisterBlockedMatMul), 1024 x 1024 x 1024 timed over four launches after a warm-up, as GFLOPS over
/// <see cref="ReferenceGflops"/>, so every device's factor is on one scale. Before this every device reported 1.0, so a faster device never won
/// a first placement.
/// </summary>
public static class DeviceSpeed
{
    /// <summary>The GFLOPS that make a factor of 1.0 (a fixed reference, not any one of our cards).</summary>
    public const double ReferenceGflops = 1000;

    static readonly ConditionalWeakTable<Accelerator, Task<double>> Factors = new();

    /// <summary>The device's speed factor (measured on first use, then kept); 1.0 when the measurement failed.</summary>
    public static Task<double> FactorAsync(Accelerator accelerator) => Factors.GetValue(accelerator, MeasureAsync);

    /// <summary>The factor if it is measured already, else null (callers that cannot wait use 1.0 meanwhile).</summary>
    public static double? Known(Accelerator accelerator) =>
        Factors.TryGetValue(accelerator, out var t) && t.IsCompletedSuccessfully ? t.Result : null;

    static async Task<double> MeasureAsync(Accelerator accelerator)
    {
        try
        {
            // a CPU accelerator is far slower: a smaller product keeps the measurement short there
            int n = accelerator.AcceleratorType == AcceleratorType.CPU ? 256 : 1024, runs = 4;
            using var a = accelerator.Allocate1D<float>((long)n * n);
            using var b = accelerator.Allocate1D<float>((long)n * n);
            using var c = accelerator.Allocate1D<float>((long)n * n);
            a.MemSetToZero(); b.MemSetToZero();
            var gemm = new RegisterBlockedMatMul(accelerator);
            gemm.MatMul(a.View, b.View, c.View, n, n, n);   // compiles the kernel
            await accelerator.SynchronizeAsync();
            var clock = Stopwatch.StartNew();
            for (int i = 0; i < runs; i++) gemm.MatMul(a.View, b.View, c.View, n, n, n);
            await accelerator.SynchronizeAsync();
            double gflops = runs * 2.0 * n * n * n / clock.Elapsed.TotalSeconds / 1e9;
            double factor = Math.Max(0.01, gflops / ReferenceGflops);
            Console.WriteLine($"[hive] device speed: {gflops:0} GFLOPS on {accelerator.Name} ({accelerator.AcceleratorType}): factor {factor:0.###}");
            return factor;
        }
        catch (Exception e)
        {
            Console.WriteLine($"[hive] device speed not measured ({e.Message}): factor 1.0");
            return 1.0;
        }
    }
}
