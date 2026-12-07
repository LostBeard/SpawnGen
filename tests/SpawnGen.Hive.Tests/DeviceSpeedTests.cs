using ILGPU;
using ILGPU.Runtime.CPU;
using SpawnGen.Hive;

namespace SpawnGen.Hive.Tests;

/// <summary>
/// The device's speed factor for first placements (DeviceSpeed): measured once per accelerator on the models' own GEMM, on one scale for every
/// device (GFLOPS over a fixed reference); a measured factor is kept, not measured again.
/// </summary>
public class DeviceSpeedTests
{
    [Test]
    public async Task The_factor_is_measured_once_per_accelerator_on_one_scale()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        Assert.That(DeviceSpeed.Known(accelerator), Is.Null, "nothing before the first measurement");
        var first = DeviceSpeed.FactorAsync(accelerator);
        double factor = await first;
        TestContext.Out.WriteLine($"CPU accelerator: factor {factor}");
        Assert.That(factor, Is.GreaterThanOrEqualTo(0.01).And.LessThan(1.0), "the CPU accelerator is far below the 1000 GFLOPS reference");
        Assert.That(DeviceSpeed.FactorAsync(accelerator), Is.SameAs(first), "measured once, then kept");
        Assert.That(DeviceSpeed.Known(accelerator), Is.EqualTo(factor));
    }
}
