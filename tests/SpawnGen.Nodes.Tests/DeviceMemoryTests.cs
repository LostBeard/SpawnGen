using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// MlRuntime.DeviceMemoryBytes: the device's memory where the driver reports it (CUDA, OpenCL), else the user's "GPU memory for models" setting;
/// never SpawnDev.ILGPU's MemorySize on a browser backend, which is the largest single buffer (2 GB on WebGPU), not memory (Data, 2026-12-07).
/// Streamed models keep memory less 3 GB of weights resident, at least 1 GB; 1 GB when memory is unknown.
/// </summary>
public class DeviceMemoryTests
{
    [Test]
    public void A_device_that_cannot_report_memory_takes_the_users_setting()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath()), accelerator);
        Assert.That(runtime.DeviceMemoryBytes, Is.Null, "nothing reports a CPU accelerator's device memory");
        Assert.That(runtime.ResidentWeightBytes, Is.EqualTo(1L << 30), "unknown memory: 1 GB of weights resident");
        runtime.ModelMemoryBytes = 6L << 30;
        Assert.That(runtime.DeviceMemoryBytes, Is.EqualTo(6L << 30), "the user's setting stands for it");
        Assert.That(runtime.ResidentWeightBytes, Is.EqualTo(3L << 30));
    }

    [Test, Explicit("Needs a CUDA or OpenCL GPU.")]
    public void A_desktop_GPU_reports_its_memory()
    {
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath()));
        TestContext.Out.WriteLine($"{runtime.Accelerator.Name} ({runtime.Accelerator.AcceleratorType}): {runtime.DeviceMemoryBytes / (1 << 20)} MB");
        Assume.That(runtime.Accelerator.AcceleratorType, Is.AnyOf(AcceleratorType.Cuda, AcceleratorType.OpenCL));
        Assert.That(runtime.DeviceMemoryBytes, Is.EqualTo(runtime.Accelerator.MemorySize).And.GreaterThan(2L << 30));
    }
}
