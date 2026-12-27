using ILGPU;
using ILGPU.Runtime.CPU;
using SpawnDev.Codecs;
using SpawnDev.Codecs.Video;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>A small file of a stranger that asks for gigabytes: it is refused before the memory is taken, and the words say "too large", not "damaged".</summary>
public class TooLargeFileTests
{
    /// <summary>A valid GIF whose canvas is as large as wanted and whose frames have one point each.</summary>
    static byte[] Gif(int width, int height, int frames)
    {
        var b = new List<byte>("GIF89a"u8.ToArray()) { (byte)width, (byte)(width >> 8), (byte)height, (byte)(height >> 8), 0x80, 0, 0, 0, 0, 0, 255, 255, 255 };
        for (int i = 0; i < frames; i++) b.AddRange([0x21, 0xF9, 4, 0, 10, 0, 0, 0, 0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 1, 0]);
        b.Add(0x3B); return [.. b];
    }

    [TestCase(20000, 20000, 1)]      // 400 million points in one picture
    [TestCase(5000, 5000, 40)]       // 25 million, and forty of them
    public async Task A_small_GIF_that_asks_for_gigabytes_is_too_large(int width, int height, int frames)
    {
        using var context = Context.Create(b => b.CPU()); using var acc = context.CreateCPUAccelerator(0);
        var file = Gif(width, height, frames); Assert.That(file, Has.Length.LessThan(2000));
        long before = GC.GetTotalAllocatedBytes(); string said = "nothing";
        try { await CodecsImages.DecodeAsync(acc, file); } catch (Exception e) { said = $"{e.GetType().Name}: {e.Message}"; }
        TestContext.Out.WriteLine($"{said}; {(GC.GetTotalAllocatedBytes() - before) >> 20} MB");
        Assert.That(said, Does.StartWith("NotSupportedException: This Gif").And.Contains("too large to be read here"));
        Assert.That(GC.GetTotalAllocatedBytes() - before, Is.LessThan(200L << 20));
    }

    [Test]
    public async Task A_small_animation_is_still_read()
    {
        using var context = Context.Create(b => b.CPU()); using var acc = context.CreateCPUAccelerator(0);
        var read = await CodecsImages.DecodeAsync(acc, Gif(30, 20, 5));
        Assert.That((read!.Width, read.Height, read.Rgba.Count), Is.EqualTo((30, 20, 5)));
    }

    [Test]
    public void A_film_beyond_the_limit_is_too_large_and_named()
    {
        using var context = Context.Create(b => b.CPU()); using var acc = context.CreateCPUAccelerator(0);
        var film = File.ReadAllBytes(Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "video", "comfyui_vp9_rgba_512x320_crf32.webm"));
        var loader = new VideoLoaderGpu(acc) { Limits = new DecodeLimits { MaxPixels = 1000 } };
        Assert.That(async () => await LoadVideo.ReadAsync(loader, "holiday.webm", film), Throws.TypeOf<NotSupportedException>().With.Message.StartsWith("'holiday.webm' is too large to be read here."));
    }
}
