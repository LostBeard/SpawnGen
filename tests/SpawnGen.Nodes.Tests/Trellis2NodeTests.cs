using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

public class Trellis2NodeTests
{
    /// <summary>Two of the node's settings stood in a comment from 2026-10-22 to 2026-12-29: they changed nothing, and no run told.</summary>
    [Test]
    public void Every_setting_of_the_node_reaches_the_library()
    {
        var o = TrellisImageTo3D.Options(42, 30_000, "4096", "1024 cascade");
        Assert.That((o.Seed, o.MaxFaces, o.TextureSize, o.Resolution, o.Cascade), Is.EqualTo((42, 30_000, 4096, 1024, true)));
        o = TrellisImageTo3D.Options(1L << 40, 150_000, "1024", "512");
        Assert.That((o.MaxFaces, o.TextureSize, o.Resolution, o.Cascade), Is.EqualTo((150_000, 1024, 512, false)));
        Assert.That(o.Seed, Is.Not.EqualTo(TrellisImageTo3D.Options(1L << 41, 1, "1024", "512").Seed));
        var library = new SpawnDev.ILGPU.ML.Trellis2.Trellis2Options(); TestContext.Out.WriteLine($"the library's own: MaxFaces {library.MaxFaces}, TextureSize {library.TextureSize}");
    }
}
