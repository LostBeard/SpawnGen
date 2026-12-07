using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// Save Animated WEBP against ComfyUI's own saving (Fixtures/codecs/save_webp, make_save_webp.py: ImageSaveHelper.save_animated_webp, Pillow 13 / libwebp
/// 1.6.0). EXIF: byte for byte with Pillow's Exif.tobytes(). Lossy animation (SpawnDev.Codecs' port of WebPAnimEncoder): byte for byte with Pillow's file.
/// A single lossy picture (Pillow's still path, EXIF without its prefix): byte for byte too. Lossless (SpawnDev.Codecs' own VP8L, whole frames): the pictures
/// decode exactly.
/// </summary>
public class SaveAnimatedWebpTests
{
    static string Dir => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "codecs", "save_webp");
    static JsonElement Cases => JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "cases.json"))).RootElement;

    [Test]
    public void Exif_is_Pillows_bytes_for_ComfyUIs_tags()
    {
        foreach (var c in Cases.GetProperty("exif").EnumerateArray())
        {
            var meta = c.GetProperty("metadata").EnumerateArray().Select(kv => (kv[0].GetString()!, kv[1].GetString()!))
                .ToDictionary(kv => kv.Item1, kv => kv.Item2);
            Assert.That(Convert.ToHexStringLower(ExifWriter.ComfyMetadata(meta)), Is.EqualTo(c.GetProperty("hex").GetString()), string.Join(",", meta.Keys));
        }
    }

    sealed class Services(IResultStore store, MlRuntime runtime) : IServiceProvider
    {
        public object? GetService(Type t) => t == typeof(IResultStore) ? store : t == typeof(MlRuntime) ? runtime : null;
    }

    static ImageBatch Frames(int count)
    {
        var all = Cases;
        int w = all.GetProperty("width").GetInt32(), h = all.GetProperty("height").GetInt32();
        var raw = File.ReadAllBytes(Path.Combine(Dir, "frames.f32"));
        var data = new float[count * h * w * 3];
        Buffer.BlockCopy(raw, 0, data, 0, data.Length * 4);
        return new ImageBatch(count, h, w, 3, data);
    }

    static NodeContext Context(IServiceProvider services)
    {
        var all = Cases;
        var extra = all.GetProperty("extra").EnumerateArray().ToDictionary(kv => kv[0].GetString()!, kv => kv[1].GetString()!);
        string prompt = all.GetProperty("prompt").GetString()!;
        return (NodeContext)Activator.CreateInstance(typeof(NodeContext), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance, null,
            ["1", "SaveAnimatedWEBP", services, CancellationToken.None, null, new Lazy<string>(() => prompt), extra, null, null, 0], null)!;
    }

    [TestCase("anim_lossy", 3, false)]
    [TestCase("anim_lossless", 3, true)]
    [TestCase("one_lossy", 1, false)]
    [TestCase("one_lossless", 1, true)]
    [TestCase("anim_lossy_fastest", 3, false, "fastest")]   // libwebp method 0 (2026-12-07: offered, and failed, until Codecs 1.1.7)
    [TestCase("anim_lossy_slowest", 3, false, "slowest")]   // method 6
    public async Task Save_animated_webp_matches_ComfyUI_on_the_CPU_accelerator(string name, int frames, bool lossless, string method = "default")
    {
        using var ilgpu = ILGPU.Context.Create(b => b.CPU());
        using var accelerator = ilgpu.CreateCPUAccelerator(0);
        await Check(accelerator, name, frames, lossless, method: method);
    }

    [TestCase("anim_lossy", 3, false)]
    [TestCase("anim_lossless", 3, true)]
    [TestCase("anim_lossy_fastest", 3, false, "fastest")]
    [TestCase("anim_lossy_slowest", 3, false, "slowest")]
    [Explicit("Needs a GPU (OpenCL / CUDA).")]
    public async Task Save_animated_webp_matches_ComfyUI_on_the_GPU(string name, int frames, bool lossless, string method = "default")
    {
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath()));
        TestContext.Out.WriteLine(runtime.Accelerator.Name);
        await Check(runtime.Accelerator, name, frames, lossless, method: method);
    }

    /// <summary>Each ANMF chunk's 16-byte header (x / 2, y / 2, width - 1, height - 1, duration, flags) as hex.</summary>
    static List<string> FrameHeaders(byte[] webp)
    {
        var list = new List<string>();
        for (int p = 12; p + 8 <= webp.Length;)
        {
            string fourcc = System.Text.Encoding.ASCII.GetString(webp, p, 4);
            int size = BitConverter.ToInt32(webp, p + 4);
            if (fourcc == "ANMF") list.Add(Convert.ToHexString(webp, p + 8, 16));
            p += 8 + size + (size & 1);
        }
        return list;
    }

    /// <summary>
    /// TJ (2026-12-07): a clip larger than one GPU buffer comes in parts of whole frames (LTX-Video at 1344x960 x 185 frames is 2.86 GB). The same
    /// three frames held as two parts (1 + 2 frames) give Pillow's file byte for byte (lossy) or its frame decisions and pictures (lossless); the
    /// split tensor refuses to be read as one buffer, and comes to the host whole.
    /// </summary>
    [TestCase("anim_lossy", false)]
    [TestCase("anim_lossless", true)]
    public async Task A_clip_held_in_parts_saves_the_same_file(string name, bool lossless)
    {
        using var ilgpu = ILGPU.Context.Create(b => b.CPU());
        using var accelerator = ilgpu.CreateCPUAccelerator(0);
        await Check(accelerator, name, 3, lossless, split: true);
    }

    static ImageBatch Split(Accelerator accelerator, ImageBatch whole, params int[] items)
    {
        long item = (long)whole.Height * whole.Width * whole.Channels;
        var parts = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        int first = 0;
        foreach (var n in items)
        {
            parts.Add(accelerator.Allocate1D(whole.Data.AsSpan((int)(first * item), (int)(n * item)).ToArray()));
            first += n;
        }
        return ImageBatch.FromDeviceParts(whole.Height, whole.Width, whole.Channels, parts);
    }

    static async Task Check(Accelerator accelerator, string name, int count, bool lossless, bool split = false, string method = "default")
    {
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath()), accelerator);
        var store = new MemoryResultStore();
        var services = new Services(store, runtime);
        var images = Frames(count);
        if (split)
        {
            var whole = images;
            images = Split(accelerator, whole, 1, 2);
            Assert.That(images.IsSplit && images.Batch == 3 && !images.OnHost, Is.True, "three frames in two device parts, nothing on the host");
            Assert.That(() => images.View, Throws.InvalidOperationException.With.Message.Contains("2 parts"), "a split clip is not one buffer");
            var parts = await images.DevicePartsAsync(accelerator);
            Assert.That(parts.Select(p => (p.FirstItem, p.Items)), Is.EqualTo(new[] { (0, 1), (1, 2) }));
            using var copy = Split(accelerator, whole, 2, 1);
            await copy.ToHostAsync();
            Assert.That(copy.Data, Is.EqualTo(whole.Data), "a split clip comes to the host whole, in order");
        }
        var (passed, ui) = await new SaveAnimatedWEBP().ExecuteAsync(images, Context(services), services, "anim", 6.0, lossless, 80, method);
        Assert.That(passed, Is.SameAs(images));
        var file = (ResultFile)((object[])ui["images"]!)[0];
        Assert.That(file.Filename, Is.EqualTo("anim_00001_.webp"));
        Assert.That(ui.ContainsKey("animated"), Is.EqualTo(count > 1));
        var ours = store.Get("output", file.Filename)!;
        var pillow = File.ReadAllBytes(Path.Combine(Dir, name + ".webp"));
        if (name is "anim_lossy" or "one_lossy" or "anim_lossy_fastest" or "anim_lossy_slowest")
        {
            Assert.That(ours, Is.EqualTo(pillow), "byte for byte with Pillow / libwebp");
            return;
        }
        if (name == "anim_lossless")
            Assert.That(FrameHeaders(ours), Is.EqualTo(FrameHeaders(pillow)), "libwebp's frame decisions: each ANMF's offset, size, duration, dispose and blend");
        // Otherwise: the same pictures as Pillow's file (lossless: exactly the input; lossy still: what libwebp decodes from Pillow's file).
        var mine = await CodecsImages.DecodeAsync(accelerator, ours);
        var theirs = await CodecsImages.DecodeAsync(accelerator, pillow);
        Assert.That(mine!.Rgba, Has.Count.EqualTo(count));
        for (int f = 0; f < count; f++) Assert.That(mine.Rgba[f], Is.EqualTo(theirs!.Rgba[f]), $"frame {f}");
        TestContext.Out.WriteLine($"{name}: ours {ours.Length} bytes, Pillow's {pillow.Length}");
    }
}
