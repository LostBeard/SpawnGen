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

    /// <summary>
    /// A real clip (the LTX t2v Example's first five frames, 512x352; Geordi 2026-12-08): blended sub-frames carry ALPH chunks, which the 48x32
    /// fixture never had. Our lossy file is ComfyUI's (Pillow / libwebp) file byte for byte at methods 4 and 0: the frames decode the same, every
    /// chunk is the same (frame headers, VP8 data and, since SpawnDev.Codecs 1.1.8's libwebp alpha coding, ALPH), and so is the whole file. A
    /// differing chunk is named in the failure.
    /// </summary>
    [TestCase("ltx_lossy_m4", "default")]
    [TestCase("ltx_lossy_m0", "fastest")]
    public async Task A_real_clips_lossy_animation_is_ComfyUIs_file_byte_for_byte(string name, string method)
    {
        using var ilgpu = ILGPU.Context.Create(b => b.CPU());
        using var accelerator = ilgpu.CreateCPUAccelerator(0);
        var strip = SpawnGen.Nodes.Core.ImageDecoder.Decode(File.ReadAllBytes(Path.Combine(Dir, "ltx_frames.png")));
        int w = 512, h = 352, n = 5;
        Assert.That((strip.Width, strip.Height), Is.EqualTo((w, n * h)));
        var data = new float[n * h * w * 3];
        for (int i = 0; i < data.Length; i++) data[i] = (MathF.Round(strip.Data[i] * 255f) + 0.5f) / 255f;   // as the fixture script feeds ComfyUI
        var images = new ImageBatch(n, h, w, 3, data);
        int m = method == "fastest" ? 0 : 4;
        // the fixture's ComfyUI run wrote the cases' prompt and extra_pnginfo as EXIF, as the node does
        var meta = new Dictionary<string, string> { ["prompt"] = Cases.GetProperty("prompt").GetString()! };
        foreach (var kv in Cases.GetProperty("extra").EnumerateArray()) meta[kv[0].GetString()!] = kv[1].GetString()!;
        var ours = await SaveAnimatedWEBP.EncodeAsync(images, 24.0, 90, accelerator, lossless: false, method: m, exif: ExifWriter.ComfyMetadata(meta));
        var pillow = File.ReadAllBytes(Path.Combine(Dir, name + ".webp"));
        var mine = await CodecsImages.DecodeAsync(accelerator, ours);
        var theirs = await CodecsImages.DecodeAsync(accelerator, pillow);
        Assert.That(mine!.Rgba, Has.Count.EqualTo(n));
        for (int f = 0; f < n; f++) Assert.That(mine.Rgba[f], Is.EqualTo(theirs!.Rgba[f]), $"frame {f}");
        var (a, b) = (AnimationFrames(ours), AnimationFrames(pillow));
        Assert.That(a.Select(f => f.Keys.Order()), Is.EqualTo(b.Select(f => f.Keys.Order())), "the same chunks in every frame");
        for (int f = 0; f < a.Count; f++)
            foreach (var (tag, bytes) in a[f])
                Assert.That(bytes, Is.EqualTo(b[f][tag]), $"frame {f} {tag}: {bytes.Length} bytes vs ComfyUI's {b[f][tag].Length}");
        Assert.That(ours, Is.EqualTo(pillow), "the whole file");
        TestContext.Out.WriteLine($"{name}: {ours.Length} bytes, byte for byte ComfyUI's");
    }

    /// <summary>Each ANMF frame's chunks of an animated WebP: its 16-byte header (as "ANMF") and its sub-chunks by tag.</summary>
    static List<Dictionary<string, byte[]>> AnimationFrames(byte[] file)
    {
        static IEnumerable<(string Tag, int At, int Length)> Chunks(byte[] b, int at, int end)
        {
            while (at + 8 <= end)
            {
                int n = BitConverter.ToInt32(b, at + 4);
                yield return (System.Text.Encoding.ASCII.GetString(b, at, 4), at + 8, n);
                at += 8 + n + (n & 1);
            }
        }
        var frames = new List<Dictionary<string, byte[]>>();
        foreach (var (tag, at, n) in Chunks(file, 12, file.Length))
            if (tag == "ANMF")
            {
                var frame = new Dictionary<string, byte[]> { ["ANMF"] = file[at..(at + 16)] };
                foreach (var (sub, s, m) in Chunks(file, at + 16, at + n)) frame[sub] = file[s..(s + m)];
                frames.Add(frame);
            }
        return frames;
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

    /// <summary>
    /// A clip held as packed RGBA8 frames on the device (LTX's DeviceRgbaFrames, 2026-12-10: a quarter of the float frames' memory) saves
    /// ComfyUI's file: the packed bytes are ComfyUI's truncated bytes, and the saver encodes them as they are. A node that needs floats gets
    /// byte / 255, unpacked on the device.
    /// </summary>
    [TestCase("anim_lossy", false)]
    [TestCase("anim_lossless", true)]
    public async Task A_clip_held_as_packed_rgba_saves_the_same_file(string name, bool lossless)
    {
        using var ilgpu = ILGPU.Context.Create(b => b.CPU());
        using var accelerator = ilgpu.CreateCPUAccelerator(0);
        await Check(accelerator, name, 3, lossless, packed: true);
    }

    // ComfyUI's IMAGE -> bytes, np.clip(255 * x, 0, 255).astype(uint8), packed R | G << 8 | B << 16 | 255 << 24 (test-side reference)
    static ImageBatch Packed(Accelerator accelerator, ImageBatch whole, params int[] items)
    {
        long pixels = (long)whole.Height * whole.Width;
        static int B(float v) { float x = 255f * v; x = x > 0f ? x : 0f; x = x < 255f ? x : 255f; return (int)x; }
        var parts = new List<MemoryBuffer1D<int, Stride1D.Dense>>();
        int first = 0;
        foreach (var n in items)
        {
            var rgba = new int[pixels * n];
            for (long p = 0; p < rgba.Length; p++)
            {
                long o = (first * pixels + p) * 3;
                rgba[p] = B(whole.Data[o]) | (B(whole.Data[o + 1]) << 8) | (B(whole.Data[o + 2]) << 16) | (255 << 24);
            }
            parts.Add(accelerator.Allocate1D(rgba));
            first += n;
        }
        return ImageBatch.FromDeviceRgbaParts(whole.Height, whole.Width, parts);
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

    static async Task Check(Accelerator accelerator, string name, int count, bool lossless, bool split = false, string method = "default", bool packed = false)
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
        if (packed)
        {
            var whole = images;
            images = Packed(accelerator, whole, 1, 2);
            Assert.That(images.PackedRgbaParts!.Select(p => (p.FirstItem, p.Items)), Is.EqualTo(new[] { (0, 1), (1, 2) }), "three frames in two packed parts");
            Assert.That(images.OnDevice && !images.OnHost && images.Channels == 3, Is.True);
            Assert.That(() => images.View, Throws.InvalidOperationException.With.Message.Contains("packed RGBA"));
            using var copy = Packed(accelerator, whole, 2, 1);
            await copy.ToHostAsync();
            var expected = whole.Data.Select(v => (float)Math.Clamp((int)Math.Clamp(255f * v, 0f, 255f), 0, 255) / 255f).ToArray();
            Assert.That(copy.Data, Is.EqualTo(expected), "packed frames unpack to byte / 255, in order");
            Assert.That(copy.PackedRgbaParts, Is.Not.Null, "the packed form stays after unpacking");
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
