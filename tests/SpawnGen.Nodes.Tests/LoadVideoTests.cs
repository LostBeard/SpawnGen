using System.Security.Cryptography;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime.CPU;
using SpawnDev.Codecs.Video;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// Load Video against ComfyUI's LoadVideo (black-box dumps, Fixtures/video/comfyui_loadvideo.json: a hash of its float32 frames, the fps, the sound):
/// SpawnDev.Codecs' WebM loader on the CPU accelerator, through Load Video's own frame and sound layout.
/// </summary>
public class LoadVideoTests
{
    static readonly string Fixtures = Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "video");

    static JsonElement Reference(string file) =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(Fixtures, "comfyui_loadvideo.json"))).RootElement.GetProperty("files").GetProperty(file);

    [Test]
    public async Task A_VP9_WebM_loads_bit_for_bit_as_ComfyUI_loads_it()
    {
        const string file = "comfyui_vp9_rgba_512x320_crf32.webm";
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        var video = await new VideoLoaderGpu(accelerator).LoadAsync(File.ReadAllBytes(Path.Combine(Fixtures, file)));
        var frames = LoadVideo.Frames(video);
        var reference = Reference(file);

        Assert.That(frames.Shape, Is.EqualTo(reference.GetProperty("frames_shape").EnumerateArray().Select(e => e.GetInt32()).ToArray()), "RGB: the alpha is dropped");
        Assert.That(video.FrameRate, Is.EqualTo(reference.GetProperty("fps").GetDouble()));
        var bytes = new byte[frames.Data.Length * 4];
        Buffer.BlockCopy(frames.Data, 0, bytes, 0, bytes.Length);
        Assert.That(Convert.ToHexStringLower(SHA256.HashData(bytes)), Is.EqualTo(reference.GetProperty("frames_sha256").GetString()));
        Assert.That(LoadVideo.Audio(video.Audio), Is.Null, "no sound in the file: none, as ComfyUI");
    }

    /// <summary>
    /// AV1 files written by ComfyUI's own SaveVideo (2026-12-15: WebM with Opus, MP4 with AAC, a 10-bit MP4): the frames bit for bit as ComfyUI's
    /// LoadVideo gives them, the fps, and the sound: Opus by SpawnDev.Codecs (within 3e-4 of ffmpeg's decoder), AAC by SpawnDev.MultiMedia
    /// (Media Foundation here: within 2e-3 of ffmpeg's), the AAC priming dropped and the padding kept as ffmpeg does.
    /// </summary>
    [TestCase("comfy_av1_webm_opus.webm", 3e-4)]
    [TestCase("comfy_av1_mp4_aac.mp4", 2e-3)]
    [TestCase("comfy_av1_mp4_10bit.mp4", 0)]
    public async Task An_AV1_file_ComfyUI_wrote_loads_as_ComfyUI_loads_it(string file, double soundTolerance)
    {
        if (file.EndsWith(".mp4") && !OperatingSystem.IsWindows()) Assert.Ignore("AAC decoding is Windows / browser only");
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        var video = await new VideoLoaderGpu(accelerator).LoadAsync(File.ReadAllBytes(Path.Combine(Fixtures, file)));
        var frames = LoadVideo.Frames(video);
        var reference = Reference(file);

        Assert.That(frames.Shape, Is.EqualTo(reference.GetProperty("frames_shape").EnumerateArray().Select(e => e.GetInt32()).ToArray()));
        Assert.That(video.FrameRate, Is.EqualTo(reference.GetProperty("fps").GetDouble()));
        var bytes = new byte[frames.Data.Length * 4];
        Buffer.BlockCopy(frames.Data, 0, bytes, 0, bytes.Length);
        Assert.That(Convert.ToHexStringLower(SHA256.HashData(bytes)), Is.EqualTo(reference.GetProperty("frames_sha256").GetString()), "frames bit for bit");
        Assert.That(video.BitDepth, Is.EqualTo(reference.GetProperty("bit_depth").GetInt32()), "Get Video Components' bit_depth");
        Assert.That(LoadVideo.ColorSpace(video.TransferCharacteristics), Is.EqualTo(reference.GetProperty("color_space").GetString()), "color_space");

        var sound = LoadVideo.Audio(video.Audio) ?? await LoadVideo.DecodeAacAsync(video.UndecodedAudio);
        if (!reference.TryGetProperty("audio_shape", out var shape)) { Assert.That(sound, Is.Null, "no sound in the file"); return; }
        Assert.That(sound, Is.Not.Null);
        var dims = shape.EnumerateArray().Select(e => e.GetInt32()).ToArray();
        Assert.That(sound!.SampleRate, Is.EqualTo(reference.GetProperty("sample_rate").GetInt32()));
        Assert.That(sound.Channels.Length, Is.EqualTo(dims[1]));
        Assert.That(sound.Channels[0].Length, Is.EqualTo(dims[2]), "samples: the priming dropped, the end padding kept");
        var head = reference.GetProperty("audio_head").EnumerateArray().Select(e => e.GetDouble()).ToArray();
        var tail = reference.GetProperty("audio_tail").EnumerateArray().Select(e => e.GetDouble()).ToArray();
        for (int i = 0; i < head.Length; i++) Assert.That(sound.Channels[0][i], Is.EqualTo(head[i]).Within(soundTolerance), $"left sample {i}");
        var right = sound.Channels[1];
        for (int i = 0; i < tail.Length; i++) Assert.That(right[right.Length - tail.Length + i], Is.EqualTo(tail[i]).Within(soundTolerance), $"right sample {right.Length - tail.Length + i}");
        double sum = 0; long n = 0;
        foreach (var c in sound.Channels) foreach (var v in c) { sum += (double)v * v; n++; }
        Assert.That(Math.Sqrt(sum / n), Is.EqualTo(reference.GetProperty("audio_rms").GetDouble()).Within(1e-4), "rms");
    }

    [Test]
    public void Load_Video_lists_ComfyUIs_video_extensions() =>
        Assert.That(LoadVideo.Extensions, Is.EqualTo(new[] { ".3gp", ".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ogv", ".webm", ".wmv" }));

    [Test]
    public void Interleaved_sound_becomes_channels_by_samples()
    {
        var clip = LoadVideo.Audio(new LoadedAudio(48000, 2, [1f, -1f, 2f, -2f, 3f, -3f]))!;
        Assert.That(clip.SampleRate, Is.EqualTo(48000));
        Assert.That(clip.Channels[0], Is.EqualTo(new[] { 1f, 2f, 3f }));
        Assert.That(clip.Channels[1], Is.EqualTo(new[] { -1f, -2f, -3f }));
    }
}
