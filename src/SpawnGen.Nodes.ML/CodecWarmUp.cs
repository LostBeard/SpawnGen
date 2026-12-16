using ILGPU.Runtime;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// Prepares the encoders a workflow's save nodes will use while the page is idle, so a first save does not wait for its shaders (2026-12-07,
/// Chrome on an RTX 2060: a first mp3 save 54.7 s, a first opus save 59 s, a first WebP method-0 save 51.6 s, nearly all of it compiling;
/// the save itself takes 0.1-2 s). <see cref="CodecsAudio.WarmUpAsync"/> and <see cref="CodecsAudio.WorkFor"/> existed but nothing called them.
/// </summary>
public static class CodecWarmUp
{
    /// <summary>What to prepare for these nodes: the audio work their types need, and the lossy WebP methods their Save Animated WEBP nodes are set to.</summary>
    public sealed record Plan(CodecsAudio.Work Audio, IReadOnlyList<int> WebPLossyMethods, bool Video = false)
    {
        public bool IsEmpty => Audio == CodecsAudio.Work.None && WebPLossyMethods.Count == 0 && !Video;
    }

    /// <summary>The plan for a workflow's nodes (class type and widget values).</summary>
    public static Plan For(IEnumerable<(string ClassType, IReadOnlyDictionary<string, object?> Widgets)> nodes)
    {
        var audio = CodecsAudio.Work.None;
        var methods = new SortedSet<int>();
        var video = false;
        foreach (var (type, widgets) in nodes)
        {
            audio |= CodecsAudio.WorkFor(type);
            video |= type == "LoadVideo";
            if (type == "SaveAnimatedWEBP" && widgets.GetValueOrDefault("lossless") is false)
                methods.Add((widgets.GetValueOrDefault("method") as string) switch { "fastest" => 0, "slowest" => 6, _ => 4 });
        }
        return new Plan(audio, [.. methods], video);
    }

    /// <summary>Runs <paramref name="plan"/> on <paramref name="accelerator"/>: the audio encoders' own warm-ups, one tiny lossy WebP animation per method.</summary>
    public static async Task RunAsync(Accelerator accelerator, Plan plan, CancellationToken cancellationToken = default)
    {
        if (plan.Audio != CodecsAudio.Work.None) await CodecsAudio.WarmUpAsync(accelerator, plan.Audio);
        // Load Video: the accelerator's one video loader builds its AV1 / VP9 / YUV->RGB / Opus kernels (Chrome on an RTX 4070: ~110 s on a
        // fresh page, then a 24-frame load takes 1-4 s instead of minutes)
        if (plan.Video) await LoadVideo.WarmUpAsync(accelerator);
        foreach (var method in plan.WebPLossyMethods)
        {
            cancellationToken.ThrowIfCancellationRequested();
            // Codecs' own warm-up with the save's options: the lossy kernels, the libwebp alpha path (which a small 2-frame encode never
            // reached) and a first dispatch of each. It replaced SpawnGen's 2-frame encode (2026-12-09, Chrome on the RTX 2060: warm-up
            // 66 -> 49 s at method 4, the first 512x352 x 25 save the same 19.7 s).
            await SaveAnimatedWEBP.WarmUpLossyAsync(accelerator, method);
        }
    }
}
