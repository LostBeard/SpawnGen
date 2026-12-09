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
    public sealed record Plan(CodecsAudio.Work Audio, IReadOnlyList<int> WebPLossyMethods)
    {
        public bool IsEmpty => Audio == CodecsAudio.Work.None && WebPLossyMethods.Count == 0;
    }

    /// <summary>The plan for a workflow's nodes (class type and widget values).</summary>
    public static Plan For(IEnumerable<(string ClassType, IReadOnlyDictionary<string, object?> Widgets)> nodes)
    {
        var audio = CodecsAudio.Work.None;
        var methods = new SortedSet<int>();
        foreach (var (type, widgets) in nodes)
        {
            audio |= CodecsAudio.WorkFor(type);
            if (type == "SaveAnimatedWEBP" && widgets.GetValueOrDefault("lossless") is false)
                methods.Add((widgets.GetValueOrDefault("method") as string) switch { "fastest" => 0, "slowest" => 6, _ => 4 });
        }
        return new Plan(audio, [.. methods]);
    }

    /// <summary>Runs <paramref name="plan"/> on <paramref name="accelerator"/>: the audio encoders' own warm-ups, one tiny lossy WebP animation per method.</summary>
    public static async Task RunAsync(Accelerator accelerator, Plan plan, CancellationToken cancellationToken = default)
    {
        if (plan.Audio != CodecsAudio.Work.None) await CodecsAudio.WarmUpAsync(accelerator, plan.Audio);
        foreach (var method in plan.WebPLossyMethods)
        {
            cancellationToken.ThrowIfCancellationRequested();
            // two different frames with detail (identical or blank frames let the animation encoder skip most of its stages, so they would not
            // prepare what a real clip uses: measured 2026-12-07, a 16x16 blank warm-up left a 512x352 method-6 save at 23 s)
            var data = new float[2 * 64 * 64 * 3];
            var random = new Random(1);
            for (int i = 0; i < data.Length; i++) data[i] = (float)random.NextDouble();
            using var frames = new ImageBatch(2, 64, 64, 3, data);
            await SaveAnimatedWEBP.EncodeAsync(frames, 6.0, 80, accelerator, lossless: false, method: method);
            // the libwebp alpha path, which these two frames never reach (blended sub-frames of a real clip do)
            await SaveAnimatedWEBP.WarmUpLossyAsync(accelerator, method);
        }
    }
}
