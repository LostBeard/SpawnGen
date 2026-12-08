using ILGPU;
using ILGPU.Runtime.CPU;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// What a workflow's save nodes need prepared before their first save (CodecWarmUp; 2026-12-07: first mp3 / opus / WebP method-0 saves took
/// 50-60 s in Chrome on an RTX 2060, nearly all of it compiling): the audio work by node type, the lossy WebP methods the Save Animated WEBP
/// nodes are set to (a lossless one needs no lossy method); and running a plan encodes a tiny animation per method.
/// </summary>
public class CodecWarmUpTests
{
    static (string, IReadOnlyDictionary<string, object?>) Node(string type, params (string, object?)[] widgets) =>
        (type, widgets.ToDictionary(w => w.Item1, w => w.Item2));

    [Test]
    public void The_plan_is_what_the_workflows_save_nodes_use()
    {
        var plan = CodecWarmUp.For([
            Node("KokoroTextToSpeech"), Node("SaveAudioAdvanced", ("format", "mp3")),
            Node("SaveAnimatedWEBP", ("lossless", false), ("method", "fastest")), Node("SaveAnimatedWEBP", ("lossless", true), ("method", "slowest")),
            Node("SaveAnimatedWEBP", ("lossless", false), ("method", "default")),
        ]);
        Assert.That(plan.Audio, Is.EqualTo(CodecsAudio.Work.FlacEncode | CodecsAudio.Work.Opus | CodecsAudio.Work.Mp3));
        Assert.That(plan.WebPLossyMethods, Is.EqualTo(new[] { 0, 4 }), "the lossless node needs no lossy method");
        Assert.That(CodecWarmUp.For([Node("SaveImage"), Node("KSampler")]).IsEmpty, Is.True, "a picture workflow needs nothing prepared");
    }

    [Test]
    public async Task Running_a_webp_plan_encodes_with_each_method()
    {
        using var context = Context.Create(b => b.CPU());
        using var accelerator = context.CreateCPUAccelerator(0);
        await CodecWarmUp.RunAsync(accelerator, new CodecWarmUp.Plan(CodecsAudio.Work.None, [0, 6]));
    }
}
