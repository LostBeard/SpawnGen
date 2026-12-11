using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// LTX-Video asks for packed RGBA8 frames (a quarter of the float frames' memory: 2026-12-10, TJ's 1344x960 x 257 decode went from 3,080
/// tiles to 108) only when every node reading its frames is a saver that writes those bytes as they are; any other reader keeps the floats.
/// </summary>
public class LtxPackedFramesTests
{
    static NodeContext Context(string nodeId, string prompt) =>
        (NodeContext)Activator.CreateInstance(typeof(NodeContext), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance, null,
            [nodeId, "LtxVideo", null!, CancellationToken.None, null, new Lazy<string>(() => prompt), null, null, null, 0], null)!;

    [TestCase("""{"1":{"class_type":"LtxVideo","inputs":{}},"2":{"class_type":"SaveAnimatedWEBP","inputs":{"images":["1",0]}}}""", true, TestName = "The examples' graph: one WebP saver")]
    [TestCase("""{"1":{"class_type":"LtxVideo","inputs":{}},"2":{"class_type":"SaveAnimatedWEBP","inputs":{"images":["1",0]}},"3":{"class_type":"PreviewImage","inputs":{"images":["1",0]}}}""", true, TestName = "Two savers")]
    [TestCase("""{"1":{"class_type":"LtxVideo","inputs":{}},"2":{"class_type":"SaveAnimatedWEBP","inputs":{"images":["1",0]}},"3":{"class_type":"ImageScale","inputs":{"image":["1",0]}}}""", false, TestName = "A saver and a node that needs floats")]
    [TestCase("""{"1":{"class_type":"LtxVideo","inputs":{}},"3":{"class_type":"CreateVideo","inputs":{"images":["1",0],"fps":["1",1]}}}""", false, TestName = "Create Video reads the floats")]
    [TestCase("""{"1":{"class_type":"LtxVideo","inputs":{}},"2":{"class_type":"SaveAnimatedWEBP","inputs":{"images":["9",0],"fps":["1",1]}}}""", false, TestName = "Only the frame rate is read: no frame readers")]
    [TestCase("""{"1":{"class_type":"LtxVideo","inputs":{}}}""", false, TestName = "Nothing reads the frames")]
    [TestCase("not json", false, TestName = "Unreadable prompt text keeps the floats")]
    public void Packed_frames_only_when_only_savers_read_them(string prompt, bool expected) =>
        Assert.That(VideoFrames.OnlySaversRead(Context("1", prompt)), Is.EqualTo(expected));
}
