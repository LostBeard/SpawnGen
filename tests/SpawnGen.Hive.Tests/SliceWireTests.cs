using SpawnDev.Swarm.Canonical;
using SpawnGen.Engine.Types;
using SpawnGen.Hive;

namespace SpawnGen.Hive.Tests;

/// <summary>The remote-slice messages: what goes in comes out bit for bit; what cannot travel is refused by name; a broken message is refused.</summary>
public class SliceWireTests
{
    static float[] Values(int n, int seed)
    {
        var r = new Random(seed);
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)(r.NextDouble() * 2 - 1);
        v[0] = float.NegativeZero; v[1] = float.Epsilon; v[2] = float.MaxValue; v[3] = float.NaN;   // the bits must survive, not just the value
        return v;
    }

    static void SameBits(float[] a, float[] b)
    {
        Assert.That(b, Has.Length.EqualTo(a.Length));
        for (int i = 0; i < a.Length; i++)
            Assert.That(BitConverter.SingleToInt32Bits(b[i]), Is.EqualTo(BitConverter.SingleToInt32Bits(a[i])), $"value {i}");
    }

    [Test]
    public void A_request_and_its_tensors_travel_bit_for_bit()
    {
        var mask = new MaskBatch(2, 8, 8, Values(128, 3));
        var latent = new LatentBatch(2, 16, 1, 8, 8, Values(2 * 16 * 64, 1))
        {
            Type = "video", DownscaleRatioSpacial = 8, DownscaleRatioTemporal = 4, NoiseMask = mask, BatchIndex = [5, 2],
        };
        var image = new ImageBatch(1, 4, 6, 3, Values(72, 2));
        var id = Guid.NewGuid();
        var sent = new SliceWire.SliceRequest(id, "OpenCL/Ellesmere", "{\"1\":{\"class_type\":\"X\",\"inputs\":{}}}", ["106", "7"],
        [
            new("3", 0, latent), new("4", 0, image), new("4", 1, mask), new("5", 0, 42L), new("5", 1, 0.1), new("5", 2, "text"), new("5", 3, true), new("5", 4, null),
        ], "spawngen:abc");
        var got = SliceWire.DecodeRequest(SliceWire.Encode(sent));
        Assert.That((got.RequestId, got.Backend, got.SliceJson, got.SkillKey), Is.EqualTo((id, sent.Backend, sent.SliceJson, "spawngen:abc")));
        Assert.That(got.OutputNodeIds, Is.EqualTo(new[] { "106", "7" }));
        Assert.That(got.Provided.Select(v => (v.NodeId, v.Slot)), Is.EqualTo(sent.Provided.Select(v => (v.NodeId, v.Slot))));
        var l = (LatentBatch)got.Provided[0].Item!;
        Assert.That(l.Shape, Is.EqualTo(new[] { 2, 16, 1, 8, 8 }));
        SameBits(latent.Data, l.Data);
        Assert.That((l.Type, l.DownscaleRatioSpacial, l.DownscaleRatioTemporal), Is.EqualTo(("video", (int?)8, (int?)4)));
        Assert.That(l.BatchIndex, Is.EqualTo(new[] { 5, 2 }));
        Assert.That(l.NoiseMask!.Shape, Is.EqualTo(new[] { 2, 8, 8 }));
        SameBits(mask.Data, l.NoiseMask.Data);
        var i = (ImageBatch)got.Provided[1].Item!;
        Assert.That(i.Shape, Is.EqualTo(new[] { 1, 4, 6, 3 }));
        SameBits(image.Data, i.Data);
        SameBits(mask.Data, ((MaskBatch)got.Provided[2].Item!).Data);
        Assert.That(got.Provided.Skip(3).Select(v => v.Item), Is.EqualTo(new object?[] { 42L, 0.1, "text", true, null }));
    }

    [Test]
    public void A_latent_without_its_optional_keys_comes_back_without_them()
    {
        var plain = new LatentBatch(1, 4, 2, 2, Values(16, 9));
        var result = SliceWire.DecodeResult(SliceWire.Encode(new SliceWire.SliceResult(Guid.NewGuid(), [new("9", 0, plain)], 1.25)));
        Assert.That(result.RunSeconds, Is.EqualTo(1.25));
        Assert.That(SliceWire.DecodeRequest(SliceWire.Encode(new SliceWire.SliceRequest(Guid.NewGuid(), "cpu", "{}", [], []))).SkillKey, Is.Null);
        var got = (LatentBatch)result.Outputs[0].Item!;
        Assert.That((got.Type, got.DownscaleRatioSpacial, got.DownscaleRatioTemporal, got.NoiseMask, got.BatchIndex), Is.EqualTo(((string?)null, (int?)null, (int?)null, (MaskBatch?)null, (int[]?)null)));
        SameBits(plain.Data, got.Data);
    }

    [Test]
    public void Results_errors_and_cancels_round_trip()
    {
        var id = Guid.NewGuid();
        Assert.That(SliceWire.DecodeCancel(SliceWire.EncodeCancel(id)), Is.EqualTo(id));
        var e = SliceWire.DecodeError(SliceWire.Encode(new SliceWire.SliceError(id, SliceWire.Codes.Backend, "This peer runs on WebGPU/x.")));
        Assert.That((e.RequestId, e.Code, e.Message), Is.EqualTo((id, "backend", "This peer runs on WebGPU/x.")));
        Assert.That(SliceWire.TryRequestId(SliceWire.ErrorType, SliceWire.Encode(new SliceWire.SliceError(id, "x", "y"))), Is.EqualTo(id));
        Assert.That(SliceWire.TryRequestId(SliceWire.ResultType, SliceWire.EncodeCancel(id)), Is.Null, "a cancel is not a result");
    }

    [Test]
    public void What_cannot_travel_is_refused_by_name()
    {
        var nested = LatentBatch.Nested(new LatentBatch(1, 4, 1, 2, 2), LatentBatch.Audio(1, 8, 3));
        Assert.That(() => SliceWire.Encode(new SliceWire.SliceResult(Guid.NewGuid(), [new("7", 0, nested)])),
            Throws.TypeOf<NotSupportedException>().With.Message.Contains("7:0").And.Message.Contains("nested"));
        Assert.That(() => SliceWire.Encode(new SliceWire.SliceResult(Guid.NewGuid(), [new("8", 1, new object())])),
            Throws.TypeOf<NotSupportedException>().With.Message.Contains("8:1").And.Message.Contains("Object"));
    }

    [Test]
    public void A_newer_senders_extensions_are_skipped()
    {
        // what a later SpawnGen adds travels as extensions this version does not know: every message still decodes
        CanonicalExtension[] newer = [new(50, new byte[] { 1, 2, 3 }), new(51, new byte[300])];
        var id = Guid.NewGuid();
        var request = SliceWire.DecodeRequest(SliceWire.Encode(new SliceWire.SliceRequest(id, "cpu", "{}", ["1"], [], "skill-k"), newer));
        Assert.That((request.RequestId, request.SkillKey), Is.EqualTo((id, "skill-k")));
        var result = SliceWire.DecodeResult(SliceWire.Encode(new SliceWire.SliceResult(id, [new("1", 0, 7L)], 0.5), newer));
        Assert.That((result.RunSeconds, result.Outputs[0].Item), Is.EqualTo((0.5, (object)7L)));
        Assert.That(SliceWire.DecodeCancel(SliceWire.EncodeCancel(id, newer)), Is.EqualTo(id));
        Assert.That(SliceWire.DecodeError(SliceWire.Encode(new SliceWire.SliceError(id, "failed", "x"), newer)).Code, Is.EqualTo("failed"));
    }

    [Test]
    public void A_conditioning_travels_with_everything_it_carries()
    {
        var mask = new MaskBatch(1, 4, 4, Values(16, 5));
        var concat = new LatentBatch(1, 4, 2, 2, Values(16, 6));
        var refLatent = new LatentBatch(1, 16, 1, 2, 2, Values(64, 7));
        var full = new SpawnGen.Nodes.ML.CondEntry(Values(2 * 8, 8), [1, 2, 8])
        {
            Strength = 0.75f, Area = new SpawnGen.Nodes.ML.CondArea(8, 16, 64, 32), Mask = mask, StartPercent = 0.1f, EndPercent = 0.9f,
            Pooled = Values(8, 9), Size = new SpawnGen.Nodes.ML.SdxlSize(1024, 768, 0, 8, 1024, 1024), ConcatLatent = concat, ConcatMask = mask,
            Guidance = 3.5, ReferenceLatents = [refLatent], ReferenceLatentsMethod = "index", Lyrics = new HostTensor([1, 2, 4], Values(8, 10)),
            AudioCodes = [1, 63999], T5Ids = [5, 6, 1], FrameRate = 24.0, KeyframeBoxes = Values(6, 11),
        };
        var plain = new SpawnGen.Nodes.ML.CondEntry(Values(4, 12), [1, 1, 4]);
        var sent = new SpawnGen.Nodes.ML.Conditioning([full, plain]);
        var got = (SpawnGen.Nodes.ML.Conditioning)SliceWire.DecodeResult(SliceWire.Encode(new SliceWire.SliceResult(Guid.NewGuid(), [new("enc", 0, sent)]))).Outputs[0].Item!;
        Assert.That(got.Entries, Has.Count.EqualTo(2));
        var e = got.Entries[0];
        SameBits(full.Embeddings, e.Embeddings);
        Assert.That(e.Shape, Is.EqualTo(new[] { 1, 2, 8 }));
        Assert.That((e.Strength, e.Area, e.StartPercent, e.EndPercent, e.Size, e.Guidance, e.ReferenceLatentsMethod, e.FrameRate),
            Is.EqualTo((full.Strength, full.Area, full.StartPercent, full.EndPercent, full.Size, full.Guidance, full.ReferenceLatentsMethod, full.FrameRate)));
        SameBits(mask.Data, e.Mask!.Data);
        SameBits(full.Pooled!, e.Pooled!);
        SameBits(concat.Data, e.ConcatLatent!.Data);
        SameBits(mask.Data, e.ConcatMask!.Data);
        SameBits(refLatent.Data, e.ReferenceLatents!.Single().Data);
        Assert.That(e.ReferenceLatents!.Single().Shape, Is.EqualTo(new[] { 1, 16, 1, 2, 2 }));
        SameBits(full.Lyrics!.Data, e.Lyrics!.Data);
        Assert.That((e.AudioCodes, e.T5Ids), Is.EqualTo((full.AudioCodes, full.T5Ids)));
        SameBits(full.KeyframeBoxes!, e.KeyframeBoxes!);
        var p = got.Entries[1];
        Assert.That((p.Strength, p.Area, p.Mask, p.Pooled, p.T5Ids, p.EndPercent), Is.EqualTo((1f, (SpawnGen.Nodes.ML.CondArea?)null, (MaskBatch?)null, (float[]?)null, (int[]?)null, 1f)));
    }

    [Test]
    public void Every_conditioning_field_is_carried_or_refused_by_name()
    {
        // A field added to CondEntry must be added to the wire (or refused there) before it can travel: otherwise a peer would sample without it.
        var known = new[] { "Embeddings", "Shape", "Strength", "Area", "Mask", "StartPercent", "EndPercent", "Pooled", "Size", "Control", "ControlApplyToUncond",
            "ConcatLatent", "ConcatMask", "Guidance", "ReferenceLatents", "ReferenceLatentsMethod", "Lyrics", "AudioCodes", "T5Ids", "FrameRate", "KeyframeBoxes", "GuideAttention" };
        var fields = typeof(SpawnGen.Nodes.ML.CondEntry).GetProperties().Where(p => p.Name != "EqualityContract").Select(p => p.Name).Order().ToArray();
        Assert.That(fields, Is.EqualTo(known.Order().ToArray()), "update SliceWire's CONDITIONING (and this list) for the new field");
        var guided = new SpawnGen.Nodes.ML.Conditioning([new SpawnGen.Nodes.ML.CondEntry([1f], [1, 1, 1]) { GuideAttention = [] }]);
        Assert.That(() => SliceWire.Encode(new SliceWire.SliceResult(Guid.NewGuid(), [new("g", 0, guided)])),
            Throws.TypeOf<NotSupportedException>().With.Message.Contains("g:0").And.Message.Contains("guide attention"));
    }

    [Test]
    public void A_broken_message_is_refused()
    {
        var good = SliceWire.Encode(new SliceWire.SliceResult(Guid.NewGuid(), [new("9", 0, new MaskBatch(1, 4, 4, Values(16, 4)))]));
        Assert.That(() => SliceWire.DecodeResult(good.AsMemory(0, good.Length - 4)), Throws.InstanceOf<Exception>(), "cut short");
        Assert.That(() => SliceWire.DecodeRequest(good), Throws.TypeOf<CanonicalFormatException>(), "a result is not a request");
        var longer = good.Concat(new byte[] { 0 }).ToArray();
        Assert.That(() => SliceWire.DecodeResult(longer), Throws.TypeOf<CanonicalFormatException>(), "trailing bytes");
    }
}
