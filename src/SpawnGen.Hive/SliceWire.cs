using System.Runtime.InteropServices;
using System.Text;
using SpawnDev.Swarm.Canonical;
using SpawnGen.Engine.Types;

namespace SpawnGen.Hive;

/// <summary>
/// The remote-slice messages (Hive M4) as SpawnDev.Swarm session payloads. SpawnGen owns application types 0x200..0x2FF
/// (PLAN-Hive's allocation; SpawnDev.AI holds 0x100..0x1FF). Tensors travel as raw little-endian float32 bytes with their shape,
/// never as JSON or base64.
/// </summary>
public static class SliceWire
{
    /// <summary>A slice to run: on the bulk channel.</summary>
    public const ushort RequestType = 0x200;
    /// <summary>The slice's outputs: on the bulk channel.</summary>
    public const ushort ResultType = 0x201;
    /// <summary>Stop a running slice: on the control channel (never waits behind a tensor).</summary>
    public const ushort CancelType = 0x202;
    /// <summary>The slice did not run, or failed: on the control channel.</summary>
    public const ushort ErrorType = 0x203;
    /// <summary>A node of the slice reports progress (a sampler's steps): on the control channel.</summary>
    public const ushort ProgressType = 0x204;
    /// <summary>A node of the slice sends a preview picture (PNG): on the bulk channel.</summary>
    public const ushort PreviewType = 0x205;

    /// <summary>The largest message a session carries by default (SwarmSession.MaxMessageBytes).</summary>
    public const int MaxMessageBytes = 64 * 1024 * 1024;

    // The tags stay fixed from here on: what a later version adds travels as an extension (the last field of every message), which an
    // older receiver skips (Swarm 0.2.5; the whole-hive upgrade with Hive 0.2.0).
    const string RequestTag = "spawngen.slice.request", ResultTag = "spawngen.slice.result",
        CancelTag = "spawngen.slice.cancel", ErrorTag = "spawngen.slice.error", ProgressTag = "spawngen.slice.progress", PreviewTag = "spawngen.slice.preview";

    /// <summary>Extension tags SpawnGen writes (ascending). Request: the hive skill. Result: the peer's seconds from receipt to answer.</summary>
    public const ushort SkillKeyExtension = 1, RunSecondsExtension = 2;
    /// <summary>The progress message (no steps) a peer sends when it starts on a node of the slice; the requester's UI names the node.</summary>
    public const string Working = "working";
    /// <summary>Every message type a slice uses: what a connection's holder hands on to a <see cref="RelayedSliceSession"/>.</summary>
    public static IReadOnlyList<ushort> MessageTypes { get; } = [RequestType, ResultType, CancelType, ErrorType, ProgressType, PreviewType];

    /// <summary>Reserves SpawnGen's message types on a session (before Start): a newer peer's unknown 0x2xx message is dropped, not a close.</summary>
    public static void Reserve(SpawnDev.Swarm.Transport.SwarmSession session) => session.ReserveRange(0x200, 0x2FF);

    /// <summary>One value of a node's output (or a provided one): a LATENT, IMAGE or MASK tensor, or a scalar (long, double, string, bool, null).</summary>
    public sealed record Value(string NodeId, int Slot, object? Item);

    /// <param name="SkillKey">The hive skill the slice belongs to (SliceSkills.Of), so the peer can time it per skill; null outside a hive.</param>
    public sealed record SliceRequest(Guid RequestId, string Backend, string SliceJson, IReadOnlyList<string> OutputNodeIds, IReadOnlyList<Value> Provided,
        string? SkillKey = null);
    /// <param name="RunSeconds">How long the peer's executor took (the rest of the round trip is transfer and queueing).</param>
    public sealed record SliceResult(Guid RequestId, IReadOnlyList<Value> Outputs, double RunSeconds = 0);
    public sealed record SliceError(Guid RequestId, string Code, string Message);
    public sealed record SliceProgress(Guid RequestId, string NodeId, double Value, double Max, string? Message);
    public sealed record SlicePreview(Guid RequestId, string NodeId, byte[] Png);

    /// <summary>Error codes a peer answers with.</summary>
    public static class Codes
    {
        public const string BadRequest = "bad-request", Backend = "backend", Unsupported = "unsupported", Failed = "failed", Cancelled = "cancelled";
    }

    // ---- encode ----

    /// <param name="extra">Further extensions (tags above SpawnGen's own), as a newer sender would add them.</param>
    public static byte[] Encode(SliceRequest r, IReadOnlyList<CanonicalExtension>? extra = null)
    {
        var ext = new List<CanonicalExtension>();
        if (r.SkillKey is { } key) ext.Add(new(SkillKeyExtension, Encoding.UTF8.GetBytes(key)));
        return new CanonicalWriter().Tag(RequestTag).Bytes(r.RequestId.ToByteArray()).String(r.Backend).String(r.SliceJson)
            .List(r.OutputNodeIds.ToArray(), (w, s) => w.String(s)).List(r.Provided.ToArray(), WriteValue).Extensions(With(ext, extra)).ToArray();
    }

    public static byte[] Encode(SliceResult r, IReadOnlyList<CanonicalExtension>? extra = null)
    {
        var seconds = new byte[8];
        BitConverter.TryWriteBytes(seconds, BitConverter.DoubleToInt64Bits(r.RunSeconds));
        return new CanonicalWriter().Tag(ResultTag).Bytes(r.RequestId.ToByteArray()).List(r.Outputs.ToArray(), WriteValue)
            .Extensions(With([new(RunSecondsExtension, seconds)], extra)).ToArray();
    }

    public static byte[] EncodeCancel(Guid requestId, IReadOnlyList<CanonicalExtension>? extra = null) =>
        new CanonicalWriter().Tag(CancelTag).Bytes(requestId.ToByteArray()).Extensions(With([], extra)).ToArray();

    public static byte[] Encode(SliceError e, IReadOnlyList<CanonicalExtension>? extra = null) =>
        new CanonicalWriter().Tag(ErrorTag).Bytes(e.RequestId.ToByteArray()).String(e.Code).String(e.Message).Extensions(With([], extra)).ToArray();

    public static byte[] Encode(SliceProgress p, IReadOnlyList<CanonicalExtension>? extra = null) =>
        new CanonicalWriter().Tag(ProgressTag).Bytes(p.RequestId.ToByteArray()).String(p.NodeId).U64((ulong)BitConverter.DoubleToInt64Bits(p.Value))
            .U64((ulong)BitConverter.DoubleToInt64Bits(p.Max)).Optional(p.Message, (w, m) => w.String(m)).Extensions(With([], extra)).ToArray();

    public static byte[] Encode(SlicePreview p, IReadOnlyList<CanonicalExtension>? extra = null) =>
        new CanonicalWriter().Tag(PreviewTag).Bytes(p.RequestId.ToByteArray()).String(p.NodeId).Bytes(p.Png).Extensions(With([], extra)).ToArray();

    public static SliceProgress DecodeProgress(ReadOnlyMemory<byte> payload)
    {
        var r = Reader(payload).ExpectTag(ProgressTag);
        var result = new SliceProgress(Id(r), r.String(), BitConverter.Int64BitsToDouble((long)r.U64()), BitConverter.Int64BitsToDouble((long)r.U64()), r.OptionalRef(x => x.String()));
        r.Extensions();
        r.End();
        return result;
    }

    public static SlicePreview DecodePreview(ReadOnlyMemory<byte> payload)
    {
        var r = Reader(payload).ExpectTag(PreviewTag);
        var result = new SlicePreview(Id(r), r.String(), r.Bytes());
        r.Extensions();
        r.End();
        return result;
    }

    static List<CanonicalExtension> With(List<CanonicalExtension> own, IReadOnlyList<CanonicalExtension>? extra)
    {
        if (extra is not null) own.AddRange(extra);
        return own;
    }

    static string? ExtensionText(IReadOnlyList<CanonicalExtension> ext, ushort tag) =>
        ext.FirstOrDefault(e => e.Tag == tag) is { Value.Length: > 0 } hit ? Encoding.UTF8.GetString(hit.Value.Span) : null;

    // ---- decode ----

    public static SliceRequest DecodeRequest(ReadOnlyMemory<byte> payload)
    {
        var r = Reader(payload).ExpectTag(RequestTag);
        var result = new SliceRequest(Id(r), r.String(), r.String(), r.List(x => x.String()), r.List(ReadValue));
        var ext = r.Extensions();
        r.End();
        return result with { SkillKey = ExtensionText(ext, SkillKeyExtension) };
    }

    public static SliceResult DecodeResult(ReadOnlyMemory<byte> payload)
    {
        var r = Reader(payload).ExpectTag(ResultTag);
        var result = new SliceResult(Id(r), r.List(ReadValue));
        var ext = r.Extensions();
        r.End();
        return ext.FirstOrDefault(e => e.Tag == RunSecondsExtension) is { Value.Length: 8 } secs
            ? result with { RunSeconds = BitConverter.Int64BitsToDouble(BitConverter.ToInt64(secs.Value.Span)) } : result;
    }

    public static Guid DecodeCancel(ReadOnlyMemory<byte> payload)
    {
        var r = Reader(payload).ExpectTag(CancelTag);
        var id = Id(r);
        r.Extensions();
        r.End();
        return id;
    }

    public static SliceError DecodeError(ReadOnlyMemory<byte> payload)
    {
        var r = Reader(payload).ExpectTag(ErrorTag);
        var result = new SliceError(Id(r), r.String(), r.String());
        r.Extensions();
        r.End();
        return result;
    }

    /// <summary>The request id of any of the four messages (the field after the tag), or null when the payload is not one.</summary>
    public static Guid? TryRequestId(ushort type, ReadOnlyMemory<byte> payload)
    {
        try
        {
            var r = Reader(payload).ExpectTag(type switch
            {
                RequestType => RequestTag, ResultType => ResultTag, CancelType => CancelTag, ErrorType => ErrorTag, ProgressType => ProgressTag, PreviewType => PreviewTag,
                _ => throw new CanonicalFormatException("not a slice message"),
            });
            return Id(r);
        }
        catch (CanonicalFormatException) { return null; }
    }

    static CanonicalReader Reader(ReadOnlyMemory<byte> payload) => new(payload, MaxMessageBytes);

    /// <summary>
    /// Brings every tensor a value holds to the host, nested ones included (a LATENT's noise mask; a CONDITIONING's mask, concat latent,
    /// reference latents and lyrics), so it can be encoded: the one host copy the wire needs.
    /// </summary>
    public static async Task ToHostAsync(object? item)
    {
        switch (item)
        {
            case LatentBatch l:
                await l.ToHostAsync().ConfigureAwait(false);
                if (l.NoiseMask is { } nm) await nm.ToHostAsync().ConfigureAwait(false);
                break;
            case HostTensor t: await t.ToHostAsync().ConfigureAwait(false); break;
            case SpawnGen.Nodes.ML.Conditioning c:
                foreach (var e in c.Entries)
                {
                    if (e.Mask is { } m) await m.ToHostAsync().ConfigureAwait(false);
                    if (e.ConcatLatent is { } cl) await ToHostAsync(cl).ConfigureAwait(false);
                    if (e.ConcatMask is { } cm) await cm.ToHostAsync().ConfigureAwait(false);
                    foreach (var r in e.ReferenceLatents ?? []) await ToHostAsync(r).ConfigureAwait(false);
                    if (e.Lyrics is { } ly) await ly.ToHostAsync().ConfigureAwait(false);
                }
                break;
        }
    }

    static Guid Id(CanonicalReader r)
    {
        var b = r.Bytes();
        if (b.Length != 16) throw new CanonicalFormatException($"a request id is 16 bytes, this one {b.Length}");
        return new Guid(b);
    }

    // ---- values ----

    const byte Null = 0, Latent = 1, Image = 2, Mask = 3, Cond = 4, Int = 10, Real = 11, Text = 12, Flag = 13;

    static void WriteValue(CanonicalWriter w, Value v)
    {
        w.String(v.NodeId).U32(checked((uint)v.Slot));
        WriteItem(w, v.Item, $"{v.NodeId}:{v.Slot}");
    }

    static void WriteItem(CanonicalWriter w, object? item, string where)
    {
        switch (item)
        {
            case null: w.U8(Null); break;
            case LatentBatch l:
                if (l.IsNested) throw new NotSupportedException($"{where}: a nested (video + audio) LATENT does not travel to a peer yet.");
                w.U8(Latent); Tensor(w, l);
                w.Optional(l.Type, (x, s) => x.String(s));
                w.Optional(l.DownscaleRatioSpacial, (x, n) => x.I64(n));
                w.Optional(l.DownscaleRatioTemporal, (x, n) => x.I64(n));
                w.Optional(l.NoiseMask, (x, m) => Tensor(x, m));
                w.Optional(l.BatchIndex, (x, ix) => x.List(ix, (y, i) => y.I64(i)));
                break;
            case ImageBatch i: w.U8(Image); Tensor(w, i); break;
            case SpawnGen.Nodes.ML.Conditioning c: w.U8(Cond); WriteConditioning(w, c, where); break;
            case MaskBatch m: w.U8(Mask); Tensor(w, m); break;
            case long n: w.U8(Int).I64(n); break;
            case int n: w.U8(Int).I64(n); break;
            case double d: w.U8(Real).U64((ulong)BitConverter.DoubleToInt64Bits(d)); break;
            case float f: w.U8(Real).U64((ulong)BitConverter.DoubleToInt64Bits(f)); break;
            case string s: w.U8(Text).String(s); break;
            case bool b: w.U8(Flag).Bool(b); break;
            default: throw new NotSupportedException($"{where}: a {item.GetType().Name} does not travel to a peer (LATENT, IMAGE, MASK and scalars do).");
        }
    }

    /// <summary>The shape, then the values as little-endian float32 bytes (the host copy: the caller brought the tensor to the host).</summary>
    static void Tensor(CanonicalWriter w, HostTensor t)
    {
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("The slice wire is little-endian.");
        w.List(t.Shape, (x, d) => x.U32(checked((uint)d)));
        w.Bytes(MemoryMarshal.AsBytes(t.Data.AsSpan()));
    }

    static Value ReadValue(CanonicalReader r)
    {
        string node = r.String();
        int slot = checked((int)r.U32());
        return new Value(node, slot, ReadItem(r));
    }

    static object? ReadItem(CanonicalReader r)
    {
        byte kind = r.U8();
        switch (kind)
        {
            case Null: return null;
            case Latent:
            {
                var (shape, data) = ReadTensor(r);
                return new LatentBatch(shape, data)
                {
                    Type = r.OptionalRef(x => x.String()),
                    DownscaleRatioSpacial = r.OptionalValue(x => checked((int)x.I64())),
                    DownscaleRatioTemporal = r.OptionalValue(x => checked((int)x.I64())),
                    NoiseMask = r.OptionalRef(x => { var (s, d) = ReadTensor(x); return Mask3(s, d); }),
                    BatchIndex = r.OptionalRef(x => x.List(y => checked((int)y.I64())).ToArray()),
                };
            }
            case Image:
            {
                var (s, d) = ReadTensor(r);
                if (s.Length != 4) throw new CanonicalFormatException($"an IMAGE is 4-D, this one {s.Length}-D");
                return new ImageBatch(s[0], s[1], s[2], s[3], d);
            }
            case Mask: { var (s, d) = ReadTensor(r); return Mask3(s, d); }
            case Cond: return ReadConditioning(r);
            case Int: return r.I64();
            case Real: return BitConverter.Int64BitsToDouble((long)r.U64());
            case Text: return r.String();
            case Flag: return r.Bool();
            default: throw new CanonicalFormatException($"unknown value kind {kind}");
        }
    }

    // ---- CONDITIONING: every entry's text context and the plain data that limits or adds to it. What is not data (a ControlNet use holds
    // patch delegates; a guide's attention entries are not measured on the wire yet) is refused by name, never dropped silently. ----

    static void WriteConditioning(CanonicalWriter w, SpawnGen.Nodes.ML.Conditioning c, string where)
    {
        foreach (var e in c.Entries)
        {
            if (e.Control is not null) throw new NotSupportedException($"{where}: a CONDITIONING with a ControlNet applied does not travel to a peer yet (send the slice with its Apply ControlNet node).");
            if (e.GuideAttention is not null) throw new NotSupportedException($"{where}: a CONDITIONING with LTX guide attention entries does not travel to a peer yet.");
            if (e.ControlApplyToUncond) throw new NotSupportedException($"{where}: a CONDITIONING with a ControlNet applied to the negative does not travel to a peer yet.");
        }
        w.List(c.Entries.ToArray(), (x, e) =>
        {
            x.List(e.Shape, (y, d) => y.U32(checked((uint)d)));
            x.Bytes(MemoryMarshal.AsBytes(e.Embeddings.AsSpan()));
            x.U32(BitConverter.SingleToUInt32Bits(e.Strength));
            x.Optional(e.Area, (y, a) => y.U64((ulong)BitConverter.DoubleToInt64Bits(a.X)).U64((ulong)BitConverter.DoubleToInt64Bits(a.Y))
                .U64((ulong)BitConverter.DoubleToInt64Bits(a.Width)).U64((ulong)BitConverter.DoubleToInt64Bits(a.Height)).Bool(a.Fractional));
            x.Optional(e.Mask, (y, m) => Tensor(y, m));
            x.U32(BitConverter.SingleToUInt32Bits(e.StartPercent)).U32(BitConverter.SingleToUInt32Bits(e.EndPercent));
            x.Optional(e.Pooled, (y, v) => y.Bytes(MemoryMarshal.AsBytes(v.AsSpan())));
            x.Optional(e.Size, (y, z) => y.I64(z.Width).I64(z.Height).I64(z.CropW).I64(z.CropH).I64(z.TargetWidth).I64(z.TargetHeight));
            x.Optional(e.ConcatLatent, (y, l) => WriteItem(y, l, where + " concat_latent_image"));
            x.Optional(e.ConcatMask, (y, m) => Tensor(y, m));
            x.Optional(e.Guidance, (y, g) => y.U64((ulong)BitConverter.DoubleToInt64Bits(g)));
            x.Optional(e.ReferenceLatents?.ToArray(), (y, list) => y.List(list, (z, l) => WriteItem(z, l, where + " reference_latents")));
            x.Optional(e.ReferenceLatentsMethod, (y, m) => y.String(m));
            x.Optional(e.Lyrics, (y, t) => { y.List(t.Shape, (z, d) => z.U32(checked((uint)d))); y.Bytes(MemoryMarshal.AsBytes(t.Data.AsSpan())); });
            x.Optional(e.AudioCodes, (y, codes) => y.List(codes, (z, v) => z.I64(v)));
            x.Optional(e.T5Ids, (y, ids) => y.List(ids, (z, v) => z.I64(v)));
            x.Optional(e.FrameRate, (y, f) => y.U64((ulong)BitConverter.DoubleToInt64Bits(f)));
            x.Optional(e.KeyframeBoxes, (y, v) => y.Bytes(MemoryMarshal.AsBytes(v.AsSpan())));
        });
    }

    static float[] Floats(CanonicalReader r)
    {
        var b = r.BytesSlice();
        if (b.Length % 4 != 0) throw new CanonicalFormatException("a float list that is not whole floats");
        var v = new float[b.Length / 4];
        b.Span.CopyTo(MemoryMarshal.AsBytes(v.AsSpan()));
        return v;
    }

    static double F64(CanonicalReader r) => BitConverter.Int64BitsToDouble((long)r.U64());

    static SpawnGen.Nodes.ML.Conditioning ReadConditioning(CanonicalReader r) => new(r.List(x =>
    {
        var shape = x.List(y => checked((int)y.U32())).ToArray();
        var emb = Floats(x);
        long count = 1; foreach (var d in shape) count *= d;
        if (emb.LongLength != count) throw new CanonicalFormatException($"a conditioning of shape [{string.Join(",", shape)}] with {emb.Length} values");
        return new SpawnGen.Nodes.ML.CondEntry(emb, shape)
        {
            Strength = BitConverter.UInt32BitsToSingle(x.U32()),
            Area = x.OptionalValue(y => new SpawnGen.Nodes.ML.CondArea(F64(y), F64(y), F64(y), F64(y), y.Bool())),
            Mask = x.OptionalRef(y => { var (s, d) = ReadTensor(y); return Mask3(s, d); }),
            StartPercent = BitConverter.UInt32BitsToSingle(x.U32()),
            EndPercent = BitConverter.UInt32BitsToSingle(x.U32()),
            Pooled = x.OptionalRef(Floats),
            Size = x.OptionalValue(y => new SpawnGen.Nodes.ML.SdxlSize(checked((int)y.I64()), checked((int)y.I64()), checked((int)y.I64()), checked((int)y.I64()),
                checked((int)y.I64()), checked((int)y.I64()))),
            ConcatLatent = x.OptionalRef(y => ReadItem(y) as LatentBatch ?? throw new CanonicalFormatException("concat_latent_image is not a LATENT")),
            ConcatMask = x.OptionalRef(y => { var (s, d) = ReadTensor(y); return Mask3(s, d); }),
            Guidance = x.OptionalValue(F64),
            ReferenceLatents = x.OptionalRef(y => (IReadOnlyList<LatentBatch>)y.List(z => ReadItem(z) as LatentBatch ?? throw new CanonicalFormatException("a reference latent is not a LATENT"))),
            ReferenceLatentsMethod = x.OptionalRef(y => y.String()),
            Lyrics = x.OptionalRef(y => { var s = y.List(z => checked((int)z.U32())).ToArray(); return new HostTensor(s, Floats(y)); }),
            AudioCodes = x.OptionalRef(y => y.List(z => checked((int)z.I64())).ToArray()),
            T5Ids = x.OptionalRef(y => y.List(z => checked((int)z.I64())).ToArray()),
            FrameRate = x.OptionalValue(F64),
            KeyframeBoxes = x.OptionalRef(Floats),
        };
    }));

    static MaskBatch Mask3(int[] s, float[] d) =>
        s.Length == 3 ? new MaskBatch(s[0], s[1], s[2], d) : throw new CanonicalFormatException($"a MASK is 3-D, this one {s.Length}-D");

    static (int[] Shape, float[] Data) ReadTensor(CanonicalReader r)
    {
        var shape = r.List(x => checked((int)x.U32())).ToArray();
        if (shape.Length is < 1 or > 8) throw new CanonicalFormatException($"a tensor of {shape.Length} dimensions");
        long count = 1;
        foreach (var d in shape) { if (d < 0) throw new CanonicalFormatException("a negative dimension"); count *= d; }
        var bytes = r.BytesSlice();   // a view into the message: the one copy is into the tensor's own array
        if (bytes.Length != count * sizeof(float)) throw new CanonicalFormatException($"shape [{string.Join(",", shape)}] needs {count * 4} bytes, the message has {bytes.Length}");
        var data = new float[count];
        bytes.Span.CopyTo(MemoryMarshal.AsBytes(data.AsSpan()));
        return (shape, data);
    }
}
