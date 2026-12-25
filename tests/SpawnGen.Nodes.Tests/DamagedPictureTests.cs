using System.Collections.Concurrent;
using System.Diagnostics;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// Pictures and sounds of strangers, damaged: small files cut at every byte, with every byte changed, and with several places changed at random. Every reader has to come to an end soon, take memory that fits the file, and
/// answer damage with InvalidDataException (or NotSupportedException for a kind it does not read), or with a picture. Anything else is an error nobody wrote: it would reach the user as "Index was outside the bounds of the array".
/// </summary>
public partial class DamagedPictureTests
{
    static ImageBatch Picture(int frames, int channels) { var data = new float[frames * 17 * 24 * channels]; for (int i = 0; i < data.Length; i++) data[i] = i * 7919 % 256 / 255f; return new ImageBatch(frames, 17, 24, channels, data); }

    static readonly Dictionary<string, (byte[] File, Action<byte[]> Read)> Kinds = new()
    {
        ["PNG"] = (PngWriter.Encode(Picture(1, 3), 0, new Dictionary<string, string> { ["prompt"] = "{\"1\": {}}", ["workflow"] = new string('w', 300) }), ReadPng),
        ["PNG with alpha, 16 bits"] = (PngWriter.Encode(Picture(1, 4), bitDepth: 16), ReadPng),
        ["APNG"] = (PngWriter.EncodeAnimated(Picture(3, 4), 40), ReadPng),
        ["JPEG"] = (JpegBaseline, d => JpegReader.Decode(d)), ["JPEG, progressive"] = (JpegProgressive, d => JpegReader.Decode(d)), ["JPEG, restarts"] = (JpegRestarts, d => JpegReader.Decode(d)), ["JPEG, grey"] = (JpegGrey, d => JpegReader.Decode(d)),
        ["WAV"] = (WavFile.Encode(new AudioClip([Enumerable.Range(0, 200).Select(i => MathF.Sin(i)).ToArray(), Enumerable.Range(0, 200).Select(i => MathF.Cos(i)).ToArray()], 8000)), d => WavFile.Decode(d)),
    };

    static void ReadPng(byte[] data)
    {
        // each on its own: one that refuses the file must not hide the next
        Action[] all = [() => PngReader.Decode(data, out _), () => PngReader.Decode(data, out _, pillowRgb: true), () => PngReader.DecodeAnimation(data), () => PngReader.ReadText(data), () => PngReader.ReadTextAsync(data.Length, Slice).GetAwaiter().GetResult(), () => PngReader.ReadLayoutAsync(data.Length, Slice).GetAwaiter().GetResult()];
        Exception? refused = null; foreach (var read in all) try { read(); } catch (Exception e) when (e is InvalidDataException or NotSupportedException) { refused = e; }
        if (refused != null) throw refused;
        Task<byte[]> Slice(long at, int length) => Task.FromResult(at < 0 || at > data.Length ? throw new ArgumentOutOfRangeException(nameof(at)) : data.AsSpan((int)at, (int)Math.Min(length, data.Length - at)).ToArray());
    }

    static void Judge(string kind, byte[] file, string what, ConcurrentDictionary<string, string> wrong)
    {
        long before = GC.GetAllocatedBytesForCurrentThread(); var watch = Stopwatch.StartNew();
        try { Kinds[kind].Read(file); }
        catch (InvalidDataException) { }
        catch (NotSupportedException) { }
        catch (Exception e) { wrong.TryAdd($"{e.GetType().Name} {e.StackTrace?.Split('\n').FirstOrDefault(l => l.Contains(" at SpawnGen.Nodes.Core."))?.Trim()}", what); }
        long taken = GC.GetAllocatedBytesForCurrentThread() - before;
        if (watch.ElapsedMilliseconds > 3000) wrong.TryAdd("time", $"{what}: {watch.ElapsedMilliseconds} ms"); if (taken > 96L << 20) wrong.TryAdd("memory", $"{what}: {taken >> 20} MB for {file.Length} bytes");
    }

    static void All(string kind, IEnumerable<(byte[] File, string What)> files)
    {
        var wrong = new ConcurrentDictionary<string, string>(); int n = 0;
        Parallel.ForEach(Partitioner.Create(files, EnumerablePartitionerOptions.NoBuffering), new ParallelOptions { MaxDegreeOfParallelism = 4 }, f => { Interlocked.Increment(ref n); Judge(kind, f.File, f.What, wrong); });
        TestContext.Out.WriteLine($"{kind}: {n} files of about {Kinds[kind].File.Length} bytes"); Assert.That(wrong.Select(w => $"{w.Value}: {w.Key}"), Is.Empty);
    }

    static IEnumerable<string> Names => Kinds.Keys;

    [TestCaseSource(nameof(Names))]
    public void Cut_at_every_byte(string kind) { var whole = Kinds[kind].File; Kinds[kind].Read(whole); All(kind, Enumerable.Range(0, whole.Length).Select(cut => (whole[..cut], $"cut at {cut}"))); }

    [TestCaseSource(nameof(Names))]
    public void With_every_byte_changed(string kind)
    {
        var whole = Kinds[kind].File;
        // the first 700 bytes hold every header; the data behind them is all alike
        All(kind, from at in Enumerable.Range(0, Math.Min(whole.Length, 700)) from value in new[] { 0x00, 0x01, 0x7F, 0x80, 0xFF, whole[at] ^ 0x01, whole[at] ^ 0x10, whole[at] + 1 & 255 } select (whole.Select((b, i) => i == at ? (byte)value : b).ToArray(), $"byte {at} is {value:X2}"));
    }

    [TestCaseSource(nameof(Names))]
    public void Damaged_at_random(string kind)
    {
        var whole = Kinds[kind].File;
        All(kind, Enumerable.Range(0, 4000).Select(seed =>
        {
            var random = new Random(seed); var file = whole.ToList();
            for (int n = random.Next(1, 6); n > 0 && file.Count > 8; n--)
            {
                int at = random.Next(file.Count), length = Math.Min(random.Next(1, 20), file.Count - at);
                switch (random.Next(4)) { case 0: file[at] = (byte)random.Next(256); break; case 1: file.RemoveRange(at, length); break; case 2: file.InsertRange(at, file.GetRange(at, length)); break; default: file.InsertRange(at, whole.Skip(random.Next(whole.Length)).Take(length)); break; }
            }
            return (file.ToArray(), $"seed {seed}");
        }));
    }
}
