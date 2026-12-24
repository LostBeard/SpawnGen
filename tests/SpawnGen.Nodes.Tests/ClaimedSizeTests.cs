using System.Buffers.Binary;
using System.IO.Compression;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.Tests;

/// <summary>Small picture files that say they are huge: refused with an error, before memory is taken for what they say. And files that compress as well as a file can are still read.</summary>
public class ClaimedSizeTests
{
    static byte[] Chunk(string type, params byte[][] parts)
    {
        var data = parts.SelectMany(p => p).ToArray(); var chunk = new byte[12 + data.Length];      // the reader does not check the CRC
        BinaryPrimitives.WriteInt32BigEndian(chunk, data.Length); System.Text.Encoding.ASCII.GetBytes(type).CopyTo(chunk, 4); data.CopyTo(chunk, 8); return chunk;
    }
    static byte[] Int(uint v) { var b = new byte[4]; BinaryPrimitives.WriteUInt32BigEndian(b, v); return b; }
    static byte[] Deflated(long zeros)
    {
        using var output = new MemoryStream(); using (var z = new ZLibStream(output, CompressionLevel.SmallestSize, true)) { var piece = new byte[1 << 20]; for (long left = zeros; left > 0; left -= piece.Length) z.Write(piece, 0, (int)Math.Min(left, piece.Length)); }
        return output.ToArray();
    }
    static byte[] Png(params byte[][] chunks) => [.. new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A }, .. chunks.SelectMany(c => c), .. Chunk("IEND")];
    static byte[] Header(uint width, uint height, byte depth, byte colour, byte interlace = 0) => Chunk("IHDR", Int(width), Int(height), [depth, colour, 0, 0, interlace]);
    static byte[] Frame(uint number, uint width, uint height, uint x, uint y) => Chunk("fcTL", Int(number), Int(width), Int(height), Int(x), Int(y), [0, 1, 0, 10, 0, 0]);

    /// <summary>The error, and that less than 32 MB were taken on the way to it.</summary>
    static void Refused(Func<object?> read, string says)
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        Assert.That(() => read(), Throws.InstanceOf<InvalidDataException>().With.Message.Contains(says));
        Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.LessThan(32L << 20), "memory taken before the error");
    }

    [TestCase(65_535u, 65_535u), TestCase(2_147_483_647u, 2_147_483_647u), TestCase(1u, 200_000_000u), TestCase(20_000u, 10_000u)]
    public void A_png_with_more_pixels_than_Pillow_reads_is_refused(uint width, uint height) => Refused(() => PngReader.Decode(Png(Header(width, height, 8, 6), Chunk("IDAT", Deflated(1000)))), "more than 178,956,970 pixels");

    [Test]
    public void A_png_whose_data_cannot_hold_its_pixels_is_refused([Values(0, 1)] int interlace, [Values(1, 8, 16)] int depth) => Refused(() => PngReader.Decode(Png(Header(13_000, 13_000, (byte)depth, 0, (byte)interlace), Chunk("IDAT", Deflated(1000)))), "cannot hold them");

    [Test]
    public void An_apng_is_held_to_the_same()
    {
        byte[] small = Deflated(1000);
        byte[] Animation(uint canvas, uint width, uint x = 0) => Png(Header(canvas, canvas, 8, 6), Chunk("acTL", Int(2), Int(0)), Frame(0, width, width, x, 0), Chunk("IDAT", small), Frame(1, width, width, x, 0), Chunk("fdAT", Int(2), small));
        Refused(() => PngReader.DecodeAnimation(Animation(65_535, 10)), "more than 178,956,970 pixels");
        Refused(() => PngReader.DecodeAnimation(Animation(13_000, 13_000)) , "cannot hold them");
        Refused(() => PngReader.DecodeAnimation(Animation(100, 10, 0x7FFF_FFFF)), "outside the canvas");
    }

    [Test]
    public void A_picture_that_compresses_as_well_as_a_file_can_is_read()
    {
        byte[] data = Deflated(4000L * 4001); Assert.That(4000.0 * 4001 / data.Length, Is.GreaterThan(1000), "the test's own file");
        var picture = PngReader.Decode(Png(Header(4000, 4000, 8, 0), Chunk("IDAT", data)));
        Assert.That((picture.Width, picture.Height, picture.Data.Max()), Is.EqualTo((4000, 4000, 0f)));
    }

    [Test]
    public void Compressed_text_stops_at_Pillows_limit_and_the_rest_of_the_text_is_there()
    {
        byte[] bomb = Deflated(300L << 20), fine = Deflated(1000); static byte[] key(string k) => [.. System.Text.Encoding.Latin1.GetBytes(k), 0];
        var png = Png(Header(1, 1, 8, 0), Chunk("zTXt", key("bomb"), [0], bomb), Chunk("iTXt", key("second"), [1, 0, 0, 0], bomb), Chunk("zTXt", key("fine"), [0], fine), Chunk("tEXt", key("prompt"), "{}"u8.ToArray()));
        long before = GC.GetAllocatedBytesForCurrentThread(); var text = PngReader.ReadText(png);
        Assert.That(text.Keys, Is.EquivalentTo(new[] { "fine", "prompt" })); Assert.That(text["fine"], Has.Length.EqualTo(1000));
        Assert.That(GC.GetAllocatedBytesForCurrentThread() - before, Is.LessThan(600L << 20), "memory taken for text that is not used");      // two times 64 MB in a buffer that doubles
    }

    static byte[] Jpeg(int width, int height, int more = 0) => [0xFF, 0xD8, 0xFF, 0xC0, 0, 17, 8, (byte)(height >> 8), (byte)height, (byte)(width >> 8), (byte)width, 3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0, .. new byte[more]];

    [Test]
    public void A_jpeg_is_held_to_the_same()
    {
        Refused(() => JpegReader.Decode(Jpeg(65_500, 65_500)), "more than 178,956,970 pixels");
        Refused(() => JpegReader.Decode(Jpeg(13_000, 13_000, 1000)), "cannot hold them");
    }
}
