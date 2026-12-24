namespace SpawnGen.Nodes.Core;

/// <summary>
/// The size a picture file says it has, checked before memory is taken for it: a file of a few hundred bytes can say 65,535 x 65,535. Pictures come from other people (uploads, workflows with pictures in them).
/// </summary>
public static class ClaimedSize
{
    /// <summary>The most pixels a picture may have: where Pillow, and with it ComfyUI's Load Image, stops with a DecompressionBombError (twice its MAX_IMAGE_PIXELS).</summary>
    public const long MaxPixels = 178_956_970;

    /// <summary>The most text a PNG's compressed text chunks may hold together (Pillow's MAX_TEXT_MEMORY).</summary>
    public const int MaxText = 64 << 20;

    /// <summary>Deflate gives at most 258 bytes for 2 bits.</summary>
    const long MostPerByte = 1032;

    /// <summary>Throws when the picture is larger than <see cref="MaxPixels"/>.</summary>
    public static void Check(string format, long width, long height)
    {
        if (width <= 0 || height <= 0) throw new InvalidDataException($"{format} has no valid size ({width} x {height}).");
        if (width > MaxPixels / height) throw new InvalidDataException($"{format} of {width} x {height} pixels: more than {MaxPixels:N0} pixels are not read.");
    }

    /// <summary>Throws when <paramref name="compressed"/> bytes of deflate data cannot hold the <paramref name="raw"/> bytes the picture needs.</summary>
    public static void CheckDeflated(string format, long width, long height, long raw, long compressed)
    {
        Check(format, width, height);
        if (raw > compressed * MostPerByte) throw new InvalidDataException($"{format} says it has {width} x {height} pixels, and its {compressed:N0} bytes of data cannot hold them.");
    }

    /// <summary>
    /// Throws when a large JPEG cannot hold its <paramref name="blocks"/>: every block takes at least one bit of the first scan that has it. A small picture is read however little of it is there, as Pillow reads a cut file.
    /// </summary>
    public static void CheckJpeg(long width, long height, long blocks, long fileBytes)
    {
        Check("JPEG", width, height);
        if (width * height > MaxPixels / 8 && blocks > fileBytes * 8) throw new InvalidDataException($"JPEG says it has {width} x {height} pixels, and its {fileBytes:N0} bytes cannot hold them.");
    }
}
