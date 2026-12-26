using SpawnDev.Codecs;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// Files that are too large to be read here, which is not the same as damaged: SpawnDev.Codecs says so with a <see cref="DecodeLimitException"/> (1.1.23), in words for programmers. The person whose file it is reads what this makes of it.
/// Not an InvalidDataException: that one is called "damaged" where it is caught.
/// </summary>
static class TooLarge
{
    /// <summary>Pictures through SpawnDev.Codecs stop where PNG and JPEG stop, and ComfyUI: <see cref="ClaimedSize.MaxPixels"/>.</summary>
    public static DecodeLimits PictureLimits => new() { MaxPixels = ClaimedSize.MaxPixels };

    public static NotSupportedException Said(string what, DecodeLimitException e) => new($"{what} is too large to be read here. ({e.Message})", e);

    /// <summary>All frames of an animation are in memory together: they may have as many pixels as those of an animated PNG.</summary>
    public static void CheckFrames(string kind, long width, long height, long frames)
    {
        if (width > 0 && height > 0 && frames > ClaimedSize.MaxPixels * 4 / (width * height))
            throw new NotSupportedException($"This {kind} is too large to be read here: {frames} frames of {width} x {height} pixels, more than {ClaimedSize.MaxPixels * 4:N0} pixels together.");
    }
}
