using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnGen.Studio.Canvas;

/// <summary>Loads result pictures once and keeps them, so the canvas can draw them every frame without refetching.</summary>
public sealed class ImageCache(SpawnJSRuntime js) : IDisposable
{
    readonly Dictionary<string, HTMLCanvasElement?> _animations = [];

    /// <summary>
    /// An animated picture playing on a canvas of its own (index.html's spawngenAnimate: WebCodecs decodes a frame at a time), or null while the
    /// first frame is not ready, when the browser cannot play it, or when the file is still: then draw <see cref="Get"/>'s picture.
    /// </summary>
    public HTMLCanvasElement? GetAnimation(string url)
    {
        if (!_animations.TryGetValue(url, out var canvas))
            _animations[url] = canvas = js.Call<string, HTMLCanvasElement?>("spawngenAnimate", url);
        return canvas is not null && canvas.Width > 0 ? canvas : null;
    }

    sealed class Entry(HTMLImageElement image)
    {
        public HTMLImageElement Image { get; } = image;
        public (double W, double H)? Size { get; set; }
    }

    readonly Dictionary<string, Entry> _items = [];

    /// <summary>
    /// Fires when a picture has loaded: draw again. Several nodes may show one picture (Load Image's preview and the Crop Image behind it), so nobody waits for a
    /// call of their own: each asks again while it draws (<see cref="Get"/>, <see cref="SizeOf"/>).
    /// </summary>
    public Action? Loaded { get; set; }

    /// <summary>The natural size of the picture for <paramref name="url"/>, or null while it is still loading.</summary>
    public (double W, double H)? SizeOf(string url) => _items.TryGetValue(url, out var entry) ? entry.Size : null;

    /// <summary>The picture for <paramref name="url"/>, or null while it is still loading; the first call starts that.</summary>
    public HTMLImageElement? Get(string url)
    {
        if (_items.TryGetValue(url, out var entry)) return entry.Size is null ? null : entry.Image;

        var image = new HTMLImageElement();
        entry = new Entry(image);
        _items[url] = entry;
        image.OnLoad += e =>
        {
            entry.Size = (image.NaturalWidth, image.NaturalHeight);
            e.Dispose();
            Loaded?.Invoke();
        };
        image.Src = url;
        return null;
    }

    public void Dispose()
    {
        foreach (var e in _items.Values) e.Image.Dispose();
        _items.Clear();
        foreach (var canvas in _animations.Values)
        {
            if (canvas is null) continue;
            js.CallVoid("spawngenAnimateStop", canvas);
            canvas.Dispose();
        }
        _animations.Clear();
    }
}
