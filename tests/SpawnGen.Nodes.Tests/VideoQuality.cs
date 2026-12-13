using ILGPU.Runtime;
using SpawnDev.Codecs.Images.WebP;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// Checks on what a saved clip SHOWS, not only that it exists (TJ 2026-12-13: LTX at 1024x768 x 257 upscale on the Space finished and saved a
/// 1344x960 WebP whose frames 56-168 and 208-256 were a flat brown grid; the tests at his settings only counted frames and checked the size).
/// <para>
/// The grid score: fold a frame's luminance by a period P (average every P x P cell into one cell) and divide the folded cell's variance by the
/// frame's variance. A natural frame scores about 1 / (number of cells), ~0.01 at 1344x960 and P = 64; a frame decoded from a flat or broken latent
/// repeats one pattern per latent pixel and scores near 1 (0.90 on TJ's clip; frames blending into it 0.2-0.7). Periods 32 and 64 are one latent
/// pixel of LTX's VAE (32x) before and after its 2x latent upscaler.
/// </para>
/// </summary>
static class VideoQuality
{
    /// <summary>A frame above this grid score shows the latent grid (measured on TJ's clip: good frames 0.007-0.043, grid frames 0.85-0.91).</summary>
    public const double GridLimit = 0.10;

    /// <summary>The grid score of an RGBA8 frame at period <paramref name="period"/> (see the class remarks).</summary>
    public static double GridScore(byte[] rgba, int width, int height, int period) =>
        GridScore(i => 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2], width, height, period);

    /// <summary>The grid score of an RGB frame in 0..1 (ComfyUI's IMAGE layout, H x W x 3), on the same 0..255 luminance scale.</summary>
    public static double GridScore(float[] rgb, int width, int height, int period) =>
        GridScore(i => 255 * (0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]), width, height, period);

    static double GridScore(Func<int, double> luminance, int width, int height, int period)
    {
        int cw = width / period, ch = height / period;
        var fold = new double[period * period];
        double sum = 0, sum2 = 0; long n = 0;
        for (int y = 0; y < ch * period; y++)
            for (int x = 0; x < cw * period; x++)
            {
                double l = luminance(y * width + x);
                fold[(y % period) * period + x % period] += l;
                sum += l; sum2 += l * l; n++;
            }
        double mean = sum / n, variance = sum2 / n - mean * mean;
        if (variance < 1e-6) return 1; // a flat frame is as broken as a grid
        double cells = cw * ch, fm = 0, fv = 0;
        for (int k = 0; k < fold.Length; k++) fm += fold[k] / cells;
        fm /= fold.Length;
        for (int k = 0; k < fold.Length; k++) { double d = fold[k] / cells - fm; fv += d * d; }
        return fv / fold.Length / variance;
    }

    /// <summary>One sampled frame of a saved clip: its index in the file, its grid scores at 32 and 64 px, its mean luminance.</summary>
    public readonly record struct FrameScore(int Frame, double Grid32, double Grid64, double Mean)
    {
        public bool IsGrid => Math.Max(Grid32, Grid64) > GridLimit;
        public override string ToString() => $"frame {Frame}: grid32 {Grid32:F3} grid64 {Grid64:F3} mean {Mean:F1}{(IsGrid ? "  GRID" : "")}";
    }

    /// <summary>
    /// Decodes every <paramref name="step"/>-th frame of an animated WebP (plus the last) as the viewer shows it (full canvas, composited by
    /// SpawnDev.Codecs on the device) and scores it. Frame indexes are the file's (an encoder may merge identical frames into one longer one).
    /// </summary>
    public static async Task<List<FrameScore>> ScoreWebPAsync(Accelerator accelerator, string path, int step)
    {
        var file = await File.ReadAllBytesAsync(path);
        using var decoder = new WebPDecoderGpu(accelerator);
        var frames = (await decoder.ReadFramesAsync(file)).Length;
        var scores = new List<FrameScore>();
        for (int f = 0; f < frames; f += step) scores.Add(await ScoreAsync(decoder, file, f));
        if ((frames - 1) % step != 0) scores.Add(await ScoreAsync(decoder, file, frames - 1));
        return scores;
    }

    static async Task<FrameScore> ScoreAsync(WebPDecoderGpu decoder, byte[] file, int frame)
    {
        var image = await decoder.DecodeFrameAsync(file, frame);
        int w = image.Info.Width, h = image.Info.Height;
        double mean = 0;
        for (int i = 0; i < w * h; i++) mean += 0.299 * image.Pixels[i * 4] + 0.587 * image.Pixels[i * 4 + 1] + 0.114 * image.Pixels[i * 4 + 2];
        return new FrameScore(frame, GridScore(image.Pixels, w, h, 32), GridScore(image.Pixels, w, h, 64), mean / (w * h));
    }
}
