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

    /// <summary>
    /// The limit for <see cref="ScanGridScore(byte[], int, int)"/> (the best fold over periods 12-80 px in half-pixel steps): a clip resized after
    /// the decode (LTX's ResizeToRequest, ML 5.8.67) has a fractional latent period (64 x 1024/1344 = 48.8 px), which the fixed 32/64 folds miss.
    /// Measured 2026-12-13: TJ's grid frames resized to 1024x768 / 704x480 0.50-0.51 (period 49 / 33.5), the frame blending into the grid 0.355;
    /// his good frames at most 0.024; 366 frames of 76 real videos (ComfyUI's template previews) at most 0.185.
    /// </summary>
    public const double ScanLimit = 0.30;

    /// <summary>The grid score of an RGBA8 frame at period <paramref name="period"/> (see the class remarks).</summary>
    public static double GridScore(byte[] rgba, int width, int height, int period) =>
        GridScore(i => 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2], width, height, period);

    /// <summary>The grid score of an RGB frame in 0..1 (ComfyUI's IMAGE layout, H x W x 3), on the same 0..255 luminance scale.</summary>
    public static double GridScore(float[] rgb, int width, int height, int period) =>
        GridScore(i => 255 * (0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]), width, height, period);

    /// <summary>The best fold of an RGBA8 frame over periods 12-80 px (half-pixel steps, every 2nd pixel each way): (period, score).</summary>
    public static (double Period, double Score) ScanGridScore(byte[] rgba, int width, int height) =>
        ScanGridScore(i => 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2], width, height);

    /// <summary>The best fold of an RGB frame in 0..1 over periods 12-80 px.</summary>
    public static (double Period, double Score) ScanGridScore(float[] rgb, int width, int height) =>
        ScanGridScore(i => 255 * (0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]), width, height);

    static (double Period, double Score) ScanGridScore(Func<int, double> luminance, int width, int height)
    {
        // every 2nd pixel each way; a fractional period P folds each pixel into a B x B cell by its phase (x / P mod 1)
        int w = width / 2, h = height / 2;
        var l = new double[w * h];
        double sum = 0, sum2 = 0;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { double v = luminance(2 * y * width + 2 * x); l[y * w + x] = v; sum += v; sum2 += v * v; }
        double mean = sum / l.Length, variance = sum2 / l.Length - mean * mean;
        if (variance < 1e-6) return (0, 1);
        (double, double) best = (0, 0);
        var bx = new int[w]; var by = new int[h];
        for (double period = 12; period <= 80; period += 0.5)
        {
            double p = period / 2;
            int b = (int)Math.Min(Math.Max(p, 4), 24);
            for (int x = 0; x < w; x++) { double f = x / p; bx[x] = (int)((f - Math.Floor(f)) * b); }
            for (int y = 0; y < h; y++) { double f = y / p; by[y] = (int)((f - Math.Floor(f)) * b); }
            var cs = new double[b * b]; var cn = new int[b * b];
            for (int y = 0; y < h; y++) { int row = by[y] * b, o = y * w; for (int x = 0; x < w; x++) { cs[row + bx[x]] += l[o + x]; cn[row + bx[x]]++; } }
            double between = 0;
            for (int k = 0; k < cs.Length; k++) if (cn[k] > 0) { double d = cs[k] / cn[k] - mean; between += d * d * cn[k]; }
            double score = between / l.Length / variance;
            if (score > best.Item2) best = (period, score);
        }
        return best;
    }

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

    /// <summary>
    /// Captions a broken result looks like. Prompt match (CLIP ViT-B/32, SpawnDev.ILGPU.ML PromptMatchScorer) fails a frame when any of them
    /// is closer to the frame than its own prompt is: relative, so no threshold is tuned per prompt. Calibrated 2026-12-14 on TJ's frames
    /// (Prompt_match_tells_TJs_good_frame_from_his_grid_frame): good frame prompt 0.289 vs failure captions at most 0.19; grid frame prompt
    /// 0.172 vs "a blurry abstract pattern" 0.322 and "a grid of brown squares" 0.279.
    /// </summary>
    public static readonly string[] FailureCaptions =
        ["a blurry abstract pattern", "a grid of brown squares", "random colorful noise", "a blank gray image", "a glitched distorted image"];

    /// <summary>The prompt's score on an RGBA frame and the closest failure caption; Matches = the prompt beats every failure caption.</summary>
    public readonly record struct PromptMatch(float Prompt, string ClosestFailure, float FailureScore)
    {
        public bool Matches => Prompt > FailureScore;
        public override string ToString() => $"prompt {Prompt:F3} vs \"{ClosestFailure}\" {FailureScore:F3}{(Matches ? "" : "  OFF-PROMPT")}";
    }

    /// <summary>Scores an RGBA frame against its prompt and <see cref="FailureCaptions"/>.</summary>
    public static async Task<PromptMatch> MatchPromptAsync(SpawnDev.ILGPU.ML.Assets.PromptMatchScorer scorer, byte[] rgba, int width, int height, string prompt)
    {
        float p = await scorer.ScoreAsync(rgba, width, height, prompt);
        string worst = ""; float worstScore = float.MinValue;
        foreach (var caption in FailureCaptions)
        {
            float s = await scorer.ScoreAsync(rgba, width, height, caption);
            if (s > worstScore) { worstScore = s; worst = caption; }
        }
        return new PromptMatch(p, worst, worstScore);
    }

    /// <summary>One sampled frame of a saved clip: its index in the file, its grid scores at 32 and 64 px, its mean luminance.</summary>
    public readonly record struct FrameScore(int Frame, double Grid32, double Grid64, double ScanPeriod, double Scan, double Mean, PromptMatch? Match = null)
    {
        public bool IsGrid => Math.Max(Grid32, Grid64) > GridLimit || Scan > ScanLimit;
        /// <summary>The frame shows the latent grid, or (when it was scored against its prompt) a failure caption beats the prompt.</summary>
        public bool IsBad => IsGrid || Match is { Matches: false };
        public override string ToString() =>
            $"frame {Frame}: grid32 {Grid32:F3} grid64 {Grid64:F3} scan {Scan:F3} at {ScanPeriod:F1} px, mean {Mean:F1}{(IsGrid ? "  GRID" : "")}"
            + (Match is { } m ? ", " + m : "");
    }

    /// <summary>
    /// Decodes every <paramref name="step"/>-th frame of an animated WebP (plus the last) as the viewer shows it (full canvas, composited by
    /// SpawnDev.Codecs on the device) and scores it. Frame indexes are the file's (an encoder may merge identical frames into one longer one).
    /// </summary>
    /// <remarks>With <paramref name="scorer"/> and <paramref name="prompt"/>, every <paramref name="promptEvery"/>-th scored frame is also matched
    /// against its prompt (<see cref="MatchPromptAsync"/>).</remarks>
    public static async Task<List<FrameScore>> ScoreWebPAsync(Accelerator accelerator, string path, int step,
        SpawnDev.ILGPU.ML.Assets.PromptMatchScorer? scorer = null, string? prompt = null, int promptEvery = 4)
    {
        var file = await File.ReadAllBytesAsync(path);
        using var decoder = new WebPDecoderGpu(accelerator);
        var frames = (await decoder.ReadFramesAsync(file)).Length;
        var picks = new List<int>();
        for (int f = 0; f < frames; f += step) picks.Add(f);
        if ((frames - 1) % step != 0) picks.Add(frames - 1);
        var promptPicks = new HashSet<int>(picks.Where((f, k) => k % promptEvery == 0 || k == picks.Count - 1));
        var wanted = new HashSet<int>(picks);
        var scores = new List<FrameScore>();
        // one pass through the animation (Codecs 1.1.16 DecodeFramesAsync; DecodeFrameAsync re-composited from frame 0 for every pick: O(N^2))
        await decoder.DecodeFramesAsync(file, async (info, image) =>
            scores.Add(await ScoreAsync(image, info.Index, promptPicks.Contains(info.Index) ? scorer : null, prompt)), wanted.Contains);
        return scores;
    }

    static async Task<FrameScore> ScoreAsync(SpawnDev.Codecs.Images.DecodedImage image, int frame, SpawnDev.ILGPU.ML.Assets.PromptMatchScorer? scorer, string? prompt)
    {
        int w = image.Info.Width, h = image.Info.Height;
        double mean = 0;
        for (int i = 0; i < w * h; i++) mean += 0.299 * image.Pixels[i * 4] + 0.587 * image.Pixels[i * 4 + 1] + 0.114 * image.Pixels[i * 4 + 2];
        var (period, scan) = ScanGridScore(image.Pixels, w, h);
        PromptMatch? match = scorer is not null && prompt is not null ? await MatchPromptAsync(scorer, image.Pixels, w, h, prompt) : null;
        return new FrameScore(frame, GridScore(image.Pixels, w, h, 32), GridScore(image.Pixels, w, h, 64), period, scan, mean / (w * h), match);
    }
}
