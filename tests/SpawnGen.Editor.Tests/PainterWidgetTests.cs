using SpawnGen.Editor;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Editor.Tests;

/// <summary>
/// Painter's widget logic against what ComfyUI's own widget painted (black box, tools/studio-browser-test/probe-comfy-painter-brush.js,
/// 2026-11-26 / 27; Fixtures/painter-brush are the paintings it uploaded, 512 x 512, the stamp clicked at the pixel corner (256, 256)).
/// </summary>
public class PainterWidgetTests
{
    static string Dir => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "painter-brush");

    /// <summary>The painting's alpha as stored (0..255).</summary>
    static int[,] Alpha(string name)
    {
        var image = ImageDecoder.Decode(File.ReadAllBytes(Path.Combine(Dir, name + ".png")), out var alpha);
        Assert.That(alpha, Is.Not.Null, name + " has no alpha");
        var a = new int[image.Height, image.Width];
        for (int y = 0; y < image.Height; y++)
            for (int x = 0; x < image.Width; x++) a[y, x] = (int)MathF.Round(alpha![y * image.Width + x] * 255f);
        return a;
    }

    [TestCase(50, 0), TestCase(50, 10), TestCase(50, 25), TestCase(50, 50), TestCase(50, 75), TestCase(50, 90), TestCase(100, 0), TestCase(100, 50)]
    public void A_soft_stamp_matches_ComfyUI_on_every_pixel(int size, int hardness)
    {
        // ComfyUI's stamp is the browser's radial gradient, which Chrome dithers: 2 to 7 % of the painted pixels come out one step under the
        // exact value, in a symmetric pattern (counts in multiples of 4), never over it. The last pixel before the outer radius is also cut
        // by the circle's antialiased edge (up to 4 under at hardness 90). Everything else is the formula, exactly.
        var want = Alpha($"dot-size{size}-hard{hardness:000}-b");
        double rout = PainterWidget.OuterRadius(size, hardness);
        int painted = 0, off = 0, worstRamp = 0, worstRim = 0;
        for (int y = 0; y < 512; y++)
            for (int x = 0; x < 512; x++)
            {
                int ours = PainterWidget.StampAlpha(x, y, 256, 256, size, hardness);
                if (ours == 0 && want[y, x] == 0) continue;
                painted++;
                int diff = ours - want[y, x];
                Assert.That(diff, Is.GreaterThanOrEqualTo(0), $"ComfyUI over the formula at ({x}, {y})");
                if (diff > 0) off++;
                double d = Math.Sqrt((x + 0.5 - 256) * (x + 0.5 - 256) + (y + 0.5 - 256) * (y + 0.5 - 256));
                if (d < rout - 1) worstRamp = Math.Max(worstRamp, diff); else worstRim = Math.Max(worstRim, diff);
            }
        TestContext.Out.WriteLine($"size {size} hardness {hardness}: {painted} painted pixels, {off} one or more under, ramp worst {worstRamp}, rim worst {worstRim}");
        Assert.That(worstRamp, Is.LessThanOrEqualTo(1), "ramp (dither)");
        Assert.That(worstRim, Is.LessThanOrEqualTo(4), "the antialiased rim");
        Assert.That(off, Is.LessThanOrEqualTo(painted / 12), "share of dithered pixels (measured: at most 6.8 %)");
    }

    [Test]
    public void The_measured_radii_hold()
    {
        // r 25: hardness 0 fades out at 37.5, hardness 50 from 12.5 to 31.25, hardness 90 from 22.5 to 26.25 (ComfyUI: 51 119 187 at its rim)
        Assert.That((PainterWidget.InnerRadius(50, 0), PainterWidget.OuterRadius(50, 0)), Is.EqualTo((0.0, 37.5)));
        Assert.That((PainterWidget.InnerRadius(50, 50), PainterWidget.OuterRadius(50, 50)), Is.EqualTo((12.5, 31.25)));
        Assert.That(PainterWidget.OuterRadius(50, 100), Is.EqualTo(25));
        Assert.That(Enumerable.Range(230, 3).Select(x => PainterWidget.StampAlpha(x, 255, 256, 256, 50, 90)), Is.EqualTo(new[] { 51, 119, 187 }));
        Assert.That(PainterWidget.GradientStops(50, 50), Is.EqualTo(new[] { (0.4, 1.0), (1.0, 0.0) }));
        Assert.That(PainterWidget.GradientStops(50, 100), Is.Null);
    }

    [Test]
    public void A_hard_stamp_covers_the_measured_box()
    {
        // ComfyUI: size 50 at (256, 256) paints x and y 231..280 with an antialiased rim; the coverage inside is 1, outside 0.
        var want = Alpha("dot-size50-hard100-b");
        for (int y = 0; y < 512; y++)
            for (int x = 0; x < 512; x++)
            {
                double d = Math.Sqrt((x + 0.5 - 256) * (x + 0.5 - 256) + (y + 0.5 - 256) * (y + 0.5 - 256));
                if (d < 24) Assert.That(want[y, x], Is.EqualTo(255), $"inside ({x}, {y})");
                if (d > 26) Assert.That(want[y, x], Is.EqualTo(0), $"outside ({x}, {y})");
                if (d < 24.5 || d > 25.5) Assert.That(PainterWidget.StampAlpha(x, y, 256, 256, 50, 100), Is.EqualTo(want[y, x]), $"ours at ({x}, {y})");
            }
    }

    /// <summary>A stroke painted with the stamps: full-alpha stamps composited source-over, then the stroke at its opacity.</summary>
    static double[,] Paint(IEnumerable<(double X, double Y)> stamps, int size, int hardness, double opacity)
    {
        var a = new double[512, 512];
        double reach = PainterWidget.OuterRadius(size, hardness) + 1;
        foreach (var (cx, cy) in stamps)
            for (int y = (int)Math.Max(0, cy - reach); y < Math.Min(512, cy + reach); y++)
                for (int x = (int)Math.Max(0, cx - reach); x < Math.Min(512, cx + reach); x++)
                {
                    double c = PainterWidget.Coverage(Math.Sqrt((x + 0.5 - cx) * (x + 0.5 - cx) + (y + 0.5 - cy) * (y + 0.5 - cy)), size, hardness);
                    a[y, x] += c * (1 - a[y, x]);
                }
        for (int y = 0; y < 512; y++) for (int x = 0; x < 512; x++) a[y, x] *= opacity;
        return a;
    }

    /// <summary>The press and one painted segment to (x1, y1).</summary>
    static List<(double X, double Y)> Segment(double x0, double y0, double x1, double y1, int size, int hardness)
    {
        var stroke = new PainterWidget.Stroke(x0, y0, size, hardness);
        return [stroke.First, .. stroke.MoveTo(x1, y1)];
    }

    static (int Worst, double Mean) Compare(double[,] ours, int[,] want)
    {
        int worst = 0, n = 0; double sum = 0;
        for (int y = 0; y < 512; y++)
            for (int x = 0; x < 512; x++)
            {
                int o = (int)Math.Floor(ours[y, x] * 255 + 0.5);
                if (o == 0 && want[y, x] == 0) continue;
                int d = Math.Abs(o - want[y, x]);
                worst = Math.Max(worst, d); sum += d; n++;
            }
        return (worst, sum / n);
    }

    // ComfyUI's synthetic strokes (probe-comfy-painter-brush.js synth2-*: pointerdown, the moves, pointerup dispatched in one go, so ComfyUI
    // paints them in one frame: from the press straight to the last position; the "bend" went (100, 150) -> (250, 150) -> (250, 400)).
    [TestCase("synth2-s50-h0-len290", 50, 0, 100, 256, 390, 256)]
    [TestCase("synth2-s50-h0-bend", 50, 0, 100, 150, 250, 400)]
    [TestCase("synth2-s50-h0-bend-fine", 50, 0, 100, 150, 250, 400)]
    public void A_soft_segment_matches_ComfyUI_on_every_pixel(string fixture, int size, int hardness, double x0, double y0, double x1, double y1)
    {
        var (worst, mean) = Compare(Paint(Segment(x0, y0, x1, y1, size, hardness), size, hardness, 1), Alpha(fixture));
        TestContext.Out.WriteLine($"{fixture}: worst {worst}, mean {mean:F3}");
        Assert.That(worst, Is.LessThanOrEqualTo(4), "the browser's gradient dither");
        Assert.That(mean, Is.LessThan(0.3));
    }

    // Lengths that are an exact multiple of r / 2: whether the end gets the r / 2 stamp is decided by ComfyUI's float mapping of the pointer
    // (it did on the horizontal lines, not on the diagonal), so either way must match.
    [TestCase("synth-soft-seg001", 50, 0, 100, 256, 400, 256)]
    [TestCase("synth-soft-seg300", 50, 0, 100, 256, 400, 256)]
    [TestCase("synth2-s50-h50", 50, 50, 100, 256, 400, 256)]
    [TestCase("synth2-s30-h0", 30, 0, 100, 256, 400, 256)]
    [TestCase("synth2-s50-h0-diag", 50, 0, 100, 100, 300, 250)]
    public void A_soft_segment_ending_on_the_half_radius_grid_matches_ComfyUI_with_or_without_that_end_stamp(string fixture, int size, int hardness,
        double x0, double y0, double x1, double y1)
    {
        var want = Alpha(fixture);
        var stamps = Segment(x0, y0, x1, y1, size, hardness);
        var without = Compare(Paint(stamps, size, hardness, 1), want);
        var with = Compare(Paint([.. stamps, (x1, y1)], size, hardness, 1), want);
        var best = with.Worst <= without.Worst ? with : without;
        TestContext.Out.WriteLine($"{fixture}: without the end stamp worst {without.Worst}, with it {with.Worst}; best mean {best.Mean:F3}");
        Assert.That(best.Worst, Is.LessThanOrEqualTo(4));
        Assert.That(best.Mean, Is.LessThan(0.3));
    }

    [Test]
    public void The_segment_rule_counts()
    {
        // size 50, hardness 0, 300 px: 16 even steps (R_out / 2 = 18.75) stamped at 17 points and again at 15, r / 2 = 12.5 at 23 points
        var s = new PainterWidget.Stroke(100, 256, 50, 0).MoveTo(400, 256);
        Assert.That(s, Has.Count.EqualTo(17 + 15 + 23));
        Assert.That(s.Count(p => Math.Abs(p.X - 100) < 1e-9), Is.EqualTo(1), "the segment's start once (the press is the other)");
        Assert.That(s.Count(p => Math.Abs(p.X - 400) < 1e-9), Is.EqualTo(1));
        Assert.That(s.Count(p => Math.Abs(p.X - 212.5) < 1e-9), Is.EqualTo(3), "on both grids");
        // hardness 50: R_out 31.25, 300 / 15.625 = 19.2 -> 20 steps of 15
        var h = new PainterWidget.Stroke(100, 256, 50, 50).MoveTo(400, 256);
        Assert.That(h.Count(p => Math.Abs(p.X - 115) < 1e-9), Is.EqualTo(2));
        Assert.That(new PainterWidget.Stroke(5, 5, 50, 0).MoveTo(5, 5), Is.Empty, "no move, no segment");
    }

    [Test]
    public void The_stroke_opacity_applies_once()
    {
        // The opacity 50 line came through Playwright's real pointer (its frames decide the build-up), so it checks the opacity rule only:
        // the interior at half strength in ComfyUI (127..128) and in ours.
        var want = Alpha("line-soft-hard000-opacity50");
        var ours = Paint(Segment(100, 256, 400, 256, 50, 0), 50, 0, 0.5);
        for (int x = 150; x < 350; x++)
        {
            Assert.That(want[256, x], Is.InRange(127, 128), $"ComfyUI at x {x}");
            Assert.That((int)Math.Floor(ours[256, x] * 255 + 0.5), Is.InRange(127, 128), $"ours at x {x}");
        }
    }

    [Test]
    public void The_eraser_is_hard_and_full_whatever_the_brush()
    {
        var b = new PainterWidget.Brush(PainterWidget.Tool.Eraser, 50, "#ff0000", 50, 0).Effective();
        Assert.That((b.Opacity, b.Hardness, b.Size), Is.EqualTo((100, 100, 50)));
        var brush = new PainterWidget.Brush(PainterWidget.Tool.Brush, 50, "#ff0000", 50, 0).Effective();
        Assert.That((brush.Opacity, brush.Hardness), Is.EqualTo((50, 0)));
        Assert.That(new PainterWidget.Brush(Size: 500, Opacity: -3, Hardness: 140, Color: "#ABC").Clamped(),
            Is.EqualTo(new PainterWidget.Brush(PainterWidget.Tool.Brush, 200, "#aabbcc", 0, 100)));
    }

    [Test]
    public void The_rows_follow_the_tool_and_a_linked_picture()
    {
        var R = PainterWidget.Row.Tool;
        Assert.That(PainterWidget.Rows(PainterWidget.Tool.Brush, false), Is.EqualTo(new[] { R, PainterWidget.Row.CursorSize, PainterWidget.Row.Color,
            PainterWidget.Row.Hardness, PainterWidget.Row.Width, PainterWidget.Row.Height, PainterWidget.Row.Background, PainterWidget.Row.Clear }));
        // ComfyUI's Eraser: Cursor Size, Width, Height (no colour, no Hardness)
        Assert.That(PainterWidget.Rows(PainterWidget.Tool.Eraser, false), Is.EqualTo(new[] { R, PainterWidget.Row.CursorSize,
            PainterWidget.Row.Width, PainterWidget.Row.Height, PainterWidget.Row.Background, PainterWidget.Row.Clear }));
        // a picture linked: no Width, Height, Background; the size label under the canvas
        Assert.That(PainterWidget.Rows(PainterWidget.Tool.Brush, true), Is.EqualTo(new[] { R, PainterWidget.Row.CursorSize, PainterWidget.Row.Color,
            PainterWidget.Row.Hardness, PainterWidget.Row.Clear }));
        Assert.That(PainterWidget.SizeLabel(512, 512), Is.EqualTo("512 × 512"));
        var lay = PainterWidget.Lay(new Rect(0, 0, 400, 1000), PainterWidget.Tool.Brush, true);
        Assert.That(lay.CanvasBox, Is.EqualTo(new Rect(0, 0, 400, 400)));
        Assert.That(lay.SizeLabel, Is.Not.Null);
        Assert.That(lay.Rows[0].Bounds.Y, Is.GreaterThan(lay.SizeLabel!.Value.Bottom - 1));
        Assert.That(PainterWidget.Height(400, PainterWidget.Tool.Brush, true), Is.EqualTo(lay.Rows[^1].Bounds.Bottom + 4).Within(1e-9));
    }

    [Test]
    public void The_canvas_size_and_a_resize()
    {
        Assert.That(PainterWidget.CanvasSize(null, 512L, 512L), Is.EqualTo((512, 512)));
        Assert.That(PainterWidget.CanvasSize(null, 256L, 640.0), Is.EqualTo((256, 640)));
        Assert.That(PainterWidget.CanvasSize((64, 512), 512L, 512L), Is.EqualTo((64, 512)));   // the linked picture's size wins
        Assert.That(PainterWidget.CanvasSize(null, 10L, 99999L), Is.EqualTo((64, 4096)));
        // 512 -> 256 x 640 keeps the top-left 256 x 512; growing back keeps only what survived (ComfyUI: the dot at 384 is gone)
        Assert.That(PainterWidget.KeptOnResize((512, 512), (256, 640)), Is.EqualTo((256, 512)));
        // a 256 x 640 canvas in the 426 box: 426 tall, 170.4 wide, centred
        var fit = PainterWidget.Fit(new Rect(0, 0, 426, 426), 256, 640);
        Assert.That((fit.X, fit.Y, fit.Width, fit.Height), Is.EqualTo((127.8, 0.0, 170.4, 426.0)).Using<(double, double, double, double)>((a, b) =>
            Math.Abs(a.Item1 - b.Item1) + Math.Abs(a.Item2 - b.Item2) + Math.Abs(a.Item3 - b.Item3) + Math.Abs(a.Item4 - b.Item4) < 1e-9 ? 0 : 1));
    }

    [Test]
    public void The_upload_name_and_the_mask_value()
    {
        Assert.That(PainterWidget.UploadName(1, 1795812003375), Is.EqualTo("painter-1-1795812003375.png"));
        Assert.That(PainterWidget.MaskValue("painter-1-1795812003375.png"), Is.EqualTo("painter-1-1795812003375.png [input]"));
        Assert.That(PainterWidget.MaskFile("painter-1-1795812003375.png [input]"), Is.EqualTo("painter-1-1795812003375.png"));
        Assert.That(PainterWidget.MaskFile(""), Is.Null);
        Assert.That(PainterWidget.MaskFile(null), Is.Null);
    }
}
