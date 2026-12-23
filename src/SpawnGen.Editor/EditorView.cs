using SpawnGen.Engine.Nodes;

namespace SpawnGen.Editor;

public enum PointerButton { None, Left, Middle, Right }

[Flags]
public enum Modifiers { None = 0, Shift = 1, Ctrl = 2, Alt = 4, Space = 8 }

/// <summary>Which edge the selection's Align lines nodes up on.</summary>
public enum AlignEdge { Top, Bottom, Left, Right }

/// <summary>A link being dragged out of a slot. <see cref="Target"/> is where it would land if released now.</summary>
public sealed class LinkDraft
{
    /// <summary>True when the drag started on an output slot (and is looking for an input), false when it started on an input (looking for an output).</summary>
    public required bool StartsAtOutput { get; init; }
    public required int NodeId { get; init; }
    /// <summary>Output index when <see cref="StartsAtOutput"/>.</summary>
    public int Output { get; init; }
    /// <summary>Input name when not <see cref="StartsAtOutput"/>.</summary>
    public string? Input { get; init; }
    /// <summary>The existing link this drag picked up from a connected input; it is replaced or removed on release.</summary>
    public EditorLink? PickedUp { get; init; }
    public Point Cursor { get; set; }
    /// <summary>The slot the link would connect to, or null.</summary>
    public Hit? Target { get; set; }
    /// <summary>Why the slot under the cursor refuses the link (shown near the cursor), or null.</summary>
    public string? Problem { get; set; }
}

/// <summary>
/// The editing session on top of an <see cref="EditorDocument"/>: viewport, selection, and what the pointer and keyboard do. A UI shell forwards
/// raw events here and draws from the state; all behaviour lives here so it is unit-tested without a browser.
/// </summary>
public sealed class EditorView
{
    enum Mode { Idle, Panning, DraggingNodes, Resizing, DraggingLink, BoxSelecting, PressedWidget, DraggingGroup, ResizingGroup, Minimap, DraggingCurvePoint, DraggingBox, DraggingCrop, Painting, DraggingPainterSlider }

    const double DragThresholdPixels = 3;

    readonly HashSet<int> _selected = [];
    Mode _mode;
    Point _downScreen, _lastScreen, _lastWorld;
    bool _moved;
    // A number widget under the pointer: scrubbed by dragging along it, stepped by its end arrows, edited by a click in the middle.
    (int NodeId, string Name, WidgetSpec Spec, double Start, int Arrow)? _number;
    /// <summary>Pixels of drag per step of a number widget.</summary>
    public const double ScrubPixelsPerStep = 8;
    /// <summary>Width (world units) of the arrow zones at the ends of a number widget.</summary>
    public const double ArrowZone = 18;
    Hit _pressed;
    double _resizeGrabOffset;
    List<int> _groupCarry = [];
    Point _groupGrabOffset;
    bool _boxAdds;
    HashSet<int> _boxBase = [];
    Clipboard? _clipboard;

    public EditorView(EditorDocument document, Func<string, double>? measureText = null)
    {
        Document = document;
        Hits = new HitTester(document, measureText);
        document.Changed += OnDocumentChanged;
    }

    public EditorDocument Document { get; }
    public Viewport Viewport { get; } = new();
    public HitTester Hits { get; }

    public IReadOnlyCollection<int> SelectedNodes => _selected;
    public int? SelectedLink { get; private set; }
    /// <summary>The group whose title was last clicked (drawn highlighted; Delete removes it).</summary>
    public int? SelectedGroup { get; private set; }
    public LinkDraft? Draft { get; private set; }
    /// <summary>The drag-select rectangle in world coordinates while one is being drawn.</summary>
    public Rect? SelectionBox { get; private set; }
    public Hit Hover { get; private set; }
    /// <summary>Where the pointer last was, in world coordinates (Compare Images' split follows it).</summary>
    public Point PointerWorld { get; private set; }
    /// <summary>The CSS cursor the canvas should show.</summary>
    public string Cursor { get; private set; } = "default";
    /// <summary>The canvas size in pixels, for fit-to-view. The UI keeps it current.</summary>
    public Point ScreenSize { get; set; } = new(1200, 800);

    /// <summary>Selection, viewport, drafts or hover changed: redraw.</summary>
    public event Action? ViewChanged;
    /// <summary>The user released a link on empty canvas or double-clicked it: show the node search at this world point. The draft (if any) says what to connect the new node to.</summary>
    public event Action<Point, LinkDraft?>? SearchRequested;
    /// <summary>A widget was clicked: the UI edits it in place.</summary>
    public event Action<int, string>? WidgetActivated;
    public event Action<int>? TitleEditRequested;
    /// <summary>A group's title was double-clicked: the UI edits it in place.</summary>
    public event Action<int>? GroupTitleEditRequested;
    public event Action<Hit, Point>? ContextMenuRequested;
    /// <summary>A short message for a toast (a refused link, a paste problem).</summary>
    public event Action<string>? Message;

    /// <summary>What a click picks instead of editing (the App Builder's input and output steps).</summary>
    public PickTarget Picking { get; set; }
    /// <summary>A widget was clicked while <see cref="Picking"/> is <see cref="PickTarget.Widgets"/>.</summary>
    public event Action<int, string>? WidgetPicked;
    /// <summary>A node was clicked while <see cref="Picking"/> is <see cref="PickTarget.Nodes"/>.</summary>
    public event Action<int>? NodePicked;

    // ---- selection ----

    public void SelectOnly(int nodeId)
    {
        if (_selected.Count == 1 && _selected.Contains(nodeId) && SelectedLink is null) return;
        _selected.Clear();
        _selected.Add(nodeId);
        SelectedLink = null;
        SelectedGroup = null;
        Document.Graph.BringToFront(nodeId);
        ViewChanged?.Invoke();
    }

    public void ToggleSelect(int nodeId)
    {
        if (!_selected.Remove(nodeId)) { _selected.Add(nodeId); Document.Graph.BringToFront(nodeId); }
        SelectedLink = null;
        SelectedGroup = null;
        ViewChanged?.Invoke();
    }

    public void SelectAll()
    {
        _selected.Clear();
        foreach (var n in Document.Graph.Nodes) _selected.Add(n.Id);
        SelectedLink = null;
        SelectedGroup = null;
        ViewChanged?.Invoke();
    }

    public void ClearSelection()
    {
        if (_selected.Count == 0 && SelectedLink is null && SelectedGroup is null) return;
        _selected.Clear();
        SelectedLink = null;
        SelectedGroup = null;
        ViewChanged?.Invoke();
    }

    void OnDocumentChanged()
    {
        _selected.RemoveWhere(id => Document.Graph.FindNode(id) is null);
        if (SelectedGroup is { } sg && Document.Graph.FindGroup(sg) is null) SelectedGroup = null;
        if (SelectedLink is { } l && Document.Graph.FindLink(l) is null) SelectedLink = null;
        ViewChanged?.Invoke();
    }

    // ---- placing nodes ----

    /// <summary>Adds a node (from the search box) at a world point; when a link was being dragged, connects the new node to it.</summary>
    public EditorNode PlaceNode(string classType, Point world, LinkDraft? draft = null)
    {
        EditorNode? node = null;
        Document.Group(() =>
        {
            node = Document.AddNode(classType, world.X, world.Y);
            if (draft is null) return;
            if (draft.StartsAtOutput) ConnectToNode(draft.NodeId, draft.Output, node.Id, out _);
            else ConnectFromNode(node.Id, draft.NodeId, draft.Input!, out _);
        });
        SelectOnly(node!.Id);
        return node;
    }

    // ---- curve widgets ----

    /// <summary>The curve point being dragged: the node, the widget, the plot it is drawn in and the point's index.</summary>
    sealed record CurveDrag(int NodeId, string Name, Rect Plot, int Index);
    CurveDrag? _curve;

    WidgetRow? CurveRow(Hit hit) =>
        Document.Graph.FindNode(hit.NodeId) is { } n ? Hits.Geometry(n).Widgets.FirstOrDefault(w => w.Name == hit.Name && w.IsCurve) : null;

    /// <summary>
    /// A press on a curve: the label toggles monotone cubic / linear; a double-click on a point removes it (two stay); a press on a point drags it; a press on
    /// empty space adds a point there and drags it.
    /// </summary>
    void PressCurve(int nodeId, WidgetRow row, Point world, int clickCount)
    {
        var node = Document.Graph.GetNode(nodeId);
        var value = node.Widgets.GetValueOrDefault(row.Name);
        var points = CurveWidget.Points(value);
        var interpolation = CurveWidget.Interpolation(value);
        var plot = CurveWidget.Plot(row.Bounds);
        int index = CurveWidget.PointAt(plot, points, world);
        // A point wins over the label: the (1, 1) corner point sits just under it.
        if (index < 0 && CurveWidget.Label(row.Bounds).Contains(world))
        {
            Document.SetWidget(nodeId, row.Name, CurveWidget.Make(points, interpolation == "linear" ? "monotone_cubic" : "linear"));
            Document.EndGesture();
            return;
        }
        if (index >= 0 && clickCount >= 2)
        {
            if (points.Count > 2)
            {
                points.RemoveAt(index);
                Document.SetWidget(nodeId, row.Name, CurveWidget.Make(points, interpolation));
                Document.EndGesture();
            }
            return;
        }
        if (index < 0)
        {
            var p = CurveWidget.FromWorld(plot, world);
            index = points.FindIndex(q => q.X > p.X);
            if (index < 0) index = points.Count;
            points.Insert(index, p);
            Document.SetWidget(nodeId, row.Name, CurveWidget.Make(points, interpolation));
        }
        _curve = new CurveDrag(nodeId, row.Name, plot, index);
        _mode = Mode.DraggingCurvePoint;
        SetCursor("grabbing");
    }

    /// <summary>Moves the dragged point, kept between its neighbours' x so the order (and so the dragged point) stays the same.</summary>
    void MoveCurvePoint(CurveDrag drag, Point world)
    {
        var node = Document.Graph.GetNode(drag.NodeId);
        var value = node.Widgets.GetValueOrDefault(drag.Name);
        var points = CurveWidget.Points(value);
        if (drag.Index >= points.Count) return;
        var (x, y) = CurveWidget.FromWorld(drag.Plot, world);
        double lo = drag.Index > 0 ? points[drag.Index - 1].X : 0, hi = drag.Index < points.Count - 1 ? points[drag.Index + 1].X : 1;
        points[drag.Index] = (Math.Clamp(x, lo, hi), y);
        Document.SetWidget(drag.NodeId, drag.Name, CurveWidget.Make(points, CurveWidget.Interpolation(value)));
    }

    // ---- crop regions (Crop Image) ----

    readonly Dictionary<(int, string), string> _cropRatio = [];
    readonly HashSet<(int, string)> _cropLock = [];
    /// <summary>The ratio a crop region keeps ("Custom" until one is chosen; view state, as in ComfyUI's editor).</summary>
    public string CropRatio(int nodeId, string name) => _cropRatio.GetValueOrDefault((nodeId, name), "Custom");
    /// <summary>Whether a crop region keeps its current aspect when a corner is dragged (the lock button).</summary>
    public bool CropLocked(int nodeId, string name) => _cropLock.Contains((nodeId, name));
    /// <summary>The size in pixels of the picture a Crop Image node shows (its input's), or null when there is none yet: the UI supplies it.</summary>
    public Func<int, (double W, double H)?>? CropPictureSize { get; set; }
    /// <summary>A crop field was clicked: the UI edits it in place ("x", "y", "width", "height", or "ratio" for the ratio choice), then calls <see cref="SetCropField"/>.</summary>
    public event Action<int, string, string>? CropFieldActivated;

    sealed record CropDrag(int NodeId, string Name, Rect Picture, double PW, double PH, CropWidget.Corner Corner, Point Start, CropWidget.Region Before, (double W, double H)? Aspect);
    CropDrag? _cropDrag;

    // ---- Painter (the PAINTER widget) ----

    /// <summary>Where Painter nodes' paintings live (the Studio sets it); without one a stroke changes nothing but the editor still answers.</summary>
    public IPainterCanvas? PainterCanvas { get; set; }

    sealed record PainterDrag(int NodeId, string Name, Rect Shown, int W, int H, PainterWidget.Stroke? Stroke, PainterWidget.Row? Slider, Rect Track);
    PainterDrag? _painterDrag;

    WidgetRow? PainterRow(Hit hit) =>
        Document.Graph.FindNode(hit.NodeId) is { } n ? Hits.Geometry(n).Widgets.FirstOrDefault(w => w.Name == hit.Name && w.IsPainter) : null;

    /// <summary>A Painter's canvas size now: the linked picture's (as the page has it), else its Width x Height.</summary>
    public (int W, int H) PainterSize(EditorNode node)
    {
        bool linked = Document.Graph.LinkInto(node.Id, "image") is not null;
        return PainterWidget.CanvasSize(linked ? node.PainterPicture : null,
            node.Widgets.GetValueOrDefault(PainterWidget.WidthInput), node.Widgets.GetValueOrDefault(PainterWidget.HeightInput));
    }

    /// <summary>The Painter widget's layout and the canvas as drawn in it, for a node's PAINTER row.</summary>
    public (PainterWidget.Layout Layout, Rect Shown, int W, int H) PainterGeometry(EditorNode node, WidgetRow row)
    {
        bool linked = Document.Graph.LinkInto(node.Id, "image") is not null;
        var lay = PainterWidget.Lay(row.Bounds, node.PainterBrush.Tool, linked);
        var (w, h) = PainterSize(node);
        return (lay, PainterWidget.Fit(lay.CanvasBox, w, h), w, h);
    }

    /// <summary>Changes a Painter's brush (the colour and opacity the UI edits in place, see <see cref="PainterWidget.ColorEdit"/>).</summary>
    public void SetPainterBrush(int nodeId, PainterWidget.Brush brush)
    {
        if (Document.Graph.FindNode(nodeId) is not { } node) return;
        node.PainterBrush = brush.Clamped(); // the geometry is computed on demand: the Eraser's shorter widget shows on the next draw
        ViewChanged?.Invoke();
    }

    /// <summary>
    /// A press on a Painter: on the canvas it starts a stroke; on Brush / Eraser it picks the tool; on a slider it sets the value and drags it;
    /// on the colour, opacity or Background it asks the UI to edit them (<see cref="WidgetActivated"/>); Clear empties the painting.
    /// </summary>
    void PressPainter(int nodeId, WidgetRow row, Point world)
    {
        var node = Document.Graph.GetNode(nodeId);
        var (lay, shown, w, h) = PainterGeometry(node, row);
        var (part, prow, bounds) = PainterWidget.PartAt(lay, shown, world);
        var brush = node.PainterBrush;
        switch (part)
        {
            case PainterWidget.Part.Canvas:
            {
                var (x, y) = PainterWidget.ToCanvas(shown, w, h, world);
                var stroke = new PainterWidget.Stroke(x, y, brush.Size, brush.Effective().Hardness);
                PainterCanvas?.BeginStroke(nodeId, (w, h), brush.Effective(), x, y);
                _painterDrag = new PainterDrag(nodeId, row.Name, shown, w, h, stroke, null, default);
                _mode = Mode.Painting;
                SetCursor("crosshair");
                break;
            }
            case PainterWidget.Part.Brush or PainterWidget.Part.Eraser:
                SetPainterBrush(nodeId, brush with { Tool = part == PainterWidget.Part.Brush ? PainterWidget.Tool.Brush : PainterWidget.Tool.Eraser });
                break;
            case PainterWidget.Part.SizeSlider or PainterWidget.Part.HardnessSlider or PainterWidget.Part.WidthSlider or PainterWidget.Part.HeightSlider:
                _painterDrag = new PainterDrag(nodeId, row.Name, shown, w, h, null, prow, PainterWidget.Track(bounds));
                _mode = Mode.DraggingPainterSlider;
                DragPainterSlider(_painterDrag, world);
                break;
            case PainterWidget.Part.Color:
                WidgetActivated?.Invoke(nodeId, PainterWidget.ColorEdit);
                break;
            case PainterWidget.Part.Opacity:
                WidgetActivated?.Invoke(nodeId, PainterWidget.OpacityEdit);
                break;
            case PainterWidget.Part.Background:
                WidgetActivated?.Invoke(nodeId, PainterWidget.BackgroundInput);
                break;
            case PainterWidget.Part.Clear:
                PainterCanvas?.Clear(nodeId);
                ViewChanged?.Invoke();
                break;
        }
    }

    void DragPainterSlider(PainterDrag d, Point world)
    {
        if (d.Slider is not { } slider || PainterWidget.Range(slider) is not { } range || Document.Graph.FindNode(d.NodeId) is not { } node) return;
        int v = PainterWidget.SliderValue(d.Track, world.X, range.Min, range.Max, range.Step);
        switch (slider)
        {
            case PainterWidget.Row.CursorSize: if (node.PainterBrush.Size != v) SetPainterBrush(d.NodeId, node.PainterBrush with { Size = v }); break;
            case PainterWidget.Row.Hardness: if (node.PainterBrush.Hardness != v) SetPainterBrush(d.NodeId, node.PainterBrush with { Hardness = v }); break;
            // Width and Height are the node's inputs (saved, sent with the prompt): the canvas follows them, keeping its top-left
            case PainterWidget.Row.Width or PainterWidget.Row.Height:
            {
                string input = slider == PainterWidget.Row.Width ? PainterWidget.WidthInput : PainterWidget.HeightInput;
                if (!Equals(node.Widgets.GetValueOrDefault(input), (long)v)) Document.SetWidget(d.NodeId, input, (long)v);
                break;
            }
        }
    }

    void MovePainter(PainterDrag d, Point world)
    {
        if (d.Stroke is not { } stroke) return;
        var (x, y) = PainterWidget.ToCanvas(d.Shown, d.W, d.H, world);
        var stamps = stroke.MoveTo(x, y);
        if (stamps.Count > 0) { PainterCanvas?.Stamps(d.NodeId, stamps); ViewChanged?.Invoke(); }
    }

    WidgetRow? CropRow(Hit hit) =>
        Document.Graph.FindNode(hit.NodeId) is { } n ? Hits.Geometry(n).Widgets.FirstOrDefault(w => w.Name == hit.Name && w.IsCrop) : null;

    void PressCrop(int nodeId, WidgetRow row, Point world)
    {
        var lay = CropWidget.Lay(row.Bounds);
        if (lay.LockButton.Contains(world))
        {
            if (!_cropLock.Add((nodeId, row.Name))) _cropLock.Remove((nodeId, row.Name));
            ViewChanged?.Invoke();
            return;
        }
        if (lay.RatioButton.Contains(world)) { CropFieldActivated?.Invoke(nodeId, row.Name, "ratio"); return; }
        foreach (var (field, _, value) in lay.FieldRows)
            if (value.Contains(world)) { CropFieldActivated?.Invoke(nodeId, row.Name, field); return; }
        if (!lay.PictureBox.Contains(world) || CropPictureSize?.Invoke(nodeId) is not { } size || size.W <= 0 || size.H <= 0) return;
        var region = CropWidget.Read(Document.Graph.GetNode(nodeId).Widgets.GetValueOrDefault(row.Name));
        var picture = CropWidget.Fit(lay.PictureBox, size.W, size.H);
        var rect = CropWidget.RegionRect(picture, size.W, size.H, region);
        var corner = CropWidget.CornerAt(rect, world);
        // A drag outside the rectangle does nothing (ComfyUI draws no new one).
        if (corner == CropWidget.Corner.None && !rect.Contains(world)) return;
        var ratio = CropRatio(nodeId, row.Name);
        var aspect = CropWidget.Aspect(ratio) ?? (CropLocked(nodeId, row.Name) && region.W > 0 && region.H > 0 ? (region.W, region.H) : null);
        _cropDrag = new CropDrag(nodeId, row.Name, picture, size.W, size.H, corner, world, region, aspect);
        _mode = Mode.DraggingCrop;
        SetCursor(corner == CropWidget.Corner.None ? "move" : "crosshair");
    }

    void DragCrop(CropDrag d, Point world)
    {
        double dx = (world.X - d.Start.X) / d.Picture.Width * d.PW, dy = (world.Y - d.Start.Y) / d.Picture.Height * d.PH;
        var r = d.Corner == CropWidget.Corner.None ? CropWidget.Move(d.Before, dx, dy, d.PW, d.PH) : CropWidget.Resize(d.Before, d.Corner, dx, dy, d.Aspect, d.PW, d.PH);
        Document.SetWidget(d.NodeId, d.Name, CropWidget.Make(r));
    }

    /// <summary>
    /// A crop field typed in (stored as typed, within the field's range: x, y 0..8192, width, height 1..8192), or the ratio chosen (its height then
    /// follows the width).
    /// </summary>
    public void SetCropField(int nodeId, string name, string field, string value)
    {
        if (Document.Graph.FindNode(nodeId) is not { } node) return;
        var r = CropWidget.Read(node.Widgets.GetValueOrDefault(name));
        if (field == "ratio")
        {
            if (!CropWidget.Ratios.Contains(value)) return;
            _cropRatio[(nodeId, name)] = value;
            var applied = CropWidget.ApplyRatio(r, value);
            if (applied != r) { Document.SetWidget(nodeId, name, CropWidget.Make(applied)); Document.EndGesture(); }
            ViewChanged?.Invoke();
            return;
        }
        if (!double.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v)) return;
        v = Math.Round(v);
        r = field switch
        {
            "x" => r with { X = Math.Clamp(v, 0, 8192) },
            "y" => r with { Y = Math.Clamp(v, 0, 8192) },
            "width" => r with { W = Math.Clamp(v, 1, 8192) },
            "height" => r with { H = Math.Clamp(v, 1, 8192) },
            _ => r,
        };
        Document.SetWidget(nodeId, name, CropWidget.Make(r));
        Document.EndGesture();
    }

    // ---- bounding-box canvases ----

    /// <summary>The box selected on a canvas (node, widget, index): drawn highlighted, its panel shows its fields, Delete removes it.</summary>
    public (int NodeId, string Name, int Index)? SelectedBox { get; private set; }
    readonly HashSet<(int, string)> _boxGridOff = [];
    /// <summary>Whether a canvas snaps to its grid (on until its Grid button is pressed; view state, as in ComfyUI's editor).</summary>
    public bool BoxGrid(int nodeId, string name) => !_boxGridOff.Contains((nodeId, name));
    /// <summary>The box being drawn, in canvas pixels as it would be stored, while a drag on an empty part of a canvas goes on.</summary>
    public (int NodeId, string Name, double X, double Y, double W, double H)? DraftBox { get; private set; }
    /// <summary>A field of the selected box was clicked: the UI edits it in place ("text", "desc" or "palette:&lt;i&gt;"), then calls <see cref="SetBoxField"/>.</summary>
    public event Action<int, string, int, string>? BoxFieldActivated;

    enum BoxAction { Draw, Move, Resize }
    sealed record BoxDrag(int NodeId, string Name, Rect Canvas, double W, double H, BoxAction Action, int Index, BoxesWidget.Corner Corner,
        (double X, double Y) Start, List<BoxesWidget.Box> Before);
    BoxDrag? _boxDrag;

    WidgetRow? BoxesRow(Hit hit) =>
        Document.Graph.FindNode(hit.NodeId) is { } n ? Hits.Geometry(n).Widgets.FirstOrDefault(w => w.Name == hit.Name && w.IsBoxes) : null;

    int SelectedIndex(int nodeId, string name, int count) =>
        SelectedBox is { } s && s.NodeId == nodeId && s.Name == name && s.Index < count ? s.Index : -1;

    /// <summary>
    /// A press on a box canvas: Grid toggles snapping, Clear all empties it; on the canvas a selected box's corner resizes it, a box is selected and
    /// moved, empty canvas draws a new box; on the panel obj / text set the selected box's type, "+" adds a white palette colour, the text, the
    /// description and a swatch are edited by the UI (<see cref="BoxFieldActivated"/>).
    /// </summary>
    void PressBoxes(int nodeId, WidgetRow row, Point world)
    {
        var node = Document.Graph.GetNode(nodeId);
        var (w, h) = BoxesWidget.CanvasSize(node.Widgets);
        var lay = BoxesWidget.Lay(row.Bounds, w, h);
        var boxes = BoxesWidget.Boxes(node.Widgets.GetValueOrDefault(row.Name));
        int sel = SelectedIndex(nodeId, row.Name, boxes.Count);
        if (lay.GridButton.Contains(world))
        {
            if (!_boxGridOff.Add((nodeId, row.Name))) _boxGridOff.Remove((nodeId, row.Name));
            ViewChanged?.Invoke();
            return;
        }
        if (lay.ClearButton.Contains(world))
        {
            if (boxes.Count > 0) { Document.SetWidget(nodeId, row.Name, BoxesWidget.Make([])); Document.EndGesture(); }
            SelectedBox = null;
            ViewChanged?.Invoke();
            return;
        }
        var corner = sel >= 0 ? BoxesWidget.CornerAt(BoxesWidget.BoxRect(lay.Canvas, w, h, boxes[sel]), world) : BoxesWidget.Corner.None;
        if (lay.Canvas.Contains(world) || corner != BoxesWidget.Corner.None)
        {
            var p = BoxesWidget.ToCanvas(lay.Canvas, w, h, world);
            int under = BoxesWidget.BoxAt(boxes, p);
            var (action, index) = corner != BoxesWidget.Corner.None ? (BoxAction.Resize, sel) : under >= 0 ? (BoxAction.Move, under) : (BoxAction.Draw, -1);
            SelectedBox = index >= 0 ? (nodeId, row.Name, index) : null;
            _boxDrag = new BoxDrag(nodeId, row.Name, lay.Canvas, w, h, action, index, corner, p, boxes);
            _mode = Mode.DraggingBox;
            SetCursor(action == BoxAction.Move ? "move" : "crosshair");
            ViewChanged?.Invoke();
            return;
        }
        if (sel < 0) return;
        var box = boxes[sel];
        void Store(BoxesWidget.Box changed)
        {
            boxes[sel] = changed;
            Document.SetWidget(nodeId, row.Name, BoxesWidget.Make(boxes));
            Document.EndGesture();
        }
        if (lay.ObjButton.Contains(world)) { if (box.Type != "obj") Store(box.With("type", "obj")); return; }
        if (lay.TextButton.Contains(world)) { if (box.Type != "text") Store(box.With("type", "text")); return; }
        if (box.Type == "text" && lay.TextField.Contains(world)) { BoxFieldActivated?.Invoke(nodeId, row.Name, sel, "text"); return; }
        if (lay.DescField.Contains(world)) { BoxFieldActivated?.Invoke(nodeId, row.Name, sel, "desc"); return; }
        var palette = box.Palette;
        int swatch = BoxesWidget.SwatchAt(lay.PaletteRow, palette.Count, world);
        if (swatch >= 0) { BoxFieldActivated?.Invoke(nodeId, row.Name, sel, "palette:" + swatch); return; }
        if (BoxesWidget.Plus(lay.PaletteRow, palette.Count).Contains(world))
        {
            palette.Add("#ffffff");
            Store(box.With("palette", new SpawnGen.Engine.Types.ArrayValue(palette)));
        }
    }

    void DragBox(BoxDrag d, Point world)
    {
        var p = BoxesWidget.ToCanvas(d.Canvas, d.W, d.H, world);
        bool grid = BoxGrid(d.NodeId, d.Name);
        double dx = p.X - d.Start.X, dy = p.Y - d.Start.Y;
        if (d.Action == BoxAction.Draw)
        {
            DraftBox = BoxesWidget.Draw(d.Start, p, grid) is { } r ? (d.NodeId, d.Name, r.X, r.Y, r.W, r.H) : null;
            ViewChanged?.Invoke();
            return;
        }
        if (d.Index < 0 || d.Index >= d.Before.Count) return;
        var boxes = new List<BoxesWidget.Box>(d.Before);
        boxes[d.Index] = d.Action == BoxAction.Move ? BoxesWidget.Move(d.Before[d.Index], dx, dy, grid) : BoxesWidget.Resize(d.Before[d.Index], d.Corner, dx, dy, grid);
        Document.SetWidget(d.NodeId, d.Name, BoxesWidget.Make(boxes));
    }

    void ReleaseBox(BoxDrag d)
    {
        if (d.Action == BoxAction.Draw)
        {
            if (DraftBox is { } r && r.NodeId == d.NodeId && r.Name == d.Name)
            {
                var boxes = new List<BoxesWidget.Box>(d.Before) { new(r.X, r.Y, r.W, r.H, BoxesWidget.NewMetadata()) };
                Document.SetWidget(d.NodeId, d.Name, BoxesWidget.Make(boxes));
                SelectedBox = (d.NodeId, d.Name, boxes.Count - 1);
            }
            DraftBox = null;
        }
        Document.EndGesture();
        _boxDrag = null;
        ViewChanged?.Invoke();
    }

    /// <summary>Sets a field of a box (the UI's in-place editing of <see cref="BoxFieldActivated"/>): "text", "desc" or "palette:&lt;i&gt;" (a colour).</summary>
    public void SetBoxField(int nodeId, string name, int index, string field, string value)
    {
        if (Document.Graph.FindNode(nodeId) is not { } node) return;
        var boxes = BoxesWidget.Boxes(node.Widgets.GetValueOrDefault(name));
        if (index < 0 || index >= boxes.Count) return;
        var box = boxes[index];
        if (field is "text" or "desc") boxes[index] = box.With(field, value);
        else if (field.StartsWith("palette:", StringComparison.Ordinal) && int.TryParse(field[8..], out int i) && box.Palette is { } palette && i < palette.Count)
        {
            palette[i] = value;
            boxes[index] = box.With("palette", new SpawnGen.Engine.Types.ArrayValue(palette));
        }
        else return;
        Document.SetWidget(nodeId, name, BoxesWidget.Make(boxes));
        Document.EndGesture();
    }

    /// <summary>A right-click on a palette swatch of the selected box removes that colour (true when one was removed).</summary>
    bool RemoveSwatch(Hit hit, Point world)
    {
        if (BoxesRow(hit) is not { } row || Document.Graph.FindNode(hit.NodeId) is not { } node) return false;
        var boxes = BoxesWidget.Boxes(node.Widgets.GetValueOrDefault(row.Name));
        int sel = SelectedIndex(hit.NodeId, row.Name, boxes.Count);
        if (sel < 0) return false;
        var (w, h) = BoxesWidget.CanvasSize(node.Widgets);
        var palette = boxes[sel].Palette;
        int i = BoxesWidget.SwatchAt(BoxesWidget.Lay(row.Bounds, w, h).PaletteRow, palette.Count, world);
        if (i < 0) return false;
        palette.RemoveAt(i);
        boxes[sel] = boxes[sel].With("palette", new SpawnGen.Engine.Types.ArrayValue(palette));
        Document.SetWidget(hit.NodeId, row.Name, BoxesWidget.Make(boxes));
        Document.EndGesture();
        return true;
    }

    /// <summary>Delete with a box selected removes the box, not the node (true when it did).</summary>
    bool DeleteSelectedBox()
    {
        if (SelectedBox is not { } s || Document.Graph.FindNode(s.NodeId) is not { } node) return false;
        var boxes = BoxesWidget.Boxes(node.Widgets.GetValueOrDefault(s.Name));
        SelectedBox = null;
        if (s.Index >= boxes.Count) return false;
        boxes.RemoveAt(s.Index);
        Document.SetWidget(s.NodeId, s.Name, BoxesWidget.Make(boxes));
        Document.EndGesture();
        ViewChanged?.Invoke();
        return true;
    }

    // ---- pointer ----

    public void PointerDown(Point screen, PointerButton button, Modifiers mods = Modifiers.None, int clickCount = 1)
    {
        _downScreen = _lastScreen = screen;
        var world = _lastWorld = Viewport.ScreenToWorld(screen);
        _moved = false;

        if (button == PointerButton.Middle || (button == PointerButton.Left && mods.HasFlag(Modifiers.Space)))
        {
            _mode = Mode.Panning;
            SetCursor("grabbing");
            return;
        }

        if (button == PointerButton.Left && MinimapVisible && MinimapScreenRect.Contains(screen))
        {
            _mode = Mode.Minimap;
            _minimapLock = MinimapMapping();
            CenterViewFromMinimap(screen);
            SetCursor("grabbing");
            return;
        }

        var hit = Hits.Test(world);
        // A press anywhere but the selected box's canvas lets the box go.
        if (SelectedBox is { } held && !(hit.Kind == HitKind.Widget && hit.NodeId == held.NodeId && hit.Name == held.Name)) { SelectedBox = null; ViewChanged?.Invoke(); }
        if (button == PointerButton.Right)
        {
            if (hit.Kind == HitKind.Widget && RemoveSwatch(hit, world)) return;
            if (hit.Kind is HitKind.NodeBody or HitKind.TitleBar or HitKind.Widget && !_selected.Contains(hit.NodeId)) SelectOnly(hit.NodeId);
            if (hit.Kind == HitKind.GroupTitle) { _selected.Clear(); SelectedLink = null; SelectedGroup = hit.NodeId; ViewChanged?.Invoke(); }
            ContextMenuRequested?.Invoke(hit, screen);
            return;
        }
        if (button != PointerButton.Left) return;
        // The App Builder picks with a click: the widget or node is chosen, not edited, moved or selected (panning and the minimap still work).
        // The upload button is not a value: an app gets it with the file combo it fills.
        if (Picking == PickTarget.Widgets && hit.Kind == HitKind.Widget && hit.Name is { } pickedWidget && pickedWidget != UploadWidget.Name)
        {
            WidgetPicked?.Invoke(hit.NodeId, pickedWidget);
            return;
        }
        if (Picking == PickTarget.Nodes && hit.Kind is HitKind.NodeBody or HitKind.TitleBar or HitKind.Widget)
        {
            NodePicked?.Invoke(hit.NodeId);
            return;
        }
        if (Picking != PickTarget.None && hit.Kind is HitKind.NodeBody or HitKind.TitleBar or HitKind.Widget or HitKind.InputSlot or HitKind.OutputSlot
            or HitKind.ResizeHandle or HitKind.CollapseButton)
            return; // nothing else on a node reacts while picking


        _pressed = hit;
        switch (hit.Kind)
        {
            case HitKind.OutputSlot:
                Draft = new LinkDraft { StartsAtOutput = true, NodeId = hit.NodeId, Output = hit.Index, Cursor = world };
                _mode = Mode.DraggingLink;
                break;

            case HitKind.InputSlot:
                var existing = Document.Graph.LinkInto(hit.NodeId, hit.Name!);
                // Dragging a connected input picks its link up (to move it elsewhere or drop it); an empty input starts a link backwards.
                Draft = existing is not null
                    ? new LinkDraft { StartsAtOutput = true, NodeId = existing.FromNode, Output = existing.FromOutput, PickedUp = existing, Cursor = world }
                    : new LinkDraft { StartsAtOutput = false, NodeId = hit.NodeId, Input = hit.Name, Cursor = world };
                _mode = Mode.DraggingLink;
                break;

            case HitKind.ResizeHandle:
                var node = Document.Graph.GetNode(hit.NodeId);
                var g = Hits.Geometry(node);
                _resizeGrabOffset = g.Bounds.Right - world.X;
                SelectOnly(hit.NodeId);
                _mode = Mode.Resizing;
                break;

            case HitKind.CollapseButton:
                Document.SetCollapsed(hit.NodeId, !Document.Graph.GetNode(hit.NodeId).Collapsed);
                Document.EndGesture();
                break;

            case HitKind.Widget when PainterRow(hit) is { } painterRow:
                SelectOnly(hit.NodeId);
                PressPainter(hit.NodeId, painterRow, world);
                break;

            case HitKind.Widget when CropRow(hit) is { } cropRow:
                SelectOnly(hit.NodeId);
                PressCrop(hit.NodeId, cropRow, world);
                break;

            case HitKind.Widget when BoxesRow(hit) is { } boxesRow:
                SelectOnly(hit.NodeId);
                PressBoxes(hit.NodeId, boxesRow, world);
                break;

            case HitKind.Widget when CurveRow(hit) is { } curveRow:
                SelectOnly(hit.NodeId);
                PressCurve(hit.NodeId, curveRow, world, clickCount);
                break;

            case HitKind.Widget:
                SelectOnly(hit.NodeId);
                _mode = Mode.PressedWidget;
                _number = BeginNumber(hit, world);
                break;

            case HitKind.TitleBar when clickCount >= 2:
                TitleEditRequested?.Invoke(hit.NodeId);
                break;

            case HitKind.TitleBar:
            case HitKind.NodeBody:
                if (mods.HasFlag(Modifiers.Shift) || mods.HasFlag(Modifiers.Ctrl)) ToggleSelect(hit.NodeId);
                else if (!_selected.Contains(hit.NodeId)) SelectOnly(hit.NodeId);
                else Document.Graph.BringToFront(hit.NodeId);
                _mode = _selected.Contains(hit.NodeId) ? Mode.DraggingNodes : Mode.Idle;
                if (_mode == Mode.DraggingNodes) { var pressedNode = Document.Graph.GetNode(hit.NodeId); _dragRaw = new Point(pressedNode.X, pressedNode.Y); }
                break;

            case HitKind.Link:
                _selected.Clear();
                SelectedGroup = null;
                SelectedLink = hit.LinkId;
                ViewChanged?.Invoke();
                break;

            case HitKind.GroupTitle when clickCount >= 2:
                GroupTitleEditRequested?.Invoke(hit.NodeId);
                break;

            case HitKind.GroupTitle:
            {
                var group = Document.Graph.GetGroup(hit.NodeId);
                _selected.Clear();
                SelectedLink = null;
                SelectedGroup = group.Id;
                // The nodes that move with the group are fixed now, so a node dragged past the edge mid-gesture does not fall out of it.
                _groupCarry = [.. Document.Graph.NodesInside(group, n => Hits.Geometry(n).Bounds)];
                _mode = Mode.DraggingGroup;
                ViewChanged?.Invoke();
                break;
            }

            case HitKind.GroupResize:
            {
                var group = Document.Graph.GetGroup(hit.NodeId);
                _groupGrabOffset = new Point(group.X + group.Width - world.X, group.Y + group.Height - world.Y);
                _selected.Clear();
                SelectedLink = null;
                SelectedGroup = group.Id;
                _mode = Mode.ResizingGroup;
                ViewChanged?.Invoke();
                break;
            }

            default: // empty canvas
                if (clickCount >= 2) { SearchRequested?.Invoke(world, null); break; }
                if (mods.HasFlag(Modifiers.Ctrl))
                {
                    _boxAdds = mods.HasFlag(Modifiers.Shift);
                    _boxBase = _boxAdds ? [.. _selected] : [];
                    SelectionBox = new Rect(world.X, world.Y, 0, 0);
                    _mode = Mode.BoxSelecting;
                }
                else
                {
                    _mode = Mode.Panning; // a plain drag on the background pans, like ComfyUI
                    SetCursor("grabbing");
                }
                break;
        }
    }

    static double StepOf(WidgetSpec spec) => spec.Step is > 0 ? spec.Step.Value : spec.Kind == WidgetKind.Int ? 1 : 0.1;

    (int, string, WidgetSpec, double, int)? BeginNumber(Hit hit, Point world)
    {
        var node = Document.Graph.GetNode(hit.NodeId);
        var row = Hits.Geometry(node).Widgets.FirstOrDefault(w => w.Name == hit.Name);
        if (row is null || row.Spec.Kind is not (WidgetKind.Int or WidgetKind.Float)) return null;
        node.Widgets.TryGetValue(row.Name, out var value);
        double start = Convert.ToDouble(value ?? row.Spec.Default ?? 0.0, System.Globalization.CultureInfo.InvariantCulture);
        int arrow = world.X - row.Bounds.X < ArrowZone ? -1 : row.Bounds.Right - world.X < ArrowZone ? 1 : 0;
        return (hit.NodeId, row.Name, row.Spec, start, arrow);
    }

    /// <summary>Sets a number widget to <paramref name="value"/> clamped to its range; floats snap to the step grid so 0.1 steps do not pile up rounding noise.</summary>
    void SetNumber((int NodeId, string Name, WidgetSpec Spec, double Start, int Arrow) n, double value)
    {
        if (n.Spec.Min is { } min) value = Math.Max(min, value);
        if (n.Spec.Max is { } max) value = Math.Min(max, value);
        if (n.Spec.Kind == WidgetKind.Int) Document.SetWidget(n.NodeId, n.Name, (long)Math.Round(value));
        else
        {
            double step = StepOf(n.Spec);
            Document.SetWidget(n.NodeId, n.Name, Math.Round(Math.Round(value / step) * step, 6));
        }
    }

    public void PointerMove(Point screen, Modifiers mods = Modifiers.None)
    {
        var world = PointerWorld = Viewport.ScreenToWorld(screen);
        if (!_moved && _mode != Mode.Idle && screen.DistanceTo(_downScreen) >= DragThresholdPixels) _moved = true;

        switch (_mode)
        {
            case Mode.DraggingCurvePoint when _curve is { } drag:
                MoveCurvePoint(drag, world);
                break;

            case Mode.DraggingBox when _boxDrag is { } boxDrag:
                DragBox(boxDrag, world);
                break;

            case Mode.DraggingCrop when _cropDrag is { } cropDrag:
                DragCrop(cropDrag, world);
                break;

            case Mode.Painting when _painterDrag is { } paint:
                MovePainter(paint, world);
                break;

            case Mode.DraggingPainterSlider when _painterDrag is { } sliderDrag:
                DragPainterSlider(sliderDrag, world);
                break;

            case Mode.Panning:
                Viewport.Pan(screen.X - _lastScreen.X, screen.Y - _lastScreen.Y);
                ViewChanged?.Invoke();
                break;

            case Mode.Minimap:
                CenterViewFromMinimap(screen);
                break;

            case Mode.DraggingGroup when _moved && SelectedGroup is { } dragged:
                Document.MoveGroup(dragged, world.X - _lastWorld.X, world.Y - _lastWorld.Y, _groupCarry);
                SetCursor("move");
                break;

            case Mode.ResizingGroup when SelectedGroup is { } resized:
            {
                var group = Document.Graph.GetGroup(resized);
                Document.SetGroupBounds(resized, group.X, group.Y, world.X + _groupGrabOffset.X - group.X, world.Y + _groupGrabOffset.Y - group.Y);
                break;
            }

            case Mode.PressedWidget when _moved && _number is { Arrow: 0 } scrub:
                SetNumber(scrub, scrub.Start + Math.Truncate((screen.X - _downScreen.X) / ScrubPixelsPerStep) * StepOf(scrub.Spec));
                SetCursor("ew-resize");
                break;

            case Mode.DraggingNodes when _moved:
                MoveSelectedNodes(world.X - _lastWorld.X, world.Y - _lastWorld.Y);
                SetCursor("move");
                break;

            case Mode.Resizing:
                var node = Document.Graph.GetNode(_pressed.NodeId);
                Document.SetWidth(node.Id, Math.Max(90, world.X + _resizeGrabOffset - node.X));
                break;

            case Mode.DraggingLink:
                UpdateDraft(world);
                break;

            case Mode.BoxSelecting:
                SelectionBox = Rect.FromCorners(Viewport.ScreenToWorld(_downScreen), world);
                _selected.Clear();
                _selected.UnionWith(_boxBase);
                foreach (var n in Document.Graph.Nodes)
                    if (Hits.Geometry(n).Bounds.Intersects(SelectionBox.Value)) _selected.Add(n.Id);
                ViewChanged?.Invoke();
                break;

            case Mode.Idle:
                var hover = Hits.Test(world);
                // Over a Compare Images picture the split moves with the pointer, so every move redraws.
                if (hover.Kind == HitKind.NodeBody && Document.Graph.FindNode(hover.NodeId)?.CompareWith is not null) ViewChanged?.Invoke();
                if (hover != Hover)
                {
                    Hover = hover;
                    SetCursor(hover.Kind switch
                    {
                        HitKind.OutputSlot or HitKind.InputSlot => "crosshair",
                        HitKind.Widget or HitKind.CollapseButton or HitKind.Link => "pointer",
                        HitKind.ResizeHandle or HitKind.GroupResize => "nwse-resize",
                        HitKind.TitleBar or HitKind.GroupTitle => "move",
                        _ => "default",
                    });
                    ViewChanged?.Invoke();
                }
                break;
        }
        _lastScreen = screen;
        _lastWorld = world;
    }

    public void PointerUp(Point screen, PointerButton button, Modifiers mods = Modifiers.None)
    {
        var world = Viewport.ScreenToWorld(screen);
        var mode = _mode;
        _mode = Mode.Idle;

        switch (mode)
        {
            case Mode.Panning:
                if (!_moved && button == PointerButton.Left) ClearSelection(); // a click on the background deselects
                break;
            case Mode.DraggingNodes:
            case Mode.Resizing:
            case Mode.DraggingGroup:
            case Mode.ResizingGroup:
                Document.EndGesture();
                break;
            case Mode.Minimap:
                _minimapLock = null;
                break;
            case Mode.DraggingCurvePoint:
                Document.EndGesture();
                _curve = null;
                break;
            case Mode.DraggingBox when _boxDrag is { } boxDrag:
                ReleaseBox(boxDrag);
                break;
            case Mode.DraggingCrop:
                Document.EndGesture();
                _cropDrag = null;
                break;
            case Mode.Painting when _painterDrag is { } paint:
                PainterCanvas?.EndStroke(paint.NodeId);
                _painterDrag = null;
                SetCursor("default");
                ViewChanged?.Invoke();
                break;
            case Mode.DraggingPainterSlider:
                Document.EndGesture();
                _painterDrag = null;
                break;
            case Mode.PressedWidget:
                if (_moved && _number is not null) Document.EndGesture();
                else if (!_moved && _number is { Arrow: not 0 } arrow) { SetNumber(arrow, arrow.Start + arrow.Arrow * StepOf(arrow.Spec)); Document.EndGesture(); }
                else if (!_moved) WidgetActivated?.Invoke(_pressed.NodeId, _pressed.Name!);
                _number = null;
                break;
            case Mode.DraggingLink:
                ReleaseLink(world);
                break;
            case Mode.BoxSelecting:
                SelectionBox = null;
                break;
        }
        Draft = null;
        _pressed = default;
        SetCursor("default");
        ViewChanged?.Invoke();
    }

    /// <summary>Alt+C: collapses the selected nodes, or expands them when they all are collapsed (pinned ones stay); one undo step.</summary>
    public bool ToggleCollapseSelection()
    {
        var nodes = _selected.Select(Document.Graph.FindNode).OfType<EditorNode>().Where(n => !n.Pinned).ToList();
        if (nodes.Count == 0) return false;
        bool collapse = nodes.Any(n => !n.Collapsed);
        Document.Group(() => { foreach (var n in nodes) Document.SetCollapsed(n.Id, collapse); });
        Document.EndGesture();
        ViewChanged?.Invoke();
        return true;
    }

    /// <summary>
    /// The selection's Align (ComfyUI's, measured): Top / Left move every selected node to the topmost top / leftmost left; Bottom / Right line their
    /// bottoms / right edges up with the lowest bottom / rightmost edge. Pinned nodes stay; one undo step. False with fewer than two nodes.
    /// </summary>
    public bool AlignSelection(AlignEdge edge)
    {
        var nodes = _selected.Select(Document.Graph.FindNode).OfType<EditorNode>().Where(n => !n.Pinned).ToList();
        if (_selected.Count < 2 || nodes.Count == 0) return false;
        var bounds = _selected.Select(Document.Graph.FindNode).OfType<EditorNode>().ToDictionary(n => n.Id, n => Hits.Geometry(n).Bounds);
        double target = edge switch
        {
            AlignEdge.Top => bounds.Values.Min(b => b.Y),
            AlignEdge.Bottom => bounds.Values.Max(b => b.Bottom),
            AlignEdge.Left => bounds.Values.Min(b => b.X),
            _ => bounds.Values.Max(b => b.Right),
        };
        Document.Group(() =>
        {
            foreach (var n in nodes)
            {
                var b = bounds[n.Id];
                var (dx, dy) = edge switch
                {
                    AlignEdge.Top => (0.0, target - b.Y),
                    AlignEdge.Bottom => (0.0, target - b.Bottom),
                    AlignEdge.Left => (target - b.X, 0.0),
                    _ => (target - b.Right, 0.0),
                };
                Document.MoveNodes([n.Id], dx, dy);
            }
        });
        Document.EndGesture();
        ViewChanged?.Invoke();
        return true;
    }

    /// <summary>Zoom In / Zoom Out from the keyboard: about the middle of the canvas, a wheel notch's worth (1.1x).</summary>
    public void ZoomStep(bool zoomIn)
    {
        Viewport.ZoomAt(new Point(ScreenSize.X / 2, ScreenSize.Y / 2), zoomIn ? 1.1 : 1 / 1.1);
        ViewChanged?.Invoke();
    }

    public void Wheel(Point screen, double deltaY, Modifiers mods = Modifiers.None)
    {
        Viewport.ZoomAt(screen, Math.Pow(1.001, -deltaY));
        ViewChanged?.Invoke();
    }

    // ---- link dragging ----

    void UpdateDraft(Point world)
    {
        var d = Draft!;
        d.Cursor = world;
        d.Target = null;
        d.Problem = null;
        var hit = Hits.Test(world);

        if (d.StartsAtOutput)
        {
            switch (hit.Kind)
            {
                case HitKind.InputSlot:
                    d.Problem = Document.Graph.WhyCannotConnect(Document.Registry, d.NodeId, d.Output, hit.NodeId, hit.Name!);
                    if (d.Problem is null) d.Target = hit;
                    break;
                case HitKind.NodeBody or HitKind.TitleBar or HitKind.Widget:
                    // Over a node but not a slot: the link would go to its first matching input.
                    if (FirstInputFor(d.NodeId, d.Output, hit.NodeId) is { } input) d.Target = new Hit(HitKind.InputSlot, hit.NodeId, input);
                    break;
            }
        }
        else
        {
            switch (hit.Kind)
            {
                case HitKind.OutputSlot:
                    d.Problem = Document.Graph.WhyCannotConnect(Document.Registry, hit.NodeId, hit.Index, d.NodeId, d.Input!);
                    if (d.Problem is null) d.Target = hit;
                    break;
                case HitKind.NodeBody or HitKind.TitleBar or HitKind.Widget:
                    if (FirstOutputFor(hit.NodeId, d.NodeId, d.Input!) is { } output) d.Target = new Hit(HitKind.OutputSlot, hit.NodeId, Index: output);
                    break;
            }
        }
        ViewChanged?.Invoke();
    }

    void ReleaseLink(Point world)
    {
        var d = Draft!;
        UpdateDraft(world);

        if (d.Target is { } target)
        {
            Document.Group(() =>
            {
                if (d.PickedUp is not null) Document.Disconnect(d.PickedUp.Id);
                string? error;
                if (d.StartsAtOutput) Document.Connect(d.NodeId, d.Output, target.NodeId, target.Name!, out error);
                else Document.Connect(target.NodeId, target.Index, d.NodeId, d.Input!, out error);
                if (error is not null) Message?.Invoke(error);
            });
            return;
        }

        if (d.Problem is not null)
        {
            Message?.Invoke(d.Problem); // dropped on a slot that refuses it: the link stays where it was
            return;
        }

        if (!_moved) return; // a click on a slot, not a drag

        var onCanvas = Hits.Test(world).Kind is HitKind.None or HitKind.Link;
        if (d.PickedUp is not null)
        {
            Document.Disconnect(d.PickedUp.Id); // dragged a link off its input and let go: it is removed
            if (onCanvas) SearchRequested?.Invoke(world, new LinkDraft { StartsAtOutput = true, NodeId = d.NodeId, Output = d.Output });
        }
        else if (onCanvas)
        {
            SearchRequested?.Invoke(world, d);
        }
    }

    /// <summary>The first input of <paramref name="toNode"/> that accepts the output, preferring one that is still free.</summary>
    string? FirstInputFor(int fromNode, int fromOutput, int toNode)
    {
        var to = Document.Graph.FindNode(toNode);
        var schema = to is null ? null : Document.Registry.GetSchema(to.ClassType);
        if (schema is null) return null;
        var candidates = schema.Inputs
            .Where(i => Document.Graph.WhyCannotConnect(Document.Registry, fromNode, fromOutput, toNode, i.Name) is null).ToList();
        return (candidates.FirstOrDefault(i => Document.Graph.LinkInto(toNode, i.Name) is null) ?? candidates.FirstOrDefault())?.Name;
    }

    int? FirstOutputFor(int fromNode, int toNode, string toInput)
    {
        var from = Document.Graph.FindNode(fromNode);
        var schema = from is null ? null : Document.Registry.GetSchema(from.ClassType);
        if (schema is null) return null;
        for (int i = 0; i < schema.Outputs.Count; i++)
            if (Document.Graph.WhyCannotConnect(Document.Registry, fromNode, i, toNode, toInput) is null) return i;
        return null;
    }

    bool ConnectToNode(int fromNode, int fromOutput, int toNode, out string? error)
    {
        var input = FirstInputFor(fromNode, fromOutput, toNode);
        error = input is null ? "No matching input." : null;
        return input is not null && Document.Connect(fromNode, fromOutput, toNode, input, out error) is not null;
    }

    bool ConnectFromNode(int fromNode, int toNode, string toInput, out string? error)
    {
        var output = FirstOutputFor(fromNode, toNode, toInput);
        error = output is null ? "No matching output." : null;
        return output is not null && Document.Connect(fromNode, output.Value, toNode, toInput, out error) is not null;
    }

    // ---- keyboard ----

    /// <summary>Handles an editor shortcut. <paramref name="key"/> is the lower-case key name ("z", "delete", "escape"). Returns true when it was used.</summary>
    public bool Key(string key, Modifiers mods = Modifiers.None)
    {
        bool ctrl = mods.HasFlag(Modifiers.Ctrl), shift = mods.HasFlag(Modifiers.Shift);
        switch (key)
        {
            case "delete" or "backspace" when !ctrl && SelectedBox is not null:
                return DeleteSelectedBox();
            case "delete" or "backspace" when !ctrl:
                DeleteSelection();
                return true;
            case "escape":
                if (Draft is not null) { Draft = null; _mode = Mode.Idle; ViewChanged?.Invoke(); return true; }
                if (_selected.Count == 0 && SelectedLink is null && SelectedGroup is null) return false; // nothing to clear: the Studio's (leave a subgraph ...)
                ClearSelection();
                return true;
            case "z" when ctrl && !shift:
                Document.Undo();
                return true;
            case "y" when ctrl:
            case "z" when ctrl && shift:
                Document.Redo();
                return true;
            case "a" when ctrl:
                SelectAll();
                return true;
            case "g" when ctrl:
                return GroupSelection();
            case "e" when ctrl && shift:
                return ToggleSubgraph();
            case "c" when ctrl:
                Copy();
                return true;
            case "v" when ctrl:
                Paste(_lastWorld, keepExternalInputs: shift);
                return true;
            case "m" when ctrl:
                ToggleMode(NodeMode.Never);
                return true;
            case "b" when ctrl:
                ToggleMode(NodeMode.Bypass);
                return true;
            case "p" when !ctrl && !shift:
                return TogglePin();
            case "c" when mods.HasFlag(Modifiers.Alt) && !ctrl:
                return ToggleCollapseSelection();
            case "f" or "home" when !ctrl:
                FitToView(selectionOnly: _selected.Count > 0);
                return true;
        }
        return false;
    }

    /// <summary>Ctrl+G: a group box around the selected nodes. False when nothing is selected.</summary>
    /// <summary>Packs the selected nodes into one subgraph node, or unpacks the selected subgraph (Ctrl+Shift+E). False when there was nothing to do (a message says why).</summary>
    public bool ToggleSubgraph()
    {
        if (_selected.Count == 1 && SubgraphLibrary.Get(Document.Graph.GetNode(_selected.First()).ClassType) is not null)
        {
            var id = _selected.First();
            bool ok = Document.UnpackSubgraph(id, out var problem);
            Document.EndGesture();
            if (!ok) Message?.Invoke(problem ?? "Could not unpack.");
            else { _selected.Clear(); ViewChanged?.Invoke(); }
            return ok;
        }
        var node = Document.ConvertToSubgraph(_selected.ToList(), "Subgraph", out var error);
        Document.EndGesture();
        if (node is null) { Message?.Invoke(error ?? "Could not pack the selection."); return false; }
        SelectOnly(node.Id);
        return true;
    }

    public bool GroupSelection()
    {
        if (_selected.Count == 0) return false;
        var group = Document.AddGroupAround(_selected.Select(Document.Graph.GetNode), n => Hits.Geometry(n).Bounds);
        Document.EndGesture();
        if (group is null) return false;
        _selected.Clear();
        SelectedGroup = group.Id;
        ViewChanged?.Invoke();
        return true;
    }

    /// <summary>P: pins the selected nodes (or group), or unpins them when every one is already pinned.</summary>
    public bool TogglePin()
    {
        if (_selected.Count == 0 && SelectedGroup is { } sg)
        {
            Document.SetGroupPinned(sg, !Document.Graph.GetGroup(sg).Pinned);
            Document.EndGesture();
            ViewChanged?.Invoke();
            return true;
        }
        if (_selected.Count == 0) return false;
        bool allPinned = _selected.All(id => Document.Graph.GetNode(id).Pinned);
        Document.Group(() => { foreach (var id in _selected) Document.SetPinned(id, !allPinned); });
        Document.EndGesture();
        ViewChanged?.Invoke();
        return true;
    }

    public void DeleteSelection()
    {
        if (SelectedGroup is { } sg && _selected.Count == 0 && SelectedLink is null)
        {
            if (Document.Graph.GetGroup(sg).Pinned) { Message?.Invoke("The group is pinned. Unpin it (P) to delete it."); return; }
            Document.DeleteGroup(sg);
            SelectedGroup = null;
            ViewChanged?.Invoke();
            return;
        }
        if (_selected.Count == 0 && SelectedLink is null) return;
        var deletable = _selected.Where(id => !Document.Graph.GetNode(id).Pinned).ToList();
        if (deletable.Count < _selected.Count) Message?.Invoke(deletable.Count == 0 ? "Pinned nodes are not deleted. Unpin them (P) first." : "Pinned nodes were kept.");
        Document.Group(() =>
        {
            if (SelectedLink is { } l) Document.Disconnect(l);
            Document.DeleteNodes(deletable);
        });
        _selected.RemoveWhere(deletable.Contains);
        SelectedLink = null;
        ViewChanged?.Invoke();
    }

    void ToggleMode(NodeMode mode)
    {
        if (_selected.Count == 0) return;
        // If every selected node already has the mode, switch it off; otherwise switch it on for all.
        bool allHave = _selected.All(id => Document.Graph.GetNode(id).Mode == mode);
        Document.Group(() =>
        {
            foreach (var id in _selected) Document.SetMode(id, allHave ? NodeMode.Always : mode);
        });
    }

    /// <summary>Asks the UI to redraw (something outside the editor changed what is shown: a result arrived, a picture loaded).</summary>
    public void Invalidate() => ViewChanged?.Invoke();

    // ---- snapping ----

    /// <summary>Nodes jump to multiples of <see cref="GridSize"/> while they are dragged.</summary>
    public bool SnapToGrid { get; set; }
    public int GridSize { get; set; } = 10;
    Point _dragRaw;   // where the pressed node would be without snapping: the drag accumulates here so small moves still add up to the next grid line

    void MoveSelectedNodes(double dx, double dy)
    {
        if (!SnapToGrid || !Document.Graph.Nodes.Any(n => n.Id == _pressed.NodeId)) { Document.MoveNodes(_selected, dx, dy); return; }
        var lead = Document.Graph.GetNode(_pressed.NodeId);
        if (lead.Pinned) { Document.MoveNodes(_selected, dx, dy); return; }
        _dragRaw = new Point(_dragRaw.X + dx, _dragRaw.Y + dy);
        double g = Math.Max(1, GridSize);
        double tx = Math.Round(_dragRaw.X / g) * g, ty = Math.Round(_dragRaw.Y / g) * g;
        Document.MoveNodes(_selected, tx - lead.X, ty - lead.Y);
    }

    // ---- minimap ----

    (double Scale, Point Origin)? _minimapLock;

    public const double MinimapWidth = 200, MinimapHeight = 140, MinimapMargin = 12;

    /// <summary>The small overview of the whole graph in a corner of the canvas: drawn by the UI, clicked and dragged here to move the view.</summary>
    public bool MinimapVisible { get; set; } = true;

    /// <summary>Show each node's id in its title bar (a drawing option the UI reads).</summary>
    public bool ShowNodeIds { get; set; }

    /// <summary>Where the minimap sits, in canvas pixels (bottom right).</summary>
    public Rect MinimapScreenRect => new(ScreenSize.X - MinimapWidth - MinimapMargin, ScreenSize.Y - MinimapHeight - MinimapMargin, MinimapWidth, MinimapHeight);

    /// <summary>
    /// The map from world to minimap pixels: the world area it shows is every node and group plus the part in view, so the view's rectangle is always on it,
    /// scaled to fit and centred. <paramref name="Scale"/> is minimap pixels per world unit; <paramref name="Origin"/> is the world point at the minimap's top left.
    /// </summary>
    /// <param name="nodes">The nodes' bounds when the caller has them: laying out every node is the costly part. Ask once a frame and hand the result to <see cref="WorldToMinimap(Point, ValueTuple{double, Point})"/>;
    /// asked again for every node it drew, the minimap took a second a frame at 200 nodes, and the page died (2026-12-23).</param>
    public (double Scale, Point Origin) MinimapMapping(IEnumerable<Rect>? nodes = null)
    {
        if (_minimapLock is { } locked) return locked; // while dragging on it the map must hold still, or it would slide under the pointer
        var area = Viewport.VisibleWorld(ScreenSize.X, ScreenSize.Y);
        foreach (var b in nodes ?? Document.Graph.Nodes.Select(n => Hits.Geometry(n).Bounds)) area = Rect.Union(area, b);
        foreach (var g in Document.Graph.Groups) area = Rect.Union(area, new Rect(g.X, g.Y, g.Width, g.Height));
        double scale = Math.Min((MinimapWidth - 8) / area.Width, (MinimapHeight - 8) / area.Height);
        double shownW = MinimapWidth / scale, shownH = MinimapHeight / scale;
        return (scale, new Point(area.X - (shownW - area.Width) / 2, area.Y - (shownH - area.Height) / 2));
    }

    public Point MinimapToWorld(Point screen)
    {
        var (scale, origin) = MinimapMapping();
        var r = MinimapScreenRect;
        return new Point(origin.X + (screen.X - r.X) / scale, origin.Y + (screen.Y - r.Y) / scale);
    }

    public Point WorldToMinimap(Point world) => WorldToMinimap(world, MinimapMapping());

    /// <summary>With a mapping from <see cref="MinimapMapping"/>, for many points of one frame.</summary>
    public Point WorldToMinimap(Point world, (double Scale, Point Origin) map)
    {
        var (scale, origin) = map;
        var r = MinimapScreenRect;
        return new Point(r.X + (world.X - origin.X) * scale, r.Y + (world.Y - origin.Y) * scale);
    }

    void CenterViewFromMinimap(Point screen)
    {
        Viewport.CenterOn(MinimapToWorld(screen), ScreenSize.X, ScreenSize.Y);
        ViewChanged?.Invoke();
    }

    /// <summary>Fits every node into the part of the canvas that panels leave free (insets in screen pixels).</summary>
    public void FitToView(double left, double top, double right, double bottom)
    {
        var full = ScreenSize;
        ScreenSize = new Point(Math.Max(full.X - left - right, 100), Math.Max(full.Y - top - bottom, 100));
        try { FitToView(); }
        finally { ScreenSize = full; }
        Viewport.Set(Viewport.Scale, Viewport.OffsetX + left, Viewport.OffsetY + top);
        ViewChanged?.Invoke();
    }

    public void FitToView(bool selectionOnly = false)
    {
        var nodes = selectionOnly ? Document.Graph.Nodes.Where(n => _selected.Contains(n.Id)) : Document.Graph.Nodes;
        Rect? all = null;
        foreach (var n in nodes)
        {
            var b = Hits.Geometry(n).Bounds;
            all = all is null ? b : Rect.Union(all.Value, b);
        }
        if (all is null) Viewport.Reset();
        else Viewport.Fit(all.Value, ScreenSize.X, ScreenSize.Y);
        ViewChanged?.Invoke();
    }

    // ---- clipboard ----

    sealed record Clipboard(List<EditorNode> Nodes, List<EditorLink> InternalLinks, List<EditorLink> ExternalInputLinks);

    public bool CanPaste => _clipboard is { Nodes.Count: > 0 };

    public void Copy()
    {
        if (_selected.Count == 0) return;
        var nodes = _selected.Select(Document.Graph.GetNode).Select(n => n.Clone()).ToList();
        var links = Document.Graph.Links.ToList();
        _clipboard = new Clipboard(
            nodes,
            links.Where(l => _selected.Contains(l.FromNode) && _selected.Contains(l.ToNode)).ToList(),
            links.Where(l => !_selected.Contains(l.FromNode) && _selected.Contains(l.ToNode)).ToList());
    }

    /// <summary>Pastes the copied nodes with their top-left at <paramref name="at"/>, with the links among them; optionally also re-links their inputs to the original sources.</summary>
    public void Paste(Point at, bool keepExternalInputs = false)
    {
        if (_clipboard is not { Nodes.Count: > 0 } clip) return;
        PasteClip(clip, at, keepExternalInputs);
    }

    /// <summary>Clone (the node menu's): copies of the nodes with the links among them, a step down and right, selected; the clipboard is left alone.</summary>
    public void Duplicate(IReadOnlyCollection<int> ids)
    {
        var set = ids.Where(id => Document.Graph.FindNode(id) is not null).ToHashSet();
        if (set.Count == 0) return;
        var nodes = set.Select(Document.Graph.GetNode).Select(n => n.Clone()).ToList();
        var links = Document.Graph.Links.Where(l => set.Contains(l.FromNode) && set.Contains(l.ToNode)).ToList();
        PasteClip(new Clipboard(nodes, links, []), new Point(nodes.Min(n => n.X) + 30, nodes.Min(n => n.Y) + 30), keepExternalInputs: false);
    }

    /// <summary>Puts copies of nodes from elsewhere (a node template) with the links among them, top-left at <paramref name="at"/>, selected; one undo step.</summary>
    public void PasteNodes(IReadOnlyCollection<EditorNode> nodes, IEnumerable<EditorLink> links, Point at)
    {
        if (nodes.Count == 0) return;
        var ids = nodes.Select(n => n.Id).ToHashSet();
        PasteClip(new Clipboard([.. nodes.Select(n => n.Clone())], [.. links.Where(l => ids.Contains(l.FromNode) && ids.Contains(l.ToNode))], []), at, keepExternalInputs: false);
    }

    void PasteClip(Clipboard clip, Point at, bool keepExternalInputs)
    {
        double minX = clip.Nodes.Min(n => n.X), minY = clip.Nodes.Min(n => n.Y);
        var map = new Dictionary<int, int>();
        var created = new List<int>();

        Document.Group(() =>
        {
            foreach (var original in clip.Nodes)
            {
                var added = Document.AddNode(original.ClassType, at.X + original.X - minX, at.Y + original.Y - minY);
                foreach (var (name, value) in original.Widgets) Document.SetWidget(added.Id, name, value);
                Document.SetTitle(added.Id, original.Title);
                if (original.Mode != NodeMode.Always) Document.SetMode(added.Id, original.Mode);
                if (original.Width is { } w) Document.SetWidth(added.Id, w);
                if (original.Collapsed) Document.SetCollapsed(added.Id, true);
                if (original.Color is not null || original.BgColor is not null) Document.SetNodeColor(added.Id, original.Color, original.BgColor);
                if (original.Shape is { } shape) Document.SetShape(added.Id, shape);
                map[original.Id] = added.Id;
                created.Add(added.Id);
            }
            foreach (var l in clip.InternalLinks)
                Document.Connect(map[l.FromNode], l.FromOutput, map[l.ToNode], l.ToInput, out _);
            if (keepExternalInputs)
                foreach (var l in clip.ExternalInputLinks.Where(l => Document.Graph.FindNode(l.FromNode) is not null))
                    Document.Connect(l.FromNode, l.FromOutput, map[l.ToNode], l.ToInput, out _);
        });
        Document.EndGesture();
        _selected.Clear();
        _selected.UnionWith(created);
        SelectedLink = null;
        ViewChanged?.Invoke();
    }

    void SetCursor(string cursor)
    {
        if (Cursor == cursor) return;
        Cursor = cursor;
        ViewChanged?.Invoke();
    }
}

/// <summary>What a click on the canvas picks in the App Builder.</summary>
public enum PickTarget { None, Widgets, Nodes }
