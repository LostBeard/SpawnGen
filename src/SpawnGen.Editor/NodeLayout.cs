using SpawnGen.Engine.Nodes;

namespace SpawnGen.Editor;

public enum SlotKind { Input, Output }

/// <summary>A connection point on a node: where links attach, and what it carries.</summary>
/// <param name="IsList">An output that sends a list on item by item (ComfyUI's OUTPUT_IS_LIST), drawn as a grid.</param>
public sealed record SlotGeometry(SlotKind Kind, string Name, int Index, SocketType Type, Point Position, bool IsWidgetInput, bool IsConnected, bool IsList = false)
{
    /// <summary>The text shown at the slot (the input's label, or its name).</summary>
    public string? Label { get; init; }
}

/// <summary>One widget row (a number, text box, combo or toggle) inside a node body.</summary>
public sealed record WidgetRow(string Name, WidgetSpec Spec, Rect Bounds)
{
    /// <summary>A CURVE widget: a plot the pointer edits (<see cref="CurveWidget"/>), not a one-line value.</summary>
    public bool IsCurve { get; init; }

    /// <summary>Crop Image's crop region (a BOUNDING_BOX widget): the input picture with the rectangle, the ratio and the fields (<see cref="CropWidget"/>).</summary>
    public bool IsCrop { get; init; }
    /// <summary>Create Layered Image's composition: a button that opens the compositor editor (<see cref="CompositorEditor"/>).</summary>
    public bool IsCompositor { get; init; }
    /// <summary>A 3D node's viewport (LOAD_3D): a button that opens the viewer to choose the camera.</summary>
    public bool IsView3D { get; init; }
    public const string View3DType = "LOAD_3D", View3DLabel = "Choose the view";

    /// <summary>A BOUNDING_BOXES widget: the canvas the boxes are drawn on (<see cref="BoxesWidget"/>), with its toolbar and the selected box's panel.</summary>
    public bool IsBoxes { get; init; }

    /// <summary>Painter's PAINTER widget: the painting canvas and its rows (<see cref="PainterWidget"/>).</summary>
    public bool IsPainter { get; init; }

    /// <summary>The upload button under a file combo (<see cref="UploadWidget"/>): pressing it picks a file for <see cref="UploadFor"/>.</summary>
    public bool IsUpload => Name == UploadWidget.Name && UploadFor is not null;

    /// <summary>For the upload button: the combo input it uploads into (<c>image</c> on Load Image).</summary>
    public string? UploadFor { get; init; }

    /// <summary>
    /// What the row shows: a dynamic combo option's input shows its own part (<c>bit_depth</c> for <c>format.bit_depth</c>), as ComfyUI's frontend
    /// labels it (measured 2026-11-13: Save Image (Advanced) and Save Video); any other widget its name.
    /// </summary>
    public string Label { get; init; } = Name;
}

/// <summary>Everything the renderer and hit tester need to know about where one node's parts are, in world units.</summary>
public sealed class NodeGeometry
{
    public required int NodeId { get; init; }
    public required string Title { get; init; }
    public required Rect Bounds { get; init; }
    public required Rect TitleBar { get; init; }
    public required bool Collapsed { get; init; }
    public required IReadOnlyList<SlotGeometry> Inputs { get; init; }
    public required IReadOnlyList<SlotGeometry> Outputs { get; init; }
    public required IReadOnlyList<WidgetRow> Widgets { get; init; }
    /// <summary>Where the result image is drawn, when the node has one.</summary>
    public Rect? PreviewArea { get; init; }
    /// <summary>Where the node's result text is drawn (null when it has none); <see cref="TextLines"/> is how many lines fit.</summary>
    public Rect? TextArea { get; init; }
    /// <summary>The result text broken into the lines drawn in <see cref="TextArea"/> (at most <see cref="NodeLayout.MaxTextLines"/>; the last ends in "..." when there was more).</summary>
    public IReadOnlyList<string> TextLines { get; init; } = [];
    /// <summary>The bottom-right grab area for resizing the width.</summary>
    public required Rect ResizeHandle { get; init; }

    public SlotGeometry? Input(string name) => Inputs.FirstOrDefault(s => s.Name == name);
}

/// <summary>Sizes and places the parts of nodes. The metrics are world units; the renderer scales them with the viewport.</summary>
public static class NodeLayout
{
    public const double TitleHeight = 30;
    public const double SlotRowHeight = 22;
    public const double WidgetRowHeight = 26;
    public const double MultilineWidgetHeight = 92;
    public const double Padding = 10;
    public const double BottomPadding = 8;
    public const double MinWidth = 190;
    public const double ResizeSize = 14;
    public const double MaxPreviewHeight = 520;
    public const int MaxTextLines = 16;
    public const double TextLineHeight = 16;
    /// <summary>Average glyph width used to size nodes before the real text is measured; the UI may pass a better measure.</summary>
    public const double EstimatedCharWidth = 7.2;

    /// <summary>
    /// Computes the geometry of <paramref name="node"/>. Socket inputs and any widget input that currently has a link get a slot row on the left,
    /// outputs on the right; the remaining widgets stack below. A widget input without a link still has a drop target at the left edge of its row.
    /// </summary>
    public static NodeGeometry Compute(EditorNode node, NodeSchema schema, EditorGraph graph, Func<string, double>? measureText = null)
    {
        measureText ??= s => s.Length * EstimatedCharWidth;
        var title = node.Title ?? schema.DisplayName;
        double titleWidth = measureText(title) + 2 * Padding + 20;

        if (node.Collapsed)
        {
            var pill = new Rect(node.X, node.Y, Math.Max(titleWidth, 90), TitleHeight);
            var left = new Point(pill.X, pill.Center.Y);
            var right = new Point(pill.Right, pill.Center.Y);
            return new NodeGeometry
            {
                NodeId = node.Id, Title = title, Bounds = pill, TitleBar = pill, Collapsed = true, ResizeHandle = new Rect(pill.Right, pill.Bottom, 0, 0),
                // A collapsed node keeps all its links: they attach to the ends of the pill.
                Inputs = VisibleInputs(schema, node, graph).Where(i => IsSlotRow(i, node, graph) || graph.LinkInto(node.Id, i.Name) is not null)
                    .Select((i, n) => new SlotGeometry(SlotKind.Input, i.Name, n, i.Type, left, i.Widget is not null, graph.LinkInto(node.Id, i.Name) is not null)).ToList(),
                Outputs = schema.Outputs.Select((o, n) => new SlotGeometry(SlotKind.Output, o.Name, n, o.Type, right, false, graph.LinksFrom(node.Id, n).Any())).ToList(),
                Widgets = [],
            };
        }

        if (schema.Id == "Reroute") return ComputeReroute(node, schema, graph);

        var visible = VisibleInputs(schema, node, graph).ToList();
        var slotInputs = visible.Where(i => IsSlotRow(i, node, graph)).ToList();
        // Compare Images' IMAGECOMPARE widget is the picture itself (drawn as the preview with its split), not a row.
        // Create Bounding Boxes' optional BOUNDING_BOXES input (last_incoming) is the canvas's internal state: ComfyUI's editor does not show it.
        // Painter's bg_color is the Background row inside its PAINTER widget (ComfyUI shows no separate row for it).
        bool painter = schema.Inputs.Any(i => i.Widget?.WidgetType == PainterWidget.TypeName);
        var widgetInputs = visible.Where(i => i.Widget is not null && !IsSlotRow(i, node, graph) && i.Type.Name != "IMAGECOMPARE" && !i.Widget!.Hidden
            && !(i.Type.Name == BoxesWidget.TypeName && i.Optional) && !(painter && i.Name == PainterWidget.BackgroundInput)).ToList();
        int slotRows = Math.Max(slotInputs.Count, schema.Outputs.Count);

        double width = node.Width ?? Math.Max(MinWidth, Math.Max(titleWidth,
            slotInputs.Select(i => measureText(i.Label ?? Label(i.Name))).DefaultIfEmpty(0).Max() + schema.Outputs.Select(o => measureText(o.Name)).DefaultIfEmpty(0).Max() + 3 * Padding + 16));
        width = Math.Max(width, 90);
        // A box canvas needs room to draw on (ComfyUI's node opens 420 wide).
        if (node.Width is null && widgetInputs.Any(i => i.Type.Name == BoxesWidget.TypeName)) width = Math.Max(width, 380);
        // Painter opens 450 wide in ComfyUI (its canvas 426 across).
        if (node.Width is null && painter) width = Math.Max(width, 450);

        double slotsTop = node.Y + TitleHeight;
        var inputs = new List<SlotGeometry>();
        for (int i = 0; i < slotInputs.Count; i++)
        {
            var spec = slotInputs[i];
            inputs.Add(new SlotGeometry(SlotKind.Input, spec.Name, i, spec.Type,
                new Point(node.X, slotsTop + i * SlotRowHeight + SlotRowHeight / 2), spec.Widget is not null, graph.LinkInto(node.Id, spec.Name) is not null) { Label = spec.Label });
        }
        var outputs = new List<SlotGeometry>();
        for (int i = 0; i < schema.Outputs.Count; i++)
        {
            var spec = schema.Outputs[i];
            outputs.Add(new SlotGeometry(SlotKind.Output, spec.Name, i, spec.Type,
                new Point(node.X + width, slotsTop + i * SlotRowHeight + SlotRowHeight / 2), false, graph.LinksFrom(node.Id, i).Any(), spec.IsList));
        }

        double y = slotsTop + slotRows * SlotRowHeight + (slotRows > 0 ? 4 : 0);
        var widgets = new List<WidgetRow>();
        foreach (var spec in widgetInputs)
        {
            bool curve = spec.Type.Name == CurveWidget.TypeName, boxes = spec.Type.Name == BoxesWidget.TypeName,
                crop = spec.Type.Name == CropWidget.TypeName && spec.Widget!.Kind == WidgetKind.Json, compositor = spec.Type.Name == CompositorEditor.TypeName, view3d = spec.Type.Name == WidgetRow.View3DType,
                painterRow = spec.Widget!.WidgetType == PainterWidget.TypeName;
            var (canvasW, canvasH) = boxes ? BoxesWidget.CanvasSize(node.Widgets) : (1, 1);
            double h = curve ? Math.Clamp((width - 2 * Padding) * 0.8, 120, 320)
                : boxes ? BoxesWidget.RowHeight(width - 2 * Padding, canvasW, canvasH) + 4
                : crop ? CropWidget.Height(width - 2 * Padding) + 4
                : painterRow ? PainterWidget.Height(width - 2 * Padding, node.PainterBrush.Tool, graph.LinkInto(node.Id, "image") is not null) + 4
                : spec.Widget!.Multiline ? MultilineWidgetHeight : WidgetRowHeight;
            var bounds = new Rect(node.X + Padding, y, width - 2 * Padding, h - 4);
            widgets.Add(new WidgetRow(spec.Name, spec.Widget!, bounds) { IsCurve = curve, IsBoxes = boxes, IsCrop = crop, IsCompositor = compositor, IsView3D = view3d, IsPainter = painterRow, Label = compositor ? CompositorEditor.OpenLabel : view3d ? WidgetRow.View3DLabel : spec.Label ?? (spec.DynamicParent is null ? spec.Name : Label(spec.Name)) });
            // The drop target for linking a value into this widget: the left edge of its row.
            inputs.Add(new SlotGeometry(SlotKind.Input, spec.Name, inputs.Count, spec.Type, new Point(node.X, bounds.Center.Y), true, false));
            y += h;
            if (ControlAfterGenerate.HasControl(spec))
            {
                // ComfyUI's "control after generate" combo sits right under the seed. It is not an input: no slot, no link.
                widgets.Add(new WidgetRow(ControlAfterGenerate.Name, ControlAfterGenerate.Spec, new Rect(node.X + Padding, y, width - 2 * Padding, WidgetRowHeight - 4)));
                y += WidgetRowHeight;
            }
        }
        // ComfyUI's "choose file to upload" button is the node's last widget row, after every input widget (Load Image (as Mask): image, channel,
        // then the button; measured on ComfyUI frontend 1.61.3).
        if (widgetInputs.FirstOrDefault(UploadWidget.HasUpload) is { } uploadInto)
        {
            widgets.Add(new WidgetRow(UploadWidget.Name, UploadWidget.Spec, new Rect(node.X + Padding, y, width - 2 * Padding, WidgetRowHeight - 4))
                { UploadFor = uploadInto.Name, Label = UploadWidget.Label });
            y += WidgetRowHeight;
        }

        // The result picture, under the widgets: as wide as the node, as tall as its aspect ratio asks (until it has loaded it is assumed square).
        Rect? preview = null;
        if (node.Previews.Count > 0)
        {
            var first = node.Previews[0];
            double pw = Math.Max(40, width - 2 * Padding);
            double aspect = first.Width > 0 && first.Height > 0 ? first.Height / first.Width : 1;
            double ph = Math.Clamp(pw * aspect, 40, MaxPreviewHeight);
            preview = new Rect(node.X + Padding, y + 2, pw, ph);
            y += ph + 8;
        }

        Rect? text = null;
        List<string> textLines = [];
        if (!string.IsNullOrEmpty(node.ResultText))
        {
            textLines = TextWrap.Wrap(node.ResultText, Math.Max(40, width - 2 * Padding) - 16, measureText);
            if (textLines.Count > MaxTextLines) { textLines = textLines.Take(MaxTextLines).ToList(); textLines[^1] += " ..."; }
            double th = textLines.Count * TextLineHeight + 12;
            text = new Rect(node.X + Padding, y + 2, Math.Max(40, width - 2 * Padding), th);
            y += th + 8;
        }

        double height = (y - node.Y) + BottomPadding;
        var boundsAll = new Rect(node.X, node.Y, width, height);
        return new NodeGeometry
        {
            NodeId = node.Id, Title = title, Bounds = boundsAll, TitleBar = new Rect(node.X, node.Y, width, TitleHeight), Collapsed = false,
            Inputs = inputs, Outputs = outputs, Widgets = widgets, PreviewArea = preview, TextArea = text, TextLines = textLines,
            ResizeHandle = new Rect(boundsAll.Right - ResizeSize, boundsAll.Bottom - ResizeSize, ResizeSize, ResizeSize),
        };
    }

    public const double RerouteWidth = 75, RerouteHeight = 26;

    /// <summary>A reroute is just its two dots in a small body: no title, no widgets.</summary>
    static NodeGeometry ComputeReroute(EditorNode node, NodeSchema schema, EditorGraph graph)
    {
        var bounds = new Rect(node.X, node.Y, RerouteWidth, RerouteHeight);
        var input = schema.Inputs[0];
        var output = schema.Outputs[0];
        return new NodeGeometry
        {
            NodeId = node.Id, Title = "", Bounds = bounds, TitleBar = new Rect(node.X, node.Y, RerouteWidth, 0), Collapsed = false,
            Inputs = [new SlotGeometry(SlotKind.Input, input.Name, 0, input.Type, new Point(bounds.X, bounds.Center.Y), false, graph.LinkInto(node.Id, input.Name) is not null)],
            Outputs = [new SlotGeometry(SlotKind.Output, output.Name, 0, output.Type, new Point(bounds.Right, bounds.Center.Y), false, graph.LinksFrom(node.Id, 0).Any())],
            Widgets = [], ResizeHandle = new Rect(bounds.Right, bounds.Bottom, 0, 0),
        };
    }

    /// <summary>A socket input, or a widget input that is fed by a link right now (its value is shown by the link, not by a widget).</summary>
    /// <summary>
    /// The inputs the node shows. An Autogrow group (ComfyUI's growing row of sockets, <c>images.image0</c>, <c>images.image1</c>, ...) shows its
    /// minimum, every member up to the last connected one, and one free member after it, as ComfyUI's frontend does.
    /// </summary>
    public static IEnumerable<InputSpec> VisibleInputs(NodeSchema schema, EditorNode node, EditorGraph graph)
    {
        var shown = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var group in schema.Inputs.Where(i => i.Group is not null).GroupBy(i => i.Group!))
        {
            var members = group.ToList();
            int last = members.FindLastIndex(m => graph.LinkInto(node.Id, m.Name) is not null);
            shown[group.Key] = Math.Min(members.Count, Math.Max(members[0].GroupMin, last + 2));
        }
        var seen = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var input in OrderedInputs(schema, node.Widgets))
        {
            if (input.Group is { } g)
            {
                int index = seen[g] = seen.GetValueOrDefault(g) + 1;
                if (index > shown[g]) continue;
            }
            yield return input;
        }
    }

    /// <summary>
    /// The node's inputs in ComfyUI's order: a dynamic combo is followed by the inputs of its chosen option, in the order that option declares them;
    /// the other options' inputs are left out (ComfyUI shows, saves and sends only the chosen one's). The choice is read when the combo is reached,
    /// so a reader that sets the combo's value while walking (opening a workflow) gets the right option's inputs next.
    /// </summary>
    public static IEnumerable<InputSpec> OrderedInputs(NodeSchema schema, IReadOnlyDictionary<string, object?> widgets)
    {
        if (schema.Id == CustomComboWidgets.NodeType && schema.FindInput(CustomComboWidgets.Choice) is not null)
        {
            foreach (var input in CustomComboWidgets.Inputs(schema, widgets)) yield return input;
            yield break;
        }
        foreach (var input in schema.Inputs)
        {
            if (input.DynamicParent is not null) continue;
            foreach (var shown in WithChosen(schema, input, widgets)) yield return shown;
        }
    }

    /// <summary>An input, then (for a dynamic combo) the inputs its chosen option brings, each followed by its own (nested combos, depth first).</summary>
    static IEnumerable<InputSpec> WithChosen(NodeSchema schema, InputSpec input, IReadOnlyDictionary<string, object?> widgets)
    {
        yield return input;
        if (input.Widget is null || !schema.Inputs.Any(i => i.DynamicParent == input.Name)) yield break;
        var chosen = widgets.GetValueOrDefault(input.Name) as string ?? input.Widget.Default as string;
        if (chosen is null) yield break;
        IEnumerable<InputSpec?> nested = schema.DynamicCombos.TryGetValue(input.Name, out var options)
            ? options.TryGetValue(chosen, out var names) ? names.Select(schema.FindInput) : []
            : schema.Inputs.Where(i => i.DynamicParent == input.Name && i.DynamicOptions.Contains(chosen)); // a remote schema: schema order
        foreach (var n in nested)
            if (n is not null)
                foreach (var shown in WithChosen(schema, n.ForOption(chosen), widgets)) yield return shown;
    }

    /// <summary>The name a slot shows: a member of a group or of a dynamic combo shows its own part (<c>image0</c> for <c>images.image0</c>).</summary>
    public static string Label(string inputName) => inputName.LastIndexOf('.') is var dot and >= 0 ? inputName[(dot + 1)..] : inputName;

    static bool IsSlotRow(InputSpec input, EditorNode node, EditorGraph graph) =>
        input.Widget is null || graph.LinkInto(node.Id, input.Name) is not null;
}
