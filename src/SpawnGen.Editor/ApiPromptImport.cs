using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;

namespace SpawnGen.Editor;

/// <summary>
/// Opens a ComfyUI API-format prompt (what ComfyUI embeds in generated pictures, and what "Save (API format)" writes) as an editable workflow.
/// An API prompt has no positions, so the nodes are laid out left to right by how far they are from the loaders.
/// </summary>
public static class ApiPromptImport
{
    const double ColumnWidth = 430;
    const double RowGap = 36;
    const double Margin = 40;

    /// <summary>Replaces the document's graph. Returns warnings (unknown node types, links to missing nodes). Clears undo history.</summary>
    public static IReadOnlyList<string> Load(string apiJson, EditorDocument doc)
    {
        var prompt = PromptJson.Parse(apiJson);
        var warnings = new List<string>();

        // Node ids: ComfyUI uses numbers as strings; anything else gets a fresh number.
        var ids = new Dictionary<string, int>();
        int next = prompt.Nodes.Keys.Select(k => int.TryParse(k, out var n) ? n : 0).DefaultIfEmpty(0).Max() + 1;
        foreach (var key in prompt.Nodes.Keys) ids[key] = int.TryParse(key, out var n) && !ids.ContainsValue(n) ? n : next++;

        // Longest distance from a node with no inputs: that is its column.
        var depth = new Dictionary<string, int>();
        int Depth(string key, HashSet<string>? visiting = null)
        {
            if (depth.TryGetValue(key, out var d)) return d;
            visiting ??= [];
            if (!visiting.Add(key)) return 0; // a cycle cannot be laid out; the validator rejects it at run time
            d = 0;
            foreach (var input in prompt.Nodes[key].Inputs.Values)
                if (input.IsLink && prompt.Nodes.ContainsKey(input.NodeId!)) d = Math.Max(d, Depth(input.NodeId!, visiting) + 1);
            return depth[key] = d;
        }
        foreach (var key in prompt.Nodes.Keys) Depth(key);

        doc.Reset(graph =>
        {
            foreach (var (key, node) in prompt.Nodes)
            {
                var classType = doc.Registry.CanonicalId(node.ClassType);
                var editor = new EditorNode { Id = ids[key], ClassType = classType, Title = node.Title };
                if (doc.Registry.GetSchema(classType) is { } schema)
                {
                    // in ComfyUI's order, so a dynamic combo's chosen option gives its own inputs next, with that option's choices and default
                    // (2026-12-07: Save Audio (Advanced) opened as opus with no quality took mp3's 'V0', which opus does not offer, so the
                    // node was left out of the run)
                    // (lazily: each value is set before the walk reaches the inputs that depend on it)
                    foreach (var input in NodeLayout.OrderedInputs(schema, editor.Widgets))
                    {
                        if (input.Widget is null) continue;
                        // The value under the input's name, or under an earlier name of it.
                        var v = input.Aliases.Prepend(input.Name).Select(n => node.Inputs.GetValueOrDefault(n)).FirstOrDefault(p => p.IsLink || p.Literal is not null);
                        editor.Widgets[input.Name] = !v.IsLink && v.Literal is not null ? Coerce(input.Widget, v.Literal) : input.Widget.Default;
                    }
                }
                else warnings.Add($"Node {key}: type '{node.ClassType}' is not installed; it is kept as a placeholder.");
                graph.AddNodeRaw(editor);
            }

            foreach (var (key, node) in prompt.Nodes)
                foreach (var (name, input) in node.Inputs.Where(i => i.Value.IsLink))
                {
                    if (!ids.TryGetValue(input.NodeId!, out var from)) { warnings.Add($"Node {key} input '{name}' points at missing node {input.NodeId}."); continue; }
                    var toInput = doc.Registry.GetSchema(doc.Registry.CanonicalId(node.ClassType))?.CanonicalInput(name) ?? name;
                    graph.AddLinkRaw(new EditorLink { Id = graph.NextLinkId, FromNode = from, FromOutput = input.OutputIndex, ToNode = ids[key], ToInput = toInput });
                }
        });

        // Lay out by column, top to bottom within a column, using the real node sizes.
        var hits = new HitTester(doc);
        var rowTop = new Dictionary<int, double>();
        foreach (var key in prompt.Nodes.Keys.OrderBy(k => depth[k]).ThenBy(k => ids[k]))
        {
            var node = doc.Graph.GetNode(ids[key]);
            int column = depth[key];
            node.X = Margin + column * ColumnWidth;
            node.Y = Margin + rowTop.GetValueOrDefault(column);
            rowTop[column] = rowTop.GetValueOrDefault(column) + LaidOutHeight(doc, hits, node) + RowGap;
        }
        doc.ClearHistory();
        return warnings;
    }

    /// <summary>
    /// The node's height with the picture it will show, measured as NodeLayout assumes a picture before it loads (square): a node with a picture
    /// upload combo (Load Image ...) gets its chosen picture once the page has drawn it, and an output node taking an IMAGE (Save Image,
    /// Preview Image, Save Animated WEBP ...) gets its result picture after a run. Without the room either grew over the node below it (live
    /// site, 2026-11-20: the Upscale example's Load Image over Load Upscale Model; Remove the background's first Save Image under the second).
    /// </summary>
    static double LaidOutHeight(EditorDocument doc, HitTester hits, EditorNode node)
    {
        if (node.Previews.Count > 0 || doc.Registry.GetSchema(node.ClassType) is not { } schema || !ShowsPicture(doc, node, schema))
            return hits.Geometry(node).Bounds.Height;
        node.Previews = [new NodePreview("")];
        try { return hits.Geometry(node).Bounds.Height; }
        finally { node.Previews = []; }
    }

    static bool ShowsPicture(EditorDocument doc, EditorNode node, NodeSchema schema) =>
        (schema.IsOutputNode && schema.Inputs.Any(i => i.Type.Name == "IMAGE"))
        || (UploadWidget.ComboFor(schema) is { Widget.Upload: "image" } input
            && doc.Graph.LinkInto(node.Id, input.Name) is null
            && !string.IsNullOrEmpty(node.Widgets.GetValueOrDefault(input.Name) as string));

    /// <summary>True when the JSON is an API-format prompt (an object of nodes, each with a <c>class_type</c>) rather than a workflow.</summary>
    public static bool Looks(string json)
    {
        try
        {
            using var doc = System.Text.Json.JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != System.Text.Json.JsonValueKind.Object || doc.RootElement.TryGetProperty("nodes", out _)) return false;
            foreach (var p in doc.RootElement.EnumerateObject())
                return p.Value.ValueKind == System.Text.Json.JsonValueKind.Object && p.Value.TryGetProperty("class_type", out _);
            return false;
        }
        catch (System.Text.Json.JsonException) { return false; }
    }

    static object? Coerce(WidgetSpec spec, object literal) => spec.Kind switch
    {
        WidgetKind.Int when literal is double d => (long)Math.Round(d),
        WidgetKind.Float when literal is long l => (double)l,
        // The editor keeps combo options as text; ComfyUI sends some as numbers (Create Video's bit_depth 8).
        WidgetKind.Combo when literal is long or double => Convert.ToString(literal, System.Globalization.CultureInfo.InvariantCulture),
        _ => literal,
    };
}
