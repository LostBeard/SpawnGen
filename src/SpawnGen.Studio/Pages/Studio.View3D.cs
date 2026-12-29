using SpawnGen.Editor;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Studio.Pages;

// "Choose the view" of Load / Preview / Save 3D (Advanced): the 3D viewer over the page, with a frame of the picture's shape; "Use this view" writes the camera to the node's viewport_state, as ComfyUI's viewport does.
public partial class Studio
{
    async Task ChooseViewAsync(EditorNode node, string widget)
    {
        // Load 3D: the chosen file; the others: the model of their last run
        string? url = null, name = null; if (node.Widgets.GetValueOrDefault("model_file") is string file && file is not ("" or "none")) { int slash = file.LastIndexOf('/'); name = file[(slash + 1)..]; url = await _engine!.ViewUrlAsync(name, slash > 0 ? file[..slash] : "", "input") is { Length: > 0 } stored ? stored : null; } else if (node.ResultModels?.FirstOrDefault() is { Length: > 0 } made) { url = made; name = _fileNames.GetValueOrDefault(made) ?? "model.glb"; }
        if (url is null) { ShowMessage(node.Widgets.ContainsKey("model_file") ? "Choose a 3D file first." : "Run the workflow once, then choose the view."); return; }
        try
        {
            var kind = Path.GetExtension(name)!.TrimStart('.').ToLowerInvariant(); if (kind != "glb")
            {
                if (kind is not ("gltf" or "obj" or "stl")) { ShowMessage($"The viewer cannot show .{kind} files. Create Camera Info sets a camera by numbers."); return; }
                using var response = await JS.Fetch(url); using var buffer = await response.ArrayBuffer(); url = "data:model/gltf-binary;base64," + Convert.ToBase64String(MeshFiles.WriteGlb(MeshFiles.Read(buffer.ReadBytes(), kind)));
            }
            var state = node.Widgets.GetValueOrDefault(widget); if (state is string text) state = JsonLiteral.TryParse(text, out var parsed) ? parsed : null; double Size(string of) => node.Widgets.GetValueOrDefault(of) is IConvertible v and not string && Convert.ToDouble(v) is > 0 and var n ? n : 1024;
            var chosen = await JS.CallAsync<string, string, string, string?>("spawngenChooseView3D", url, "Choose the view", JsonLiteral.ToJson(new DictValue { ["camera"] = SpawnGen.Nodes.Core.View3D.Saved(state, "camera_info"), ["aspect"] = Size("width") / Size("height") })); if (chosen is null || _doc.Graph.FindNode(node.Id) is null || !JsonLiteral.TryParse(chosen, out var view)) return;
            var value = state as DictValue ?? []; var next = new DictValue(); foreach (var (k, v) in value) if (k != "camera_info") next[k] = v; if (view is DictValue) next["camera_info"] = view; _doc.SetWidget(node.Id, widget, next); _doc.EndGesture(); _view.Invalidate(); ShowMessage(view is DictValue ? "The view is saved in the node." : "The view is automatic again.");
        }
        catch (Exception e) { ShowMessage("The model could not be shown: " + e.Message); }
        finally { _studio?.Focus(); }      // the keyboard belongs to the graph again
    }
}
