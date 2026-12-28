using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>
/// Save 3D Model (ComfyUI's SaveGLB): writes the 3D file as it is to the results as <c>prefix_00001_.ext</c> and shows it in the editor. Measured with
/// ComfyUI (2026-11-13, a .glb from a FILE_3D_GLB input): the bytes are the input's unchanged (no metadata added), the name keeps the "_" before the
/// dot, "%batch_num%" stays as written, and the ui is "3d" (the stored file), "camera_info" [null] and "model_3d_info" []. Earlier SpawnGen workflows
/// used the id Save3DModel and the input name "model". A MESH is written as a .glb with the prompt and the workflow in the asset's extras (2026-12-27).
/// </summary>
[Node("SaveGLB", Category = "3d", DisplayName = "Save 3D Model", IsOutput = true, Aliases = ["Save3DModel"])]
public sealed class SaveGLB
{
    public async Task<UiOutput> ExecuteAsync(
        [Input(Type = "MESH,FILE_3D_GLB,FILE_3D_GLTF,FILE_3D_OBJ,FILE_3D_FBX,FILE_3D_STL,FILE_3D_USDZ,FILE_3D_PLY,FILE_3D_SPLAT,FILE_3D_SPZ,FILE_3D_KSPLAT,FILE_3D_SPLAT_ANY,FILE_3D_POINT_CLOUD_ANY,FILE_3D",
            Aliases = ["model"], Tooltip = "Mesh or 3D file to save")] object mesh,
        IServiceProvider services, string filenamePrefix = "3d/ComfyUI", NodeContext? context = null)
    {
        var file = mesh switch
        {
            Model3D given => given,
            Mesh3D made => new Model3D(MeshFiles.WriteGlb(made, Results.Metadata(context))),
            _ => throw new ArgumentException("Save 3D Model needs a mesh or a 3D file.", nameof(mesh)),
        };
        var saved = await Results.For(services).SaveAsync("output", filenamePrefix, file.Bytes, file.Extension);
        var ui = new UiOutput("3d", new List<object> { saved });
        ui["camera_info"] = new List<object?> { null };
        ui["model_3d_info"] = new List<object>();
        return ui;
    }
}

/// <summary>Preview 3D Model: stores the model file as a temporary result and shows it in the editor's 3D viewer (ui "3d"); nothing is kept.</summary>
[Node("Preview3DModel", Category = "3d", DisplayName = "Preview 3D Model", IsOutput = true)]
public sealed class Preview3DModel
{
    public async Task<UiOutput> ExecuteAsync([Input(Type = "FILE_3D,FILE_3D_GLB,MESH")] object model, IServiceProvider services)
    {
        var file = model as Model3D ?? new Model3D(MeshFiles.WriteGlb(model as Mesh3D ?? throw new ArgumentException("Preview 3D Model needs a mesh or a 3D file.", nameof(model))));
        var saved = await Results.For(services).SaveAsync("temp", "preview", file.Bytes, file.Extension);
        return new UiOutput("3d", new List<object> { saved });
    }
}

/// <summary>
/// Load 3D (Advanced): a 3D file of the input folder, as it is. Measured with ComfyUI (bef11fc, 2026-12-27): the file's bytes and extension unchanged; model_3d_info and camera_info are those of the
/// viewport's saved state, [] and None without one; width and height are passed on; "none" gives no model; a missing file is refused by its name. ComfyUI lists the files of input/3d only. Here all of the input
/// folder's are listed, because SpawnGen stores an upload there and ComfyUI's own templates name files there. The Studio's "Choose the view" button writes the viewport's state.
/// </summary>
[Node("Load3DAdvanced", Category = "3d", DisplayName = "Load 3D (Advanced)", OutputNames = ["model_3d", "model_3d_info", "camera_info", "width", "height"],
    OutputTypes = [null, "LOAD3D_MODEL_INFO", "LOAD3D_CAMERA", null, null], Description = "Loads a 3D file: GLB, GLTF, OBJ, STL and others. To change the model, connect it to Get 3D Components.")]
public sealed class Load3DAdvanced
{
    public static readonly string[] Extensions = [".glb", ".gltf", ".obj", ".stl", ".fbx", ".usdz", ".ply", ".splat", ".spz", ".ksplat"];
    static bool IsModel(string name) => Extensions.Contains(Path.GetExtension(name).ToLowerInvariant());

    public static string[] ModelNames()
    {
        var store = InputFiles.Store; List<string> inFolders = [];
        try { foreach (var f in store.Folders().Where(f => f == "3d" || f.StartsWith("3d/", StringComparison.Ordinal))) inFolders.AddRange(store.Entries(f).Where(e => !e.IsFolder && IsModel(e.Name)).Select(e => $"{f}/{e.Name}")); }
        catch (InvalidOperationException) { }      // the Studio beside a server has names only; the list it shows then comes from the server
        return ["none", .. inFolders.Order(StringComparer.Ordinal), .. store.List(IsModel)];
    }

    public async Task<(Model3D? Model, object? Info, object? Camera, long Width, long Height)> ExecuteAsync(
        [Input(OptionsProvider = nameof(ModelNames), Upload = "file")] string model_file, [Input(Type = "LOAD_3D", Json = "{}")] object? viewport_state = null,
        [Input(Min = 1, Max = 4096, Tooltip = "Render width of the viewport in pixels.")] long width = 1024, [Input(Min = 1, Max = 4096, Tooltip = "Render height of the viewport in pixels.")] long height = 1024)
    {
        Model3D? model = null;
        if (model_file is not ("none" or ""))
        {
            var (name, _) = InputFiles.Annotated(model_file); if (!IsModel(name) || !InputFiles.Store.Exists(name)) throw new FileNotFoundException($"Invalid 3D model file: {model_file}");
            model = new Model3D(await InputFiles.Store.ReadAsync(name), Path.GetExtension(name).TrimStart('.').ToLowerInvariant());
        }
        return (model, View3D.Saved(viewport_state, "model_3d_info") ?? new ArrayValue(), View3D.Saved(viewport_state, "camera_info"), width, height);
    }
}

/// <summary>What the 3D nodes with a viewport share.</summary>
public static class View3D
{
    /// <summary>A part of a viewport's saved state (a value, or its text), null without it.</summary>
    public static object? Saved(object? state, string name) { if (state is string text) state = JsonLiteral.TryParse(text, out var parsed) ? parsed : null; return state is DictValue d && d.TryGetValue(name, out var v) ? v : null; }

    internal static async Task<(UiOutput Ui, Model3D Model, object Info, object? Camera, long Width, long Height)> ShowAsync(Model3D model, object? state, object? info, object? camera, long width, long height, Func<Task<ResultFile>> save)
    {
        // a connected camera or placement comes before the one chosen in the node (measured)
        camera ??= Saved(state, "camera_info"); info ??= Saved(state, "model_3d_info") ?? new ArrayValue(); var ui = new UiOutput("3d", new List<object> { await save() }); ui["camera_info"] = new List<object?> { camera }; ui["model_3d_info"] = info is IEnumerable<object?> list ? list.ToList() : new List<object?> { info }; return (ui, model, info, camera, width, height);
    }
}

/// <summary>Preview 3D (Advanced): shows a model and passes it on with the view chosen in the node. Measured with ComfyUI (bef11fc, 2026-12-28; Fixtures/mesh3d/adv.py).</summary>
[Node("Preview3DAdvanced", Category = "3d", DisplayName = "Preview 3D (Advanced)", IsOutput = true, OutputNames = ["model_3d", "model_3d_info", "camera_info", "width", "height"], OutputTypes = [null, "LOAD3D_MODEL_INFO", "LOAD3D_CAMERA", null, null], Description = "Shows a 3D model. Choose the view in the node and connect camera_info to Render Mesh to get a picture from there.")]
public sealed class Preview3DAdvanced
{
    public Task<(UiOutput Ui, Model3D Model, object Info, object? Camera, long Width, long Height)> ExecuteAsync([Input(Type = "FILE_3D_GLB,FILE_3D_GLTF,FILE_3D_FBX,FILE_3D_OBJ,FILE_3D_STL,FILE_3D_USDZ,FILE_3D")] Model3D model_3d, IServiceProvider services, [Input(Type = "LOAD_3D", Json = "{}")] object? viewport_state = null, [Input(Min = 1, Max = 4096, Tooltip = "Width of the picture the view is for.")] long width = 1024, [Input(Min = 1, Max = 4096, Tooltip = "Height of the picture the view is for.")] long height = 1024,
        [Input(Type = "LOAD3D_MODEL_INFO")] object? model_3d_info = null, [Input(Type = "LOAD3D_CAMERA", Tooltip = "Comes before the view chosen in the node.")] object? camera_info = null) => View3D.ShowAsync(model_3d, viewport_state, model_3d_info, camera_info, width, height, () => Results.For(services).SaveAsync("temp", "preview3d_advanced", model_3d.Bytes, model_3d.Extension));
}

/// <summary>Save 3D (Advanced): as <see cref="Preview3DAdvanced"/>, and keeps the file (prefix_00001.glb, without the "_" of Save 3D Model).</summary>
[Node("Save3DAdvanced", Category = "3d", DisplayName = "Save 3D (Advanced)", IsOutput = true, OutputNames = ["model_3d", "model_3d_info", "camera_info", "width", "height"], OutputTypes = [null, "LOAD3D_MODEL_INFO", "LOAD3D_CAMERA", null, null], Description = "Saves a 3D model and passes it on with the view chosen in the node.")]
public sealed class Save3DAdvanced
{
    public Task<(UiOutput Ui, Model3D Model, object Info, object? Camera, long Width, long Height)> ExecuteAsync([Input(Type = "FILE_3D_GLB,FILE_3D_GLTF,FILE_3D_FBX,FILE_3D_OBJ,FILE_3D_STL,FILE_3D_USDZ,FILE_3D")] Model3D model_3d, IServiceProvider services, string filename_prefix = "3d/ComfyUI", [Input(Type = "LOAD_3D", Json = "{}")] object? viewport_state = null, [Input(Min = 1, Max = 4096, Tooltip = "Width of the picture the view is for.")] long width = 1024, [Input(Min = 1, Max = 4096, Tooltip = "Height of the picture the view is for.")] long height = 1024,
        [Input(Type = "LOAD3D_MODEL_INFO")] object? model_3d_info = null, [Input(Type = "LOAD3D_CAMERA", Tooltip = "Comes before the view chosen in the node.")] object? camera_info = null) => View3D.ShowAsync(model_3d, viewport_state, model_3d_info, camera_info, width, height, () => Results.For(services).SaveAsync("output", filename_prefix, model_3d.Bytes, model_3d.Extension, trailingUnderscore: false));
}
