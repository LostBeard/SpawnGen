namespace SpawnGen.Server;

/// <summary>Where the server keeps models, inputs and results. Defaults live under <c>%LOCALAPPDATA%\SpawnGen</c>; each can be set in configuration (<c>SpawnGen:ModelsPath</c> ...) or the environment (<c>SpawnGen__ModelsPath</c>).</summary>
public sealed class ServerOptions
{
    static string Home => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "SpawnGen");

    /// <summary>A folder with one sub-folder per checkpoint name (<c>sd_turbo/unet/model.onnx</c>).</summary>
    public string ModelsPath { get; set; } = Path.Combine(Home, "models");
    /// <summary>
    /// GPU memory the loaded models may keep, in GB (<c>SpawnGen:ModelMemoryGb</c>). 0 (the default) = the device's own figure where it
    /// reports its free memory (CUDA, AMD OpenCL): models of every workflow stay loaded while they fit and the one used longest ago is
    /// dropped when the next needs the room; on a device that reports nothing, nothing is dropped until a number is set here.
    /// </summary>
    public double ModelMemoryGb { get; set; }

    /// <summary>Where the measured sizes of loaded models are kept between runs of the server (next to the models folder).</summary>
    public string ModelSizesFile => Path.Combine(Path.GetDirectoryName(Path.GetFullPath(ModelsPath)) ?? ".", "model-sizes.json");
    public string OutputPath { get; set; } = Path.Combine(Home, "output");
    public string InputPath { get; set; } = Path.Combine(Home, "input");
    public string TempPath { get; set; } = Path.Combine(Home, "temp");
    /// <summary>The user's files: saved workflows and apps (<c>default/workflows</c>) and settings, as in ComfyUI's user folder.</summary>
    public string UserPath { get; set; } = Path.Combine(Home, "user");
    /// <summary>Folder of custom node assemblies (.dll with classes marked [Node]), loaded when the server starts. See docs/CUSTOM_NODES.md.</summary>
    public string CustomNodesPath { get; set; } = Path.Combine(Home, "custom_nodes");
    /// <summary>Where ComfyUI's workflow templates are kept once fetched (served at /templates, see <see cref="Templates"/>).</summary>
    public string TemplatesPath { get; set; } = Path.Combine(Home, "templates");
    /// <summary>Where the templates are fetched from (Comfy-Org's MIT repository, at the commit the Studio's template-needs.json was read from); empty serves only what <see cref="TemplatesPath"/> holds.</summary>
    public string TemplatesSource { get; set; } = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/2fbb6d071de37a5f61e9910f7295e72eeb0f9e66/templates";

    /// <summary>
    /// A hive membership folder (SpawnGen.Hive.HiveIdentity): when set, the server joins that hive as a GPU peer and runs other members' slices
    /// in turn with its own prompts. Not enrolled yet: the server logs its device key to enrol and runs as usual.
    /// </summary>
    public string? HiveFolder { get; set; }

    /// <summary>
    /// The hive OWNER's folder (root key, latest registry: SpawnGen.Hive.HiveOwner), when this server is the owner device: it can then pair new
    /// devices through /hive/pair (the Studio's "Add a device").
    /// </summary>
    public string? HiveOwnerFolder { get; set; }

    /// <summary>What the custom node loader found at start-up (set by the server, reported by /system_stats).</summary>
    public IReadOnlyList<CustomNodes.Loaded> LoadedCustomNodes { get; set; } = [];

    public static ServerOptions From(IConfiguration configuration)
    {
        var o = new ServerOptions();
        configuration.GetSection("SpawnGen").Bind(o);
        return o;
    }
}
