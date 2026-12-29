using System.Text.Json.Nodes;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnGen.Studio.Run;

/// <summary>The result of asking an engine to run a prompt: queued, or refused with a message and per-node reasons.</summary>
public sealed record QueueResult(bool Queued, string? PromptId, string? Message, IReadOnlyDictionary<int, string> NodeErrors);

/// <summary>
/// Where graphs run: this browser (WebGPU) or a SpawnGen server (CUDA/OpenCL on the desktop). The Studio drives both the same way and gets the same
/// events (ComfyUI's: execution_start, executing, progress, executed, execution_success ...).
/// </summary>
public interface IEngineClient
{
    string Name { get; }

    /// <summary>Raised for every run event: <c>{"type": ..., "data": {...}}</c>.</summary>
    event Action<JsonObject>? EventReceived;

    /// <param name="workflowJson">The editor workflow (ComfyUI format); Save Image embeds it in each picture so the picture can be dropped back on the canvas.</param>
    /// <param name="targets">Run only these output nodes (ComfyUI's partial_execution_targets: Queue Selected Output Nodes); null runs them all.</param>
    /// <remarks>A queued result can still carry <see cref="QueueResult.NodeErrors"/>: output nodes left out because what they need does not validate.</remarks>
    /// <param name="settings">SpawnGen's run settings (extra_data.spawngen_settings, see SpawnGen.Engine.Execution.RunSettings); null for the defaults.</param>
    /// <param name="workflow">The Studio tab the prompt belongs to: the engine tags the models it loads with it (see <see cref="ReleaseWorkflowAsync"/>).</param>
    Task<QueueResult> QueueAsync(string promptJson, string? workflowJson = null, bool front = false, string? previewMethod = null, IReadOnlyList<string>? targets = null,
        IReadOnlyDictionary<string, string>? settings = null, string? workflow = null);

    /// <summary>
    /// A workflow tab was closed: an engine that keeps models by a memory budget drops the idle models only that workflow used. Others
    /// (no budget, a ComfyUI server) do nothing.
    /// </summary>
    Task ReleaseWorkflowAsync(string workflow) => Task.CompletedTask;
    Task InterruptAsync();

    /// <summary>Removes a run that is still waiting in the queue (not the one that is running: that is <see cref="InterruptAsync"/>).</summary>
    Task CancelQueuedAsync(string promptId);

    /// <summary>A URL the canvas can load a result picture from.</summary>
    string ViewUrl(string filename, string? subfolder, string? type);

    /// <summary>
    /// The same for something that needs the file now (the 3D viewer, the mask editor): an engine in a worker answers <see cref="ViewUrl"/> with "" the first
    /// time it is asked for an input file, and the canvas draws it a moment later. "" when there is no such file.
    /// </summary>
    Task<string> ViewUrlAsync(string filename, string? subfolder, string? type) => Task.FromResult(ViewUrl(filename, subfolder, type));

    /// <summary>
    /// Makes a file available to the file nodes (ComfyUI's /upload/image): into the input folder, or the output folder with <paramref name="type"/>
    /// "output" (Load Image (from Outputs)). Returns the name it is stored under, null when the engine refuses it. The file is the page's own
    /// JS Blob (a picked or dropped File, the mask editor's PNG): it goes to the engine from JS and never into .NET (AGENTS.md rule 4).
    /// </summary>
    Task<string?> UploadFileAsync(string name, Blob file, string type = "input");

    /// <summary>The model files this engine has downloaded and the downloads in progress (the model manager).</summary>
    Task<SpawnGen.Runtime.ModelCacheInfo> GetModelCacheAsync();
    Task RemoveCachedModelAsync(string key);
    Task ClearModelCacheAsync();

    /// <summary>The picture names a Load Image node can pick from on this engine.</summary>
    Task<IReadOnlyList<string>> ListInputImagesAsync();

    /// <summary>The input folders a Load Image (from Folder) node can pick from on this engine.</summary>
    Task<IReadOnlyList<string>> ListInputFoldersAsync();

    /// <summary>The output pictures a Load Image (from Outputs) node can pick from, newest first, as annotated names (<c>name [output]</c>).</summary>
    Task<IReadOnlyList<string>> ListOutputFilesAsync();

    /// <summary>
    /// The engine's own record of finished runs in ComfyUI's /history format (prompt id to entry), the latest <paramref name="maxItems"/>; null when
    /// the engine keeps none beyond this page (the browser engine's runs are this page's).
    /// </summary>
    Task<JsonObject?> GetHistoryAsync(int maxItems) => Task.FromResult<JsonObject?>(null);
}
