using SpawnGen.Engine.Graph;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// What a node's model-file names resolve to on this machine, for <see cref="Engine.Execution.PromptExecutor.ContentKey"/> (SpawnDev.Hive's
/// cross-peer cache): two peers can list one ComfyUI file name under different files, so a shared result is keyed by where the file opens
/// from (the Hugging Face repo and path of a hosted file, or "local/folder" and the name of a models-folder file), not by the name alone.
/// Limits: a hosted file is not pinned to a revision, and two local files of one name in one folder are taken as the same file.
/// </summary>
public static class ModelIdentity
{
    /// <summary>The resolved files of the node's text inputs that name a model (checkpoints, LoRAs, component files), or null when none do.</summary>
    public static string? Of(PromptNode node)
    {
        var parts = new List<string>();
        foreach (var (input, value) in node.Inputs.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            if (value.IsLink || value.Literal is not string name || name.Length == 0) continue;
            foreach (var (kind, repo, file) in ModelFolders.Resolve(name)) parts.Add($"{input}={kind}:{repo}/{file}");
            if (CheckpointCatalog.Loras.Contains(name))
            {
                var (repo, file) = CheckpointCatalog.LocateLora(name);
                parts.Add($"{input}=loras:{repo}/{file}");
            }
            if (CheckpointCatalog.Repos.TryGetValue(name, out var checkpoint)) parts.Add($"{input}=checkpoints:{checkpoint}");
        }
        return parts.Count == 0 ? null : string.Join(";", parts);
    }
}
