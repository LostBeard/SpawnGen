using SpawnGen.Engine.Graph;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// What a node's model-file names stand for, for <see cref="Engine.Execution.PromptExecutor.ContentKey"/> (SpawnDev.Hive's cache).
/// <see cref="Of"/> names where each file opens from on this machine: SAME-PEER ONLY (Seven, 2026-11-29), since a hosted file is not pinned
/// to a revision and a local one is known by folder and name, so two peers can hold different weights under one key and a shared result would
/// be silently wrong. <see cref="ForSharingAsync"/> keys by the files' CONTENT instead, and gives nothing to share with when a file's content
/// is not known.
/// </summary>
public static class ModelIdentity
{
    /// <summary>The model files a node's text inputs name: (input, kind, repo, file) for every listing that knows the name.</summary>
    static IEnumerable<(string Input, string Kind, string Repo, string File)> Files(PromptNode node)
    {
        // a one-node model (LTX-Video, FLUX.2 Klein): the files its widget values make it load
        foreach (var (repo, file) in BuiltInModels.FilesOf(node)) yield return ("(built-in)", "built-in", repo, file);
        foreach (var (input, value) in node.Inputs.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            if (value.IsLink || value.Literal is not string name || name.Length == 0) continue;
            foreach (var (kind, repo, file) in ModelFolders.Resolve(name)) yield return (input, kind, repo, file);
            if (CheckpointCatalog.Loras.Contains(name))
            {
                var (repo, file) = CheckpointCatalog.LocateLora(name);
                yield return (input, "loras", repo, file);
            }
            if (CheckpointCatalog.Repos.TryGetValue(name, out var checkpoint))
            {
                // a single-file checkpoint is that file; a checkpoint folder (ONNX) is the files its load opens
                var info = CheckpointCatalog.Details[name];
                if (info.File is { Length: > 0 } single) yield return (input, "checkpoints", checkpoint, single);
                else foreach (var f in OnnxCheckpointModels.Files(info)) yield return (input, "checkpoints", checkpoint, f);
            }
        }
    }

    /// <summary>Same-peer identity: the resolved files of the node's model names (kind / repo / file), or null when none are model names.</summary>
    public static string? Of(PromptNode node)
    {
        var parts = Files(node).Select(f => $"{f.Input}={f.Kind}:{f.Repo}/{f.File}").ToList();
        return parts.Count == 0 ? null : string.Join(";", parts);
    }

    /// <summary>
    /// Cross-peer identity for <paramref name="graph"/>: a function giving each node's model files by content ("sha256:..." from
    /// <paramref name="contentId"/>, e.g. <see cref="DesktopModelSource.GetContentIdAsync"/>), or null when any model file the graph names has
    /// no known content (a hosted file before the library can name its sha256, a checkpoint folder): then nothing may be shared.
    /// </summary>
    public static async Task<Func<PromptNode, string?>?> ForSharingAsync(PromptGraph graph,
        Func<string, string, CancellationToken, Task<string?>> contentId, CancellationToken cancellationToken = default)
    {
        var ids = new Dictionary<PromptNode, string>(ReferenceEqualityComparer.Instance);
        foreach (var node in graph.Nodes.Values)
        {
            var parts = new List<string>();
            foreach (var f in Files(node))
            {
                if (f.File.Length == 0 || await contentId(f.Repo, f.File, cancellationToken) is not { } id) return null;
                parts.Add($"{f.Input}={f.Kind}:{id}");
            }
            if (parts.Count > 0) ids[node] = string.Join(";", parts);
        }
        return node => ids.GetValueOrDefault(node);
    }

    /// <summary>
    /// The models a graph (a slice) loads, by content: ("sha256:...", bytes) for every model file its nodes name, each file once, for a hive
    /// skill (SpawnGen.Hive.SliceSkills.Of). Null when any file's content or size is not known: such a slice is not placed (it runs here).
    /// </summary>
    public static async Task<IReadOnlyList<(string ContentId, long Bytes)>?> ModelsAsync(PromptGraph graph, SpawnDev.ILGPU.ML.Hub.IModelSource source,
        CancellationToken cancellationToken = default) =>
        await ModelFilesAsync(graph, source, cancellationToken) is { } files ? [.. files.Select(f => (f.ContentId, f.Bytes))] : null;

    /// <summary>
    /// <see cref="ModelsAsync"/> with where each file opens from (repo, file): a hive peer matches the runtime's model keys, which name the
    /// file they load ("anima-qwen:{repo}/{file}"), to the content ids it advertises.
    /// </summary>
    public static async Task<IReadOnlyList<(string Repo, string File, string ContentId, long Bytes)>?> ModelFilesAsync(PromptGraph graph,
        SpawnDev.ILGPU.ML.Hub.IModelSource source, CancellationToken cancellationToken = default)
    {
        var seen = new HashSet<(string, string)>();
        var models = new List<(string, string, string, long)>();
        foreach (var node in graph.Nodes.Values)
            foreach (var f in Files(node))
            {
                if (!seen.Add((f.Repo, f.File))) continue;
                if (f.File.Length == 0) return null;   // a checkpoint folder: no single file to name
                if (await source.GetContentIdAsync(f.Repo, f.File, cancellationToken) is not { } id) return null;
                if (await source.GetSizeAsync(f.Repo, f.File, cancellationToken) is not { } bytes) return null;
                models.Add((f.Repo, f.File, id, bytes));
            }
        return models;
    }
}
