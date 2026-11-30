using SpawnDev.ILGPU.ML.Hub;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// The desktop's model source: the checkpoints SpawnGen knows live in sub-folders of the models folder (as before); any other model a node asks for
/// (upscalers, depth, background removal...) is downloaded from Hugging Face on first use into <c>&lt;models&gt;/hub</c> and read from there afterwards.
/// </summary>
public sealed class DesktopModelSource : IModelSource
{
    readonly string _root;
    readonly FolderModelSource _local;
    readonly IReadOnlyDictionary<string, string> _localRepos;

    public DesktopModelSource(string modelsFolder, IReadOnlyDictionary<string, string> localRepos, HttpClient? http = null)
    {
        _root = modelsFolder;
        _local = new FolderModelSource(modelsFolder, localRepos);
        _localRepos = localRepos;
        // A model download can take minutes: no overall timeout (the transfer resumes if it is interrupted).
        Remote = new HttpClientModelSource(http ?? new HttpClient { Timeout = Timeout.InfiniteTimeSpan }, new FileModelStore(Path.Combine(modelsFolder, "hub")));
    }

    /// <summary>The caching downloader behind every repo that is not a local checkpoint (progress, cache listing).</summary>
    public HttpClientModelSource Remote { get; }

    /// <summary>A checkpoint SpawnGen knows is read from its sub-folder when that folder exists, else downloaded like any other model.</summary>
    IModelSource For(string repoId) => _localRepos.TryGetValue(repoId, out var folder) && Directory.Exists(Path.Combine(_root, folder)) ? _local : Remote;

    public Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default) =>
        For(repoId).OpenAsync(repoId, filePath, cancellationToken);

    public Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default) =>
        For(repoId).FetchBytesAsync(repoId, filePath, cancellationToken);

    /// <summary>The file holding the local hashes: &lt;models&gt;/.spawngen-content-ids.json (path|size|mtime -> sha256).</summary>
    string HashFile => Path.Combine(_root, ".spawngen-content-ids.json");
    readonly SemaphoreSlim _hashGate = new(1, 1);

    /// <summary>
    /// What the bytes <see cref="OpenAsync"/> returns are, as "sha256:&lt;64 hex&gt;", for keying a result by the weights it came from (SpawnDev.Hive's
    /// cross-peer cache: ModelIdentity). A file in the models folder is hashed once and remembered by its path, size and modification time
    /// (a changed file hashes again); a downloaded (hosted) one answers what the library recorded for its cached copy, or null: whoever keys by
    /// content must then not share.
    /// </summary>
    /// <summary>The content ids already recorded for the models folder's files (no hashing): what a hive host can advertise at once.</summary>
    public async Task<IReadOnlyList<string>> KnownContentIdsAsync(CancellationToken cancellationToken = default)
    {
        await _hashGate.WaitAsync(cancellationToken);
        try
        {
            var ids = new HashSet<string>(StringComparer.Ordinal);
            if (File.Exists(HashFile))
                foreach (var id in (System.Text.Json.JsonSerializer.Deserialize<Dictionary<string, string>>(await File.ReadAllTextAsync(HashFile, cancellationToken)) ?? []).Values)
                    ids.Add(id);
            // and every complete download the library recorded an id for (<models>/hub): downloaded weights are cached here too
            if (Remote.Store is IContentIdStore recorded)
                foreach (var entry in await Remote.Store.ListAsync(cancellationToken))
                    if (entry.Complete && await recorded.GetContentIdAsync(entry.Key, cancellationToken) is { } id)
                        ids.Add("sha256:" + id.Sha256);
            return [.. ids];
        }
        finally { _hashGate.Release(); }
    }

    /// <summary>The file's size without opening it: a models-folder file's length; a hosted one's from the library (its cached copy, else the host).</summary>
    public async Task<long?> GetSizeAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        if (!ReferenceEquals(For(repoId), _local)) return await ((SpawnDev.ILGPU.ML.Hub.IModelSource)Remote).GetSizeAsync(repoId, filePath, cancellationToken);
        var path = Path.GetFullPath(Path.Combine(_root, _localRepos[repoId], filePath));
        return File.Exists(path) ? new FileInfo(path).Length : null;
    }

    public async Task<string?> GetContentIdAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
    {
        // A downloaded file: the id the library recorded for the cached copy (ML 5.8.44: the host's sha256 for the bytes it served), null when
        // nothing proves the copy's bytes (a copy cached before that); ask after OpenAsync, as a branch can move before it.
        if (!ReferenceEquals(For(repoId), _local)) return await Remote.GetContentIdAsync(repoId, filePath, cancellationToken);
        var path = Path.GetFullPath(Path.Combine(_root, _localRepos[repoId], filePath));
        if (!File.Exists(path)) return null;
        var info = new FileInfo(path);
        string key = $"{path}|{info.Length}|{info.LastWriteTimeUtc.Ticks}";
        await _hashGate.WaitAsync(cancellationToken);
        try
        {
            var known = File.Exists(HashFile)
                ? System.Text.Json.JsonSerializer.Deserialize<Dictionary<string, string>>(await File.ReadAllTextAsync(HashFile, cancellationToken)) ?? []
                : [];
            if (known.TryGetValue(key, out var id)) return id;
            await using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.SequentialScan | FileOptions.Asynchronous))
                id = "sha256:" + Convert.ToHexString(await System.Security.Cryptography.SHA256.HashDataAsync(stream, cancellationToken)).ToLowerInvariant();
            // Entries for this path with another size or time are stale: replaced.
            foreach (var stale in known.Keys.Where(k => k.StartsWith(path + "|", StringComparison.Ordinal)).ToList()) known.Remove(stale);
            known[key] = id;
            var tmp = HashFile + ".tmp";
            await File.WriteAllTextAsync(tmp, System.Text.Json.JsonSerializer.Serialize(known), cancellationToken);
            File.Move(tmp, HashFile, overwrite: true);
            return id;
        }
        finally { _hashGate.Release(); }
    }
}
