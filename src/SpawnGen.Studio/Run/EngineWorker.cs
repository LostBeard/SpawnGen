using System.Text.Json.Nodes;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.WebWorkers;

namespace SpawnGen.Studio.Run;

/// <summary>
/// The browser engine's side in a worker (TJ 2026-12-10: the backend belongs in a worker, not on the page's thread). The page calls it through
/// SpawnDev.SpawnJS.WebWorkers; what crosses is text and, for an upload, the page's own Blob. Results stay in the worker: the page gets a blob URL
/// for each, which both threads can read.
/// </summary>
public interface IEngineWorker
{
    /// <summary>The settings the engine needs before its first model, <see cref="WorkerWire.Settings"/>; returns this scope's name.</summary>
    Task<string> OpenAsync(string settings);
    Task SetMemoryAsync(string settings);
    /// <summary>Prepares a workflow's encoders while nothing runs, <see cref="WorkerWire.Write(SpawnGen.Nodes.ML.CodecWarmUp.Plan)"/>.</summary>
    Task WarmCodecsAsync(string plan);
    Task<string> QueueAsync(string request);
    Task InterruptAsync();
    Task CancelAsync(string promptId);
    Task ReleaseAsync(string workflow);
    Task<string?> UploadAsync(string name, Blob file, string type);
    Task<string> ModelsAsync();
    Task RemoveModelAsync(string key);
    Task ClearModelsAsync();
    /// <summary>"inputs", "folders" or "outputs" as a JSON array of names.</summary>
    Task<string> ListAsync(string what);
    Task<string> UrlAsync(string filename, string subfolder, string type);

    // the hive, whose connections and node are in the page (HiveEngine.cs)
    /// <summary>Gets the engine ready to serve slices; returns its backend.</summary>
    Task<string> HiveOpenAsync();
    /// <summary>A question for this device's skill host (<see cref="SpawnGen.Hive.SkillHostRelay"/>).</summary>
    Task<string> HiveAskAsync(string message);
    Task HiveSessionAsync(string id, string peerId, string? label);
    Task HiveMessageAsync(string id, int type, [WorkerTransfer(true)] ArrayBuffer payload);
    Task HiveEndAsync(string id, string reason);
    Task HiveJoinedAsync();
    Task HiveLeftAsync();
}

/// <summary><see cref="IEngineWorker"/> over the same <see cref="BrowserEngine"/> the page uses when there is no worker.</summary>
public sealed class EngineWorkerHost(BrowserEngine engine, WebWorkerService workers, SpawnDev.SpawnJS.SpawnJSRuntime js) : IEngineWorker
{
    bool _open;
    readonly WorkerHive _hive = new(engine, workers, js);

    public Task<string> HiveOpenAsync() => _hive.OpenAsync();
    public Task<string> HiveAskAsync(string message) => _hive.AskAsync(message);
    public Task HiveSessionAsync(string id, string peerId, string? label) => _hive.SessionAsync(id, peerId, label);
    public Task HiveMessageAsync(string id, int type, ArrayBuffer payload) => _hive.MessageAsync(id, type, payload);
    public Task HiveEndAsync(string id, string reason) { _hive.End(id, reason); return Task.CompletedTask; }
    public Task HiveJoinedAsync() => _hive.JoinedAsync();
    public Task HiveLeftAsync() { _hive.Left(); return Task.CompletedTask; }

    public Task<string> OpenAsync(string settings)
    {
        SetMemory(settings);
        if (!_open)
        {
            _open = true;
            engine.SavedModelSizes = WorkerWire.ReadModelSizes(settings);
            engine.ModelSizesMeasured += json => workers.SendEventToParents(WorkerWire.ModelSizesEvent, [json]);
            engine.EventReceived += e =>
            {
                WorkerWire.AddUrls(e, engine.ViewUrl);
                workers.SendEventToParents(WorkerWire.EventName, [e.ToJsonString()]);
            };
        }
        return Task.FromResult(js.GlobalScopeName ?? "");
    }

    public Task SetMemoryAsync(string settings) { SetMemory(settings); return Task.CompletedTask; }

    public Task WarmCodecsAsync(string plan) => engine.WarmCodecsAsync(WorkerWire.ReadPlan(plan));

    void SetMemory(string settings)
    {
        var (cache, memory) = WorkerWire.ReadSettings(settings);
        engine.MaxCacheBytes = cache;
        engine.ModelMemoryBytes = memory;
    }

    public async Task<string> QueueAsync(string request)
    {
        var r = WorkerWire.ReadQueue(request);
        return WorkerWire.Write(await engine.QueueAsync(r.Prompt, r.Workflow, r.Front, r.PreviewMethod, r.Targets, r.Settings, r.Tab));
    }

    public Task InterruptAsync() => engine.InterruptAsync();
    public Task CancelAsync(string promptId) => engine.CancelQueuedAsync(promptId);
    public Task ReleaseAsync(string workflow) => engine.ReleaseWorkflowAsync(workflow);
    public Task<string?> UploadAsync(string name, Blob file, string type) => engine.UploadFileAsync(name, file, type);
    public async Task<string> ModelsAsync() => WorkerWire.Write(await engine.GetModelCacheAsync());
    public Task RemoveModelAsync(string key) => engine.RemoveCachedModelAsync(key);
    public Task ClearModelsAsync() => engine.ClearModelCacheAsync();

    public async Task<string> ListAsync(string what) => WorkerWire.Write(what switch
    {
        "folders" => await engine.ListInputFoldersAsync(),
        "outputs" => await engine.ListOutputFilesAsync(),
        _ => await engine.ListInputImagesAsync(),
    });

    public Task<string> UrlAsync(string filename, string subfolder, string type) => Task.FromResult(engine.ViewUrl(filename, subfolder, type));
}

/// <summary>What the page and the engine's worker say to each other, as JSON (by hand: nothing here depends on reflection, which AOT trims).</summary>
public static class WorkerWire
{
    public const string EventName = "spawngen-engine", ModelSizesEvent = "spawngen-model-sizes", HiveChangedEvent = "spawngen-hive-changed";
    /// <summary>The property a file of an event carries its blob URL in, between the worker and the page only.</summary>
    public const string UrlKey = "spawngen_url";

    public static string Settings(long? cacheBytes, long? memoryBytes, string? modelSizes = null) => new JsonObject { ["cache"] = cacheBytes, ["memory"] = memoryBytes, ["sizes"] = modelSizes }.ToJsonString();
    public static string? ReadModelSizes(string json) => (string?)JsonNode.Parse(json)!["sizes"];

    public static string Write(SpawnGen.Nodes.ML.CodecWarmUp.Plan p) => new JsonObject
    {
        ["audio"] = (int)p.Audio, ["webp"] = new JsonArray([.. p.WebPLossyMethods.Select(m => (JsonNode?)JsonValue.Create(m))]), ["video"] = p.Video,
    }.ToJsonString();

    public static SpawnGen.Nodes.ML.CodecWarmUp.Plan ReadPlan(string json)
    {
        var o = JsonNode.Parse(json)!.AsObject();
        return new((SpawnGen.Nodes.ML.CodecsAudio.Work)(int)o["audio"]!, [.. o["webp"]!.AsArray().Select(m => (int)m!)], (bool)o["video"]!);
    }

    public static (long? Cache, long? Memory) ReadSettings(string json)
    {
        var o = JsonNode.Parse(json)!.AsObject();
        return ((long?)o["cache"], (long?)o["memory"]);
    }

    public sealed record QueueRequest(string Prompt, string? Workflow, bool Front, string? PreviewMethod, IReadOnlyList<string>? Targets, IReadOnlyDictionary<string, string>? Settings, string? Tab);

    public static string Write(QueueRequest r)
    {
        var o = new JsonObject { ["prompt"] = r.Prompt, ["workflow"] = r.Workflow, ["front"] = r.Front, ["preview"] = r.PreviewMethod, ["tab"] = r.Tab };
        if (r.Targets is not null) o["targets"] = Names(r.Targets);
        if (r.Settings is not null) o["settings"] = Map(r.Settings);
        return o.ToJsonString();
    }

    public static QueueRequest ReadQueue(string json)
    {
        var o = JsonNode.Parse(json)!.AsObject();
        return new((string)o["prompt"]!, (string?)o["workflow"], (bool)o["front"]!, (string?)o["preview"], o["targets"] is JsonArray t ? Names(t) : null,
            o["settings"] is JsonObject s ? s.ToDictionary(p => p.Key, p => (string)p.Value!) : null, (string?)o["tab"]);
    }

    public static string Write(QueueResult r) => new JsonObject
    {
        ["queued"] = r.Queued, ["id"] = r.PromptId, ["message"] = r.Message, ["errors"] = Map(r.NodeErrors.ToDictionary(p => p.Key.ToString(), p => p.Value)),
    }.ToJsonString();

    public static QueueResult ReadResult(string json)
    {
        var o = JsonNode.Parse(json)!.AsObject();
        return new((bool)o["queued"]!, (string?)o["id"], (string?)o["message"], o["errors"]!.AsObject().ToDictionary(p => int.Parse(p.Key), p => (string)p.Value!));
    }

    public static string Write(SpawnGen.Runtime.ModelCacheInfo info) => new JsonObject
    {
        ["files"] = new JsonArray([.. info.Files.Select(f => new JsonObject { ["key"] = f.Key, ["size"] = f.Size, ["complete"] = f.Complete })]),
        ["total"] = info.TotalBytes,
        ["downloads"] = new JsonArray([.. info.Downloads.Select(d => new JsonObject { ["key"] = d.Key, ["received"] = d.Received, ["total"] = d.Total, ["speed"] = d.BytesPerSecond })]),
    }.ToJsonString();

    public static SpawnGen.Runtime.ModelCacheInfo ReadModels(string json)
    {
        var o = JsonNode.Parse(json)!.AsObject();
        return new([.. o["files"]!.AsArray().Select(f => new SpawnGen.Runtime.CachedModelFile((string)f!["key"]!, (long)f["size"]!, (bool)f["complete"]!))], (long)o["total"]!,
            [.. o["downloads"]!.AsArray().Select(d => new SpawnGen.Runtime.ModelDownload((string)d!["key"]!, (long)d["received"]!, (long)d["total"]!, (double)d["speed"]!))]);
    }

    public static string Write(IReadOnlyList<string> names) => Names(names).ToJsonString();
    public static IReadOnlyList<string> ReadNames(string json) => Names(JsonNode.Parse(json)!.AsArray());

    static JsonArray Names(IReadOnlyList<string> names) => new([.. names.Select(n => (JsonNode?)JsonValue.Create(n))]);
    static string[] Names(JsonArray names) => [.. names.Select(n => (string)n!)];

    static JsonObject Map(IReadOnlyDictionary<string, string> map)
    {
        var o = new JsonObject();
        foreach (var (k, v) in map) o[k] = v;
        return o;
    }

    /// <summary>Gives every file named in an event ({"filename", "subfolder", "type"} at any depth) the URL it can be shown from.</summary>
    public static void AddUrls(JsonNode? node, Func<string, string?, string?, string> urlOf) => Files(node, file =>
    {
        if (urlOf((string)file["filename"]!, (string?)file["subfolder"], (string?)file["type"]) is { Length: > 0 } url) file[UrlKey] = url;
    });

    /// <summary>The other end of <see cref="AddUrls"/>: the URLs are handed over and taken out again, so the event is what every engine sends.</summary>
    public static void TakeUrls(JsonNode? node, Action<string, string, string, string> known) => Files(node, file =>
    {
        if ((string?)file[UrlKey] is not { } url) return;
        file.Remove(UrlKey);
        known((string)file["filename"]!, (string?)file["subfolder"] ?? "", (string?)file["type"] ?? "output", url);
    });

    static void Files(JsonNode? node, Action<JsonObject> each)
    {
        if (node is JsonArray list) { foreach (var item in list) Files(item, each); return; }
        if (node is not JsonObject o) return;
        foreach (var (_, value) in o.ToList()) if (value is JsonArray or JsonObject) Files(value, each);
        if (o["filename"] is JsonValue name && name.TryGetValue<string>(out _)) each(o);
    }
}
