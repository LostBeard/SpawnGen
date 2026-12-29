using System.Text.Json.Nodes;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.WebWorkers;
using Array = SpawnDev.SpawnJS.JSObjects.Array;

namespace SpawnGen.Studio.Run;

/// <summary>
/// The page's side of the browser engine in a worker: the same <see cref="IEngineClient"/> as the engine in the page, so the Studio does not know the
/// difference. The worker is this app once more (main.classic.js) with the page's own query, so the debug switches reach the engine as before.
/// </summary>
public sealed class WorkerEngine(SpawnJSRuntime js, WebWorkerService workers) : IEngineClient
{
    readonly Dictionary<(string Type, string Subfolder, string File), string> _urls = [];
    readonly HashSet<(string, string, string)> _asked = [];
    readonly SemaphoreSlim _starting = new(1, 1);
    WebWorker? _worker;
    IEngineWorker? _engine;
    long? _cacheBytes, _memoryBytes;

    public string Name => "This browser (WebGPU)";
    public event Action<JsonObject>? EventReceived;
    /// <summary>A file's URL arrived that the page asked for while drawing (<see cref="ViewUrl"/> cannot wait).</summary>
    public event Action? UrlsChanged;

    /// <summary>Whether this page asks for the engine in a worker (?engine=worker; the default stays the page until every drive passes with it).</summary>
    public bool Wanted
    {
        get { try { return js.IsWindow && js.Get<string>("location.search")?.Contains("engine=worker") == true && workers.WebWorkerSupported; }
        catch (Exception) { return false; } }
    }

    async Task<IEngineWorker> EngineAsync()
    {
        if (_engine is not null) return _engine;
        await _starting.WaitAsync();
        try
        {
            if (_engine is not null) return _engine;
            var started = System.Diagnostics.Stopwatch.StartNew();
            var script = new Uri(new Uri(js.AppBaseUri), "main.classic.js" + js.Get<string>("location.search")).ToString();
            var worker = await workers.GetWebWorker(new WebWorkerOptions { ScriptUrl = script }) ?? throw new InvalidOperationException("This browser did not start a worker.");
            worker.OnMessage += OnMessage;
            var engine = worker.GetService<IEngineWorker>();
            var scope = await engine.OpenAsync(WorkerWire.Settings(_cacheBytes, _memoryBytes, PageStorage.ModelSizes(js)));
            Console.WriteLine($"[engine] in a worker ({scope}), ready after {started.ElapsedMilliseconds} ms");
            _worker = worker;
            _ = PageStorage.AskToKeepAsync(js);
            return _engine = engine;
        }
        finally { _starting.Release(); }
    }

    /// <summary>Starts the worker ahead of the first run.</summary>
    public Task StartAsync() => EngineAsync();

    /// <summary>The worker's service, started when it is not yet (the hive's part of it: HiveEngine.cs).</summary>
    internal Task<IEngineWorker> ServiceAsync() => EngineAsync();
    /// <summary>The engine's hive state changed (its queue, its models).</summary>
    internal Action? HiveChanged { get; set; }

    void OnMessage(ServiceCallDispatcher sender, string name, Array data)
    {
        if (name == WorkerWire.HiveChangedEvent) { HiveChanged?.Invoke(); return; }
        if (name == WorkerWire.ModelSizesEvent) { PageStorage.SaveModelSizes(js, data.Shift<string>()); return; }
        if (name != WorkerWire.EventName || JsonNode.Parse(data.Shift<string>()) is not JsonObject e) return;
        WorkerWire.TakeUrls(e, (file, subfolder, type, url) => _urls[(type, subfolder, file)] = url);
        EventReceived?.Invoke(e);
    }

    public async Task SetMemoryAsync(long? cacheBytes, long? memoryBytes)
    {
        (_cacheBytes, _memoryBytes) = (cacheBytes, memoryBytes);
        if (_engine is { } engine) await engine.SetMemoryAsync(WorkerWire.Settings(cacheBytes, memoryBytes));
    }

    public async Task WarmCodecsAsync(SpawnGen.Nodes.ML.CodecWarmUp.Plan plan) => await (await EngineAsync()).WarmCodecsAsync(WorkerWire.Write(plan));

    public async Task<QueueResult> QueueAsync(string promptJson, string? workflowJson = null, bool front = false, string? previewMethod = null, IReadOnlyList<string>? targets = null,
        IReadOnlyDictionary<string, string>? settings = null, string? workflow = null) =>
        WorkerWire.ReadResult(await (await EngineAsync()).QueueAsync(WorkerWire.Write(new WorkerWire.QueueRequest(promptJson, workflowJson, front, previewMethod, targets, settings, workflow))));

    public async Task ReleaseWorkflowAsync(string workflow) { if (_engine is { } engine) await engine.ReleaseAsync(workflow); }
    public async Task InterruptAsync() { if (_engine is { } engine) await engine.InterruptAsync(); }
    public async Task CancelQueuedAsync(string promptId) { if (_engine is { } engine) await engine.CancelAsync(promptId); }

    public string ViewUrl(string filename, string? subfolder, string? type)
    {
        var key = (type ?? "output", subfolder ?? "", filename);
        if (_urls.TryGetValue(key, out var url)) return url;
        if (_asked.Add(key)) _ = AskAsync(key);
        return "";
    }

    public async Task<string> ViewUrlAsync(string filename, string? subfolder, string? type)
    {
        var key = (type ?? "output", subfolder ?? "", filename);
        if (_urls.TryGetValue(key, out var known)) return known;
        var url = await (await EngineAsync()).UrlAsync(key.Item3, key.Item2, key.Item1);
        if (url.Length > 0) _urls[key] = url;
        return url;
    }

    async Task AskAsync((string Type, string Subfolder, string File) key)
    {
        try
        {
            var url = await (await EngineAsync()).UrlAsync(key.File, key.Subfolder, key.Type);
            if (url.Length == 0) return;
            _urls[key] = url;
            UrlsChanged?.Invoke();
        }
        catch (Exception ex) { Console.WriteLine($"[engine] the address of {key.File}: {ex.Message}"); }
    }

    public async Task<string?> UploadFileAsync(string name, Blob file, string type = "input")
    {
        var stored = await (await EngineAsync()).UploadAsync(name, file, type);
        if (stored is not null) { _urls.Remove((type, "", stored)); _asked.Remove((type, "", stored)); }
        return stored;
    }

    public async Task<SpawnGen.Runtime.ModelCacheInfo> GetModelCacheAsync() => WorkerWire.ReadModels(await (await EngineAsync()).ModelsAsync());
    public async Task RemoveCachedModelAsync(string key) => await (await EngineAsync()).RemoveModelAsync(key);
    public async Task ClearModelCacheAsync() => await (await EngineAsync()).ClearModelsAsync();

    public async Task<IReadOnlyList<string>> ListInputImagesAsync()
    {
        _asked.RemoveWhere(k => !_urls.ContainsKey(k));   // a file that was not there may be now
        return WorkerWire.ReadNames(await (await EngineAsync()).ListAsync("inputs"));
    }

    public async Task<IReadOnlyList<string>> ListInputFoldersAsync() => WorkerWire.ReadNames(await (await EngineAsync()).ListAsync("folders"));
    public async Task<IReadOnlyList<string>> ListOutputFilesAsync() => WorkerWire.ReadNames(await (await EngineAsync()).ListAsync("outputs"));
}
