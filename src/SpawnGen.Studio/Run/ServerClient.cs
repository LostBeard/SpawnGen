using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json.Nodes;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnGen.Studio.Run;


/// <summary>Talks to the SpawnGen server that served this page: queues prompts over HTTP and receives progress over a WebSocket (the ComfyUI protocol).</summary>
public sealed class ServerClient(HttpClient http, SpawnJSRuntime js) : IEngineClient, IAsyncDisposable
{
    readonly CancellationTokenSource _stop = new();
    ClientWebSocket? _socket;
    Task? _loop;

    public string Name => "Server (CUDA / OpenCL)";

    public string ClientId { get; } = Guid.NewGuid().ToString("N");
    public bool Connected => _socket?.State == WebSocketState.Open;

    /// <summary>Raised for every websocket message: <c>{"type": ..., "data": {...}}</c>.</summary>
    public event Action<JsonObject>? EventReceived;
    public event Action? ConnectionChanged;

    /// <summary>True when the page was served by a SpawnGen server (the Studio can also run alone, editing only).</summary>
    public async Task<bool> ProbeAsync()
    {
        // A static host (GitHub Pages, a static Hugging Face Space) has no server to ask: skip the request, which would only put a red 404 in
        // the console (found on the Space by the live drives, 2026-11-20). A Docker Space could run a SpawnGen server, so only *.static.hf.space.
        if (http.BaseAddress?.Host is { } host && (host.EndsWith(".github.io", StringComparison.OrdinalIgnoreCase)
            || host.EndsWith(".static.hf.space", StringComparison.OrdinalIgnoreCase))) return false;
        try
        {
            using var response = await http.GetAsync("prompt", _stop.Token);
            return response.IsSuccessStatusCode && response.Content.Headers.ContentType?.MediaType == "application/json";
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException) { return false; }
    }

    /// <summary>The server's node catalogue as schemas (its custom nodes included), or empty when it cannot be read.</summary>
    public async Task<IReadOnlyList<SpawnGen.Engine.Nodes.NodeSchema>> FetchSchemasAsync()
    {
        try
        {
            var info = await http.GetFromJsonAsync<JsonObject>("object_info", _stop.Token);
            return info is null ? [] : SpawnGen.Engine.Nodes.NodeSchemaJson.FromObjectInfo(info);
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException) { return []; }
    }

    public void Start() => _loop ??= Task.Run(ConnectLoopAsync);

    async Task ConnectLoopAsync()
    {
        var delay = TimeSpan.FromSeconds(1);
        while (!_stop.IsCancellationRequested)
        {
            try
            {
                _socket = new ClientWebSocket();
                var uri = new UriBuilder(new Uri(http.BaseAddress!, "ws")) { Query = "clientId=" + ClientId };
                uri.Scheme = uri.Scheme == "https" ? "wss" : "ws";
                await _socket.ConnectAsync(uri.Uri, _stop.Token);
                // As ComfyUI's frontend does: previews then come with the node they belong to.
                await _socket.SendAsync(Encoding.UTF8.GetBytes("""{"type":"feature_flags","data":{"supports_preview_metadata":true}}"""),
                    WebSocketMessageType.Text, true, _stop.Token);
                ConnectionChanged?.Invoke();
                delay = TimeSpan.FromSeconds(1);
                await ReceiveAsync(_socket);
            }
            catch (Exception ex) when (ex is WebSocketException or HttpRequestException or OperationCanceledException or ObjectDisposedException) { }
            ConnectionChanged?.Invoke();
            if (_stop.IsCancellationRequested) break;
            try { await Task.Delay(delay, _stop.Token); } catch (OperationCanceledException) { break; }
            delay = TimeSpan.FromSeconds(Math.Min(delay.TotalSeconds * 2, 10)); // back off while the server is down
        }
    }

    async Task ReceiveAsync(ClientWebSocket socket)
    {
        var buffer = new byte[64 * 1024];
        var message = new MemoryStream();
        while (socket.State == WebSocketState.Open && !_stop.IsCancellationRequested)
        {
            var result = await socket.ReceiveAsync(buffer, _stop.Token);
            if (result.MessageType == WebSocketMessageType.Close) return;
            message.Write(buffer, 0, result.Count);
            if (!result.EndOfMessage) continue;
            if (result.MessageType == WebSocketMessageType.Binary)
            {
                if (SpawnGen.Editor.PreviewFrames.ToEvent(message.GetBuffer().AsSpan(0, (int)message.Length)) is { } preview) EventReceived?.Invoke(preview);
                message.SetLength(0);
                continue;
            }
            var text = Encoding.UTF8.GetString(message.GetBuffer(), 0, (int)message.Length);
            message.SetLength(0);
            if (JsonNode.Parse(text) is JsonObject json) EventReceived?.Invoke(json);
        }
    }

    /// <summary>A closed tab: a SpawnGen server drops the idle models only that workflow used (a ComfyUI server has no such route: the failure is ignored).</summary>
    public async Task ReleaseWorkflowAsync(string workflow)
    {
        try { using var response = await http.PostAsync("spawngen/release?workflow=" + Uri.EscapeDataString(workflow), null, _stop.Token); }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException) { }
    }

    public async Task<QueueResult> QueueAsync(string promptJson, string? workflowJson = null, bool front = false, string? previewMethod = null, IReadOnlyList<string>? targets = null,
        IReadOnlyDictionary<string, string>? settings = null, string? workflow = null)
    {
        var body = new JsonObject { ["prompt"] = JsonNode.Parse(promptJson), ["client_id"] = ClientId };
        if (front) body["front"] = true;
        if (targets is not null) body["partial_execution_targets"] = new JsonArray(targets.Select(t => (JsonNode)t).ToArray());
        if (workflowJson is not null)
            body["extra_data"] = new JsonObject { ["extra_pnginfo"] = new JsonObject { ["workflow"] = JsonNode.Parse(workflowJson) } };
        if (previewMethod is not null)
        {
            if (body["extra_data"] is not JsonObject extra) body["extra_data"] = extra = new JsonObject();
            extra["preview_method"] = previewMethod; // ComfyUI's frontend sends its preview setting here
        }
        if (settings is not null)
        {
            if (body["extra_data"] is not JsonObject extra) body["extra_data"] = extra = new JsonObject();
            extra["spawngen_settings"] = BrowserEngine.SettingsJson(settings); // SpawnGen's own: a ComfyUI server ignores it
        }
        if (!string.IsNullOrEmpty(workflow))
        {
            if (body["extra_data"] is not JsonObject extra) body["extra_data"] = extra = new JsonObject();
            extra[SpawnGen.Runtime.PromptQueue.WorkflowKey] = workflow; // SpawnGen's own too
        }
        try
        {
            using var response = await http.PostAsJsonAsync("prompt", body, _stop.Token);
            var json = await response.Content.ReadFromJsonAsync<JsonObject>(_stop.Token);
            var errors = new Dictionary<int, string>();
            if (json?["node_errors"] is JsonObject perNode)
                foreach (var (id, detail) in perNode)
                    if (int.TryParse(id, out var nodeId) && detail?["errors"] is JsonArray list && list.Count > 0)
                        errors[nodeId] = string.Join("; ", list.Select(e => (string?)e?["message"]));
            if (response.IsSuccessStatusCode) return new QueueResult(true, (string?)json?["prompt_id"], null, errors); // errors: outputs left out
            return new QueueResult(false, null, (string?)json?["error"]?["message"] ?? $"Server said {(int)response.StatusCode}", errors);
        }
        catch (HttpRequestException ex)
        {
            return new QueueResult(false, null, "Could not reach the server: " + ex.Message, new Dictionary<int, string>());
        }
    }

    public Task InterruptAsync() => http.PostAsync("interrupt", null, _stop.Token);

    public Task CancelQueuedAsync(string promptId) =>
        http.PostAsJsonAsync("queue", new JsonObject { ["delete"] = new JsonArray(promptId) }, _stop.Token);

    /// <summary>Posts the file from JS (a FormData holding the Blob, through fetch), so its bytes never come to .NET.</summary>
    public async Task<string?> UploadFileAsync(string name, Blob file, string type = "input")
    {
        using var form = new FormData();
        form.Append("image", file, name);
        form.Append("type", type);
        using var response = await js.Fetch(new Uri(http.BaseAddress!, "upload/image").ToString(), new FetchOptions { Method = "POST", Body = form });
        if (!response.Ok) return null;
        return (string?)JsonNode.Parse(await response.Text())?["name"];
    }

    public async Task<SpawnGen.Runtime.ModelCacheInfo> GetModelCacheAsync()
    {
        try { return await http.GetFromJsonAsync<SpawnGen.Runtime.ModelCacheInfo>("models/cache", _stop.Token) ?? new([], 0, []); }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException) { return new([], 0, []); }
    }

    public Task RemoveCachedModelAsync(string key) => http.DeleteAsync("models/cache/" + Uri.EscapeDataString(key), _stop.Token);

    // ---- the hive (the server's /hive endpoints: is it the owner or a member; the owner pairs new devices) ----

    /// <summary>The server's hive role: (owner, member, sessions), or null when it does not answer.</summary>
    public async Task<(bool Owner, bool Member, int Sessions)?> HiveStatusAsync()
    {
        try
        {
            var j = System.Text.Json.Nodes.JsonNode.Parse(await http.GetStringAsync("hive/status", _stop.Token))!;
            return ((bool)j["owner"]!, (bool)j["member"]!, (int)j["sessions"]!);
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException or InvalidOperationException) { return null; }
    }

    /// <summary>Starts pairing a new device (the server is the owner): the pairing's id and the invite to give the device.</summary>
    public async Task<(string Id, string Invite)?> StartPairingAsync(double minutes = 5)
    {
        var r = await http.PostAsync($"hive/pair?minutes={minutes}", null, _stop.Token);
        var j = System.Text.Json.Nodes.JsonNode.Parse(await r.Content.ReadAsStringAsync(_stop.Token))!;
        return r.IsSuccessStatusCode ? ((string)j["id"]!, (string)j["invite"]!) : null;
    }

    /// <summary>A pairing's state: waiting, confirm (with the device's code and label), paired or failed (with why).</summary>
    public async Task<(string State, string? Code, string? Label, string? Detail)> PairingStateAsync(string id)
    {
        var j = System.Text.Json.Nodes.JsonNode.Parse(await http.GetStringAsync($"hive/pair/{id}", _stop.Token))!;
        return ((string)j["state"]!, (string?)j["code"], (string?)j["label"], (string?)j["detail"]);
    }

    /// <summary>The owner's answer: does the new device show the same code?</summary>
    public Task ConfirmPairingAsync(string id, bool match) => http.PostAsync($"hive/pair/{id}/confirm?match={(match ? "true" : "false")}", null, _stop.Token);

    public Task ClearModelCacheAsync() => http.PostAsync("models/cache/clear", null, _stop.Token);

    /// <summary>The Load Image choices the server offers, read from its node catalogue (<c>/object_info</c>).</summary>
    public Task<IReadOnlyList<string>> ListInputImagesAsync() => ComboOptionsAsync("LoadImage", "image");

    public Task<IReadOnlyList<string>> ListInputFoldersAsync() => ComboOptionsAsync("LoadImageDataSetFromFolder", "folder");

    /// <summary>ComfyUI's <c>/internal/files/output</c>: the server's output pictures, newest first.</summary>
    public async Task<IReadOnlyList<string>> ListOutputFilesAsync()
    {
        try { return await http.GetFromJsonAsync<string[]>("internal/files/output", _stop.Token) ?? []; }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException) { return []; }
    }

    /// <summary>The options the server lists for a combo input of one of its nodes (its files and folders).</summary>
    async Task<IReadOnlyList<string>> ComboOptionsAsync(string node, string input)
    {
        try
        {
            var info = await http.GetFromJsonAsync<JsonObject>($"object_info/{node}", _stop.Token);
            return info?[node]?["input"]?["required"]?[input]?[0] is JsonArray options
                ? options.Select(o => (string?)o ?? "").Where(o => o.Length > 0).ToList()
                : [];
        }
        catch (HttpRequestException) { return []; }
    }

    /// <summary>The URL of a result file the server holds (a SaveImage or PreviewImage output).</summary>
    public async Task<JsonObject?> GetHistoryAsync(int maxItems)
    {
        try { return await http.GetFromJsonAsync<JsonObject>($"history?max_items={maxItems}", _stop.Token); }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or System.Text.Json.JsonException) { return null; }
    }

    public string ViewUrl(string filename, string? subfolder, string? type) =>
        $"view?filename={Uri.EscapeDataString(filename)}&subfolder={Uri.EscapeDataString(subfolder ?? "")}&type={Uri.EscapeDataString(type ?? "output")}";

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        try { _socket?.Abort(); _socket?.Dispose(); } catch (ObjectDisposedException) { }
        if (_loop is not null) await Task.WhenAny(_loop, Task.Delay(500));
        _stop.Dispose();
    }
}
