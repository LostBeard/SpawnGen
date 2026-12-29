using System.Text.Json;
using System.Text.Json.Nodes;
using SpawnGen.Engine.Execution;
using SpawnGen.Runtime;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Server;

/// <summary>Builds the server: ComfyUI-shaped endpoints (<c>/prompt</c>, <c>/queue</c>, <c>/history</c>, <c>/object_info</c>, <c>/view</c>, <c>/upload/image</c>, <c>/ws</c>) plus the Studio's static files.</summary>
public static class ServerApp
{
    public static WebApplication Build(string[] args, Action<WebApplicationBuilder>? configure = null)
    {
        // The app's own folder, not the current one: a published server or desktop app started from anywhere (a shortcut, a terminal) finds its
        // Studio files (wwwroot) and appsettings.json.
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions { Args = args, ContentRootPath = AppContext.BaseDirectory, ApplicationName = StaticAssetsName() });
        // Serve the Studio's files straight from the build output when running from a checkout (`dotnet run`). A published server carries them in
        // wwwroot instead and there is no manifest, so this does nothing there.
        builder.WebHost.UseStaticWebAssets();
        var options = ServerOptions.From(builder.Configuration);
        foreach (var dir in new[] { options.ModelsPath, options.OutputPath, options.InputPath, options.TempPath, options.CustomNodesPath }) Directory.CreateDirectory(dir);

        CheckpointCatalog.LoadJson(Path.Combine(options.ModelsPath, "checkpoints.json"));
        CheckpointCatalog.ScanFolder(options.ModelsPath);
        CheckpointCatalog.ScanCheckpointFiles(options.ModelsPath);
        CheckpointCatalog.ScanLoraFiles(options.ModelsPath);
        ModelFolders.Scan(options.ModelsPath);
        builder.Services.AddSingleton(options);
        builder.Services.AddSingleton(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly));
        builder.Services.AddSingleton(new OutputOptions { Directory = options.OutputPath, TempDirectory = options.TempPath });
        InputFiles.Directory = options.InputPath;
        // The GPU is only touched when the first ML node runs (resolving this singleton opens the accelerator).
        builder.Services.AddSingleton(_ => new DesktopModelSource(options.ModelsPath, MlRuntime.RepoFolders));
        builder.Services.AddSingleton(sp => new MlRuntime(sp.GetRequiredService<DesktopModelSource>())
            { ModelMemoryBytes = options.ModelMemoryGb > 0 ? (long)(options.ModelMemoryGb * 1e9) : null });
        builder.Services.AddSingleton<SpawnGen.Nodes.Core.IPictureEncoder>(sp => new SpawnGen.Nodes.ML.GpuPictureEncoder(sp)); // Save Image's PNG on the GPU
        builder.Services.AddSingleton<SpawnGen.Nodes.Core.IPictureDecoder>(sp => new SpawnGen.Nodes.ML.GpuPictureDecoder(sp)); // Load Image's decode on the GPU
        builder.Services.AddSingleton<EventHub>();
        builder.Services.AddSingleton(sp =>
        {
            // Models are kept by the library's manager when a budget is configured or the device reports its free memory: each prompt
            // leases what it uses (loader nodes run again and get the kept model), the leases end with the prompt, and a dropped model
            // takes the cached node outputs that may hold it with it.
            PromptQueue? queue = null;
            bool watching = false;
            string? savedSizes = null;
            MlRuntime Runtime()
            {
                var runtime = sp.GetRequiredService<MlRuntime>();
                if (!watching)
                {
                    watching = true;
                    runtime.ModelDropped += _ => queue?.DropModelResults();
                    // the sizes measured in earlier runs of the server: a known model keeps the others loaded on its first load
                    try { if (File.Exists(options.ModelSizesFile)) runtime.SeedModelSizes(savedSizes = File.ReadAllText(options.ModelSizesFile)); }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { Console.WriteLine("[models] reading " + options.ModelSizesFile + ": " + ex.Message); }
                }
                return runtime;
            }
            IReadOnlyList<string> lastRunModels = [];
            async Task EndPromptAsync()
            {
                var runtime = Runtime();
                lastRunModels = await runtime.EndPromptAsync();
                if (!runtime.KeepsModelsByBudget) return;
                var json = runtime.ModelSizesJson();
                if (json == savedSizes || json == "{}") return;
                try { await File.WriteAllTextAsync(options.ModelSizesFile, savedSizes = json); }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { Console.WriteLine("[models] writing " + options.ModelSizesFile + ": " + ex.Message); }
            }
            return queue = new PromptQueue(sp.GetRequiredService<NodeRegistry>(), sp, sp.GetRequiredService<EventHub>())
            {
                RunSucceeded = () => Runtime().PromptSucceeded(),
                // asked at the start of every prompt: the models it loads are tagged with its workflow (the Studio's tab)
                ReacquireModels = () => { var runtime = Runtime(); runtime.PromptTag = queue?.RunningWorkflow; return runtime.KeepsModelsByBudget; },
                AfterRun = EndPromptAsync,
                RunModels = () => lastRunModels,
            };
        });
        if (!string.IsNullOrWhiteSpace(options.HiveFolder))
        {
            builder.Services.AddSingleton<HiveService>();
            builder.Services.AddHostedService(sp => sp.GetRequiredService<HiveService>());
        }
        builder.Services.AddSingleton<HivePairings>();
        configure?.Invoke(builder);

        var app = builder.Build();
        CopyExamplePicture(app, options.InputPath);
        RegisterHostedModels(app);
        // ComfyUI answers every route both as /x and /api/x (its frontend uses /api/...): the prefix is taken off before routing.
        app.Use((context, next) =>
        {
            if (context.Request.Path.StartsWithSegments("/api", out var rest) && rest.HasValue) context.Request.Path = rest;
            return next(context);
        });
        app.UseRouting();
        app.UseWebSockets();
        // WebP, GIF and BMP for Load Image decode on the GPU (SpawnDev.Codecs); the accelerator opens on the first such picture.
        CodecsImages.Install(() => Task.FromResult(app.Services.GetRequiredService<MlRuntime>().Accelerator));
        CodecsAudio.Install(() => Task.FromResult(app.Services.GetRequiredService<MlRuntime>().Accelerator));
        var customNodes = CustomNodes.Load(app.Services.GetRequiredService<NodeRegistry>(), options.CustomNodesPath);
        var log = app.Services.GetRequiredService<ILoggerFactory>().CreateLogger("SpawnGen.CustomNodes");
        foreach (var pack in customNodes)
        {
            if (pack.Error is not null) log.LogWarning("Custom node pack {File} was not loaded: {Error}", pack.File, pack.Error);
            else log.LogInformation("Custom node pack {File}: {Nodes}", pack.File, string.Join(", ", pack.Nodes));
        }
        app.Services.GetRequiredService<ServerOptions>().LoadedCustomNodes = customNodes;
        MapApi(app);

        // The Studio (Blazor WebAssembly) is served from the same origin so it needs no CORS and no configuration.
        app.UseBlazorFrameworkFiles();
        app.UseStaticFiles(new StaticFileOptions { ContentTypeProvider = StaticTypes });
        app.MapFallbackToFile("index.html");
        return app;
    }

    static void MapApi(WebApplication app)
    {
        var queue = app.Services.GetRequiredService<PromptQueue>();
        var events = app.Services.GetRequiredService<EventHub>();
        var registry = app.Services.GetRequiredService<NodeRegistry>();
        var options = app.Services.GetRequiredService<ServerOptions>();
        UserData.Map(app, options);
        Templates.Map(app, options);

        app.MapGet("/object_info", () => Results.Content(ObjectInfo(registry).ToJsonString(), "application/json"));

        app.MapGet("/object_info/{node}", (string node) =>
            registry.GetSchema(node) is not null && ObjectInfo(registry)[node] is { } entry ? Results.Json(new JsonObject { [node] = entry.DeepClone() }) : Results.Json(new JsonObject()));

        // Small endpoints other ComfyUI clients poll: what models exist (by folder) and that there are no embeddings or server-side extensions.
        app.MapGet("/models", () => Results.Json(new[] { "checkpoints", "upscale_models", "vae", "loras", "controlnet", "embeddings" }));
        app.MapGet("/models/{folder}", (string folder) => Results.Json(folder switch
        {
            "checkpoints" => SpawnGen.Nodes.ML.CheckpointCatalog.Repos.Keys.OrderBy(k => k, StringComparer.Ordinal).ToArray(),
            "upscale_models" => SpawnGen.Nodes.ML.UpscaleModelLoader.Models(),
            _ => Array.Empty<string>(),
        }));
        // The model manager: what downloaded models take on disk, what is downloading now, and removing files.
        app.MapGet("/models/cache", async () =>
        {
            var source = app.Services.GetRequiredService<DesktopModelSource>();
            var files = (await source.Remote.Store.ListAsync()).Select(e => new SpawnGen.Runtime.CachedModelFile(e.Key, e.SizeBytes, e.Complete)).OrderByDescending(f => f.Size).ToList();
            var downloads = source.Remote.ActiveDownloads.Select(d => new SpawnGen.Runtime.ModelDownload(d.Key, d.BytesReceived, d.TotalBytes, d.BytesPerSecond)).ToList();
            return Results.Json(new SpawnGen.Runtime.ModelCacheInfo(files, files.Sum(f => f.Size), downloads));
        });
        app.MapDelete("/models/cache/{key}", async (string key) =>
        {
            await app.Services.GetRequiredService<DesktopModelSource>().Remote.Store.RemoveAsync(key);
            return Results.Ok();
        });
        app.MapPost("/models/cache/clear", async () =>
        {
            await app.Services.GetRequiredService<DesktopModelSource>().Remote.Store.ClearAsync();
            return Results.Ok();
        });
        // ComfyUI's /internal/files/{type}: the files directly in the output, input or temp folder, newest first, as annotated names (Load Image (from Outputs)).
        var resultFiles = new DiskResultStore(app.Services.GetRequiredService<OutputOptions>());
        OutputFiles.Lister = () => [.. resultFiles.FilesNewestFirst("output").Select(n => n + " [output]")];
        app.MapGet("/internal/files/{type}", (string type) => type switch
        {
            "output" or "temp" => Results.Json(resultFiles.FilesNewestFirst(type).Select(n => $"{n} [{type}]")),
            "input" => Results.Json(StorePaths.FilesNewestFirst(options.InputPath).Select(n => $"{n} [input]")),
            _ => Results.Json(new { error = "Invalid directory type" }, statusCode: 400),
        });
        app.MapGet("/embeddings", () => Results.Json(Array.Empty<string>()));
        app.MapGet("/extensions", () => Results.Json(Array.Empty<string>()));
        // SpawnGen's own: a workflow (tab) was closed; the idle models only it used are dropped (nothing without a memory budget).
        app.MapPost("/spawngen/release", async (string workflow) =>
            Results.Json(new { dropped = await app.Services.GetRequiredService<MlRuntime>().ReleaseWorkflowAsync(workflow) }));
        app.MapPost("/free", () => Results.Ok()); // models stay loaded: this server frees them when it stops
        HivePairings.Map(app);
        app.MapGet("/system_stats", () => Results.Json(new
        {
            system = new { os = Environment.OSVersion.Platform.ToString(), spawngen_version = typeof(ServerApp).Assembly.GetName().Version?.ToString() ?? "0" },
            devices = Array.Empty<object>(),
            custom_nodes = options.LoadedCustomNodes.Select(p => new { file = Path.GetFileName(p.File), nodes = p.Nodes, error = p.Error }),
        }));

        app.MapPost("/prompt", async (HttpRequest request) =>
        {
            JsonObject? body;
            try { body = await JsonNode.ParseAsync(request.Body) as JsonObject; }
            catch (JsonException ex) { return Results.Json(Error("invalid_json", ex.Message), statusCode: 400); }
            if (body?["prompt"] is not JsonObject promptJson)
                return Results.Json(Error("no_prompt", "No prompt provided"), statusCode: 400);

            PromptGraph graph;
            try { graph = PromptJson.Parse(promptJson.ToJsonString()); }
            catch (Exception ex) when (ex is JsonException or InvalidDataException or FormatException)
            {
                return Results.Json(Error("invalid_prompt", ex.Message), statusCode: 400);
            }

            try
            {
                // ComfyUI clients send the editor's workflow as extra_data.extra_pnginfo.workflow; Save Image embeds it in the PNG.
                Dictionary<string, string>? extra = null;
                if (body["extra_data"]?["extra_pnginfo"] is JsonObject pnginfo)
                    extra = pnginfo.Where(kv => kv.Value is not null).ToDictionary(kv => kv.Key, kv => kv.Value is JsonValue v && v.TryGetValue<string>(out var s) ? s : kv.Value!.ToJsonString());
                // ComfyUI's frontend sends its preview setting as extra_data.preview_method (auto, latent2rgb, taesd, none, default).
                var item = queue.Enqueue(graph, (string?)body["client_id"], extra, front: (bool?)body["front"] == true,
                    previewMethod: body["extra_data"]?["preview_method"] is JsonValue pm && pm.TryGetValue<string>(out var method) ? method : null,
                    targets: Targets(body["partial_execution_targets"]), extraData: body["extra_data"] as JsonObject);
                // Output nodes left out (what they need does not validate) are reported while the rest runs, as ComfyUI does.
                return Results.Json(new JsonObject { ["prompt_id"] = item.Id, ["number"] = item.Number, ["node_errors"] = NodeErrors(item.Skipped, graph) });
            }
            catch (PromptValidationException ex) when (ex.Result.Errors is [{ Code: PromptAdmission.NoOutputsCode }])
            {
                return Results.Json(Error(PromptAdmission.NoOutputsCode, "Prompt has no outputs"), statusCode: 400);
            }
            catch (PromptValidationException ex)
            {
                return Results.Content(ValidationFailure(ex.Result, graph, ex.Failures).ToJsonString(), "application/json", statusCode: 400);
            }
        });

        app.MapGet("/prompt", () => Results.Json(new { exec_info = new { queue_remaining = queue.Remaining } }));

        app.MapGet("/queue", () =>
        {
            var (running, pending) = queue.Snapshot();
            return Results.Content(new JsonObject
            {
                ["queue_running"] = new JsonArray(running is null ? [] : [QueueItem(running)]),
                ["queue_pending"] = new JsonArray(pending.Select(p => (JsonNode)QueueItem(p)).ToArray()),
            }.ToJsonString(), "application/json");
        });

        app.MapPost("/queue", async (HttpRequest request) =>
        {
            var body = await JsonNode.ParseAsync(request.Body) as JsonObject;
            if ((bool?)body?["clear"] == true) queue.Remove(_ => true);
            if (body?["delete"] is JsonArray ids)
            {
                var set = ids.Select(i => (string?)i).Where(i => i is not null).ToHashSet();
                queue.Remove(p => set.Contains(p.Id));
            }
            return Results.Ok();
        });

        app.MapPost("/interrupt", () => { queue.Interrupt(); return Results.Ok(); });

        // ComfyUI's max_items: the latest that many runs, oldest of them first.
        app.MapGet("/history", (int? max_items) =>
        {
            var all = queue.History;
            return Results.Content(HistoryJson(max_items is > 0 and var n && n < all.Count ? all.Skip(all.Count - n) : all).ToJsonString(), "application/json");
        });
        app.MapGet("/history/{id}", (string id) =>
            queue.FindHistory(id) is { } h ? Results.Content(HistoryJson([h]).ToJsonString(), "application/json") : Results.Json(new JsonObject()));
        app.MapPost("/history", async (HttpRequest request) =>
        {
            if (await JsonNode.ParseAsync(request.Body) is JsonObject body && (bool?)body["clear"] == true) queue.ClearHistory();
            return Results.Ok();
        });

        app.MapGet("/view", (string filename, string? subfolder, string? type) =>
        {
            var root = (type ?? "output") switch { "output" => options.OutputPath, "input" => options.InputPath, "temp" => options.TempPath, _ => null };
            if (root is null) return Results.BadRequest("type must be output, input or temp");
            var path = SafePath(root, subfolder, filename);
            if (path is null || !File.Exists(path)) return Results.NotFound();
            return Results.File(path, ContentType(path));
        });

        app.MapPost("/upload/image", async (HttpRequest request) =>
        {
            if (!request.HasFormContentType) return Results.BadRequest("multipart form data expected");
            var form = await request.ReadFormAsync();
            if (form.Files["image"] is not { } file) return Results.BadRequest("no 'image' file");
            var name = Path.GetFileName(file.FileName);
            if (!ImageDecoder.IsSupportedName(name) && !AudioFiles.LoadableExtensions.Any(e => name.EndsWith(e, StringComparison.OrdinalIgnoreCase))
                && !LoadVideo.Extensions.Any(e => name.EndsWith(e, StringComparison.OrdinalIgnoreCase)) && !name.EndsWith(".latent", StringComparison.OrdinalIgnoreCase)
                && !Load3DAdvanced.Extensions.Any(e => name.EndsWith(e, StringComparison.OrdinalIgnoreCase)))
                return Results.BadRequest("only PNG, JPEG, WebP, GIF and BMP pictures, WAV and FLAC sound, videos, 3D models and .latent files can be loaded for now");
            // ComfyUI's form fields: type (input, the default; output; temp) and subfolder say where the file goes (a node with image_folder "output" uploads there).
            var type = string.IsNullOrEmpty(form["type"]) ? "input" : form["type"].ToString();
            var root = type switch { "input" => options.InputPath, "output" => options.OutputPath, "temp" => options.TempPath, _ => null };
            if (root is null) return Results.BadRequest("type must be input, output or temp");
            var subfolder = form["subfolder"].ToString();
            if (SafePath(root, subfolder, name) is not { } target) return Results.BadRequest("the subfolder leaves the folder");
            // A taken name, measured with ComfyUI's /upload/image (2026-11-20): a file with the same BYTES there is reused (nothing written;
            // the same pixels in other bytes count as different), else "name (1).ext", "name (2).ext" ... until a name holds the same bytes
            // or is free; overwrite=true replaces the file. The same for every type and file kind.
            if ((string?)form["overwrite"] != "true")
            {
                string stem = Path.GetFileNameWithoutExtension(name), ext = Path.GetExtension(name);
                for (int i = 1; File.Exists(target); i++)
                {
                    if (await SameBytesAsync(target, file)) return Results.Json(new { name, subfolder, type });
                    target = SafePath(root, subfolder, name = $"{stem} ({i}){ext}")!;
                }
            }
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            await using (var output = File.Create(target)) await file.CopyToAsync(output);
            return Results.Json(new { name, subfolder, type });
        });

        app.Map("/ws", async (HttpContext context) =>
        {
            if (!context.WebSockets.IsWebSocketRequest) return Results.BadRequest("websocket expected");
            using var socket = await context.WebSockets.AcceptWebSocketAsync();
            var clientId = context.Request.Query["clientId"].ToString();
            await events.ServeAsync(socket, clientId, queue.StatusEvent, context.RequestAborted);
            return Results.Empty;
        });
    }

    // ---- JSON shapes (ComfyUI's) ----

    static JsonObject Error(string type, string message) =>
        new() { ["error"] = new JsonObject { ["type"] = type, ["message"] = message, ["details"] = "", ["extra_info"] = new JsonObject() }, ["node_errors"] = new JsonObject() };

    /// <summary>ComfyUI's partial_execution_targets: a list of node ids (a single id is taken as a list of one); null when absent.</summary>
    static IReadOnlyList<string>? Targets(JsonNode? node) => node switch
    {
        JsonArray list => list.Select(t => t is JsonValue v && v.TryGetValue<string>(out var id) ? id : t is JsonValue n && n.TryGetValue<long>(out var number) ? number.ToString() : null)
            .OfType<string>().ToList(),
        JsonValue v when v.TryGetValue<string>(out var id) => [id],
        _ => null,
    };

    /// <summary>
    /// ComfyUI's node_errors: per node with errors, its errors, the output nodes they stop (dependent_outputs) and its class. Built from each
    /// failed output's own check, so an error shared by two outputs lists both.
    /// </summary>
    static JsonObject NodeErrors(IReadOnlyList<OutputFailure> failures, PromptGraph graph, IReadOnlyList<ValidationError>? errorsWithoutOutputs = null)
    {
        var byNode = new Dictionary<string, (List<ValidationError> Errors, List<string> Outputs)>(StringComparer.Ordinal);
        void Add(ValidationError e, string? output)
        {
            var key = e.NodeId ?? "";
            if (!byNode.TryGetValue(key, out var entry)) byNode[key] = entry = ([], []);
            if (!entry.Errors.Contains(e)) entry.Errors.Add(e);
            if (output is not null && !entry.Outputs.Contains(output)) entry.Outputs.Add(output);
        }
        foreach (var f in failures)
            foreach (var e in f.Result.Errors) Add(e, f.OutputId);
        foreach (var e in errorsWithoutOutputs ?? []) Add(e, null);
        var nodeErrors = new JsonObject();
        foreach (var (key, (errors, outputs)) in byNode)
        {
            var list = new JsonArray();
            foreach (var e in errors)
                list.Add(new JsonObject { ["type"] = e.Code, ["message"] = e.Message, ["details"] = e.Input ?? "", ["extra_info"] = new JsonObject { ["input_name"] = e.Input } });
            nodeErrors[key] = new JsonObject
            {
                ["errors"] = list, ["dependent_outputs"] = new JsonArray(outputs.Select(o => (JsonNode)o).ToArray()),
                ["class_type"] = key.Length > 0 && graph.Nodes.TryGetValue(key, out var n) ? n.ClassType : null,
            };
        }
        return nodeErrors;
    }

    static JsonObject ValidationFailure(ValidationResult result, PromptGraph graph, IReadOnlyList<OutputFailure>? failures = null)
    {
        var nodeErrors = failures is { Count: > 0 } ? NodeErrors(failures, graph) : NodeErrors([], graph, result.Errors);
        var first = result.Errors.FirstOrDefault();
        return new JsonObject
        {
            ["error"] = new JsonObject
            {
                ["type"] = "prompt_outputs_failed_validation", ["message"] = "Prompt outputs failed validation",
                ["details"] = first is null ? "" : first.Message, ["extra_info"] = new JsonObject(),
            },
            ["node_errors"] = nodeErrors,
        };
    }

    /// <summary>A queue item as ComfyUI lists it: [number, id, prompt, extra_data, outputs to execute].</summary>
    static JsonArray QueueItem(QueuedPrompt p) =>
        new(p.Number, p.Id, JsonNode.Parse(PromptJson.ToJson(p.Graph)), p.ExtraData.DeepClone(), new JsonArray([.. p.Outputs.Select(o => (JsonNode)o)]));

    static JsonObject HistoryJson(IEnumerable<HistoryEntry> entries)
    {
        var root = new JsonObject();
        foreach (var h in entries)
        {
            var outputs = new JsonObject();
            foreach (var (node, output) in h.Outputs) outputs[node] = output.DeepClone();
            root[h.Id] = new JsonObject
            {
                ["prompt"] = new JsonArray(h.Number, h.Id, JsonNode.Parse(PromptJson.ToJson(h.Graph)), h.ExtraData.DeepClone(),
                    new JsonArray([.. h.OutputNodes.Select(o => (JsonNode)o)])),
                ["outputs"] = outputs,
                ["status"] = new JsonObject
                {
                    ["status_str"] = h.Status == "success" ? "success" : "error", ["completed"] = h.Status == "success",
                    ["messages"] = new JsonArray([.. h.Messages.Select(m => (JsonNode)new JsonArray(m.Event, m.Data.DeepClone()))]),
                },
                ["meta"] = new JsonObject([.. h.Outputs.Keys.Select(node => new KeyValuePair<string, JsonNode?>(node, new JsonObject
                {
                    ["node_id"] = node, ["display_node"] = node, ["parent_node"] = null, ["real_node_id"] = node,
                }))]),
            };
        }
        return root;
    }

    /// <summary>The node catalogue in ComfyUI's <c>object_info</c> format, so tools that read it (and the Studio) know every node's sockets and widgets.</summary>
    public static JsonObject ObjectInfo(NodeRegistry registry)
    {
        var root = new JsonObject();
        foreach (var s in registry.Schemas.OrderBy(s => s.Id))
        {
            JsonObject required = [], optional = [];
            JsonArray requiredOrder = [], optionalOrder = [];
            foreach (var i in s.Inputs)
            {
                (i.ListedAsRequired ? requiredOrder : optionalOrder).Add(i.Name);
                (i.ListedAsRequired ? required : optional)[i.Name] = InputEntry(i);
            }
            var input = new JsonObject { ["required"] = required };
            var inputOrder = new JsonObject { ["required"] = requiredOrder };
            if (optional.Count > 0) { input["optional"] = optional; inputOrder["optional"] = optionalOrder; }
            root[s.Id] = new JsonObject
            {
                ["input"] = input,
                ["input_order"] = inputOrder,
                ["input_is_list"] = s.InputIsList,
                ["output"] = new JsonArray(s.Outputs.Select(o => (JsonNode)(o.MatchTemplate is null ? o.Type.Name : MatchTypeName)).ToArray()),
                ["output_is_list"] = new JsonArray(s.Outputs.Select(o => (JsonNode)o.IsList).ToArray()),
                ["output_name"] = new JsonArray(s.Outputs.Select(o => (JsonNode)o.Name).ToArray()),
                ["output_matchtypes"] = s.Outputs.Any(o => o.MatchTemplate is not null) ? new JsonArray(s.Outputs.Select(o => (JsonNode?)o.MatchTemplate).ToArray()) : null,
                ["name"] = s.Id, ["display_name"] = s.DisplayName, ["description"] = s.Description ?? "",
                ["category"] = s.Category, ["output_node"] = s.IsOutputNode, ["has_intermediate_output"] = s.HasIntermediateOutput, ["dev_only"] = s.DevOnly,
            };
        }
        return root;
    }

    /// <summary>ComfyUI's type name for a MatchType socket; its config carries the template.</summary>
    const string MatchTypeName = "COMFY_MATCHTYPE_V3";

    static JsonArray InputEntry(InputSpec i)
    {
        var config = new JsonObject();
        if (i.Lazy) config["lazy"] = true;
        if (i.ForceInput) config["forceInput"] = true;
        if (i.Group is { } group) { config["autogrow_group"] = group; config["autogrow_min"] = i.GroupMin; }
        if (i.DynamicParent is { } parent) { config["dynamic_parent"] = parent; config["dynamic_options"] = new JsonArray(i.DynamicOptions.Select(o => (JsonNode)o).ToArray()); }
        if (i.Variants is { } variants)
        {
            // Per option, the entry the input has when that option brings it (its own choices, default and tooltip).
            var byOption = new JsonObject();
            foreach (var (option, v) in variants)
                byOption[option] = InputEntry(i with { Widget = v.Widget, Tooltip = v.Tooltip, Variants = null, DynamicParent = null });
            config["dynamic_variants"] = byOption;
        }
        if (i.MatchTemplate is { } template)
        {
            config["template"] = new JsonObject { ["template_id"] = template, ["allowed_types"] = i.Type.Name };
            return new JsonArray(MatchTypeName, config);
        }
        if (i.StatedDefault is { } stated) config["default"] = JsonLiteral.ToNode(stated);
        if (i.Tooltip is { Length: > 0 } tooltip) config["tooltip"] = tooltip;
        if (i.Widget is not { } w) return config.Count > 0 ? new JsonArray(i.Type.Name, config) : new JsonArray(i.Type.Name);
        if (w.Default is { } d)
            config["default"] = w.Kind == WidgetKind.Json ? JsonLiteral.ToNode(d) : JsonSerializer.SerializeToNode(w.Kind == WidgetKind.Combo && d is string text ? w.OptionValue(text) : d);
        if (w.WidgetType is { } widgetType) config["widgetType"] = widgetType;
        if (w.HiddenStated) config["hidden"] = true;
        if (w.Socketless is { } socketless) config["socketless"] = socketless;
        if (w.Min is { } min) config["min"] = min;
        if (w.Max is { } max) config["max"] = max;
        if (w.Step is { } step) config["step"] = step;
        if (w.Multiline) config["multiline"] = true;
        if (w.Upload is { } upload) config[upload + "_upload"] = true;
        if (w.UploadFolder is { } folder) config["image_folder"] = folder;
        if (w.Kind == WidgetKind.Color) config["socketless"] = true;
        return w.Kind switch
        {
            WidgetKind.Combo => new JsonArray(new JsonArray(w.ResolveOptions().Select(o => JsonSerializer.SerializeToNode(w.OptionValue(o))).ToArray()), config),
            _ => new JsonArray(i.Type.Name, config),
        };
    }

    /// <summary>
    /// The application name the static web assets manifest is found by (<c>{name}.staticwebassets.runtime.json</c>): the running app's own when it
    /// has one, else the server's (a host such as the test runner, whose own name has no manifest, still serves the Studio's files from a checkout).
    /// </summary>
    static string? StaticAssetsName()
    {
        var entry = System.Reflection.Assembly.GetEntryAssembly()?.GetName().Name;
        var server = typeof(ServerApp).Assembly.GetName().Name!;
        bool Has(string? name) => name is not null && File.Exists(Path.Combine(AppContext.BaseDirectory, name + ".staticwebassets.runtime.json"));
        return Has(entry) || !Has(server) ? entry : server;
    }

    // ---- files ----

    /// <summary>
    /// The examples' Load Image pictures (ComfyUI ships input/example.png the same way): the Studio's examples/example.png and example_inpaint.png
    /// (example.png with the coat transparent, the Inpainting example's mask; made with FLUX.2 Klein 4B, Apache-2.0; see docs/EXAMPLE-PICTURE.md)
    /// are put in the input folder when it has no file of that name. A file of that name already there is kept.
    /// </summary>
    static void RegisterHostedModels(WebApplication app)
    {
        // The model files ComfyUI's templates name, fetched from Hugging Face on first use (HostedModels); files in the models folder win.
        if (app.Environment.WebRootFileProvider.GetFileInfo("model-catalog.json") is not { Exists: true } catalog) return;
        using var reader = new StreamReader(catalog.CreateReadStream());
        try { Console.WriteLine($"[models] {HostedModels.LoadJson(reader.ReadToEnd())} hosted model files listed (model-catalog.json)"); }
        catch (System.Text.Json.JsonException ex) { Console.WriteLine("[models] model-catalog.json could not be read: " + ex.Message); }
    }

    static void CopyExamplePicture(WebApplication app, string inputPath)
    {
        foreach (var name in new[] { "example.png", "example_inpaint.png", "example_castle.glb" })
        {
            var target = Path.Combine(inputPath, name);
            if (File.Exists(target) || app.Environment.WebRootFileProvider.GetFileInfo("examples/" + name) is not { Exists: true } example) continue;
            using var from = example.CreateReadStream();
            using var to = File.Create(target);
            from.CopyTo(to);
        }
    }

    /// <summary>Whether the file on disk holds exactly the uploaded bytes (length first, then both streamed: a video is not read into memory).</summary>
    static async Task<bool> SameBytesAsync(string path, IFormFile upload)
    {
        if (new FileInfo(path).Length != upload.Length) return false;
        await using var disk = File.OpenRead(path);
        await using var sent = upload.OpenReadStream();
        var a = new byte[81920]; var b = new byte[81920];
        while (true)
        {
            int n = await disk.ReadAtLeastAsync(a, a.Length, throwOnEndOfStream: false);
            int m = await sent.ReadAtLeastAsync(b, b.Length, throwOnEndOfStream: false);
            if (n != m || !a.AsSpan(0, n).SequenceEqual(b.AsSpan(0, m))) return false;
            if (n == 0) return true;
        }
    }

    /// <summary>The file under <paramref name="root"/>, or null when the request tries to leave it (a path-traversal attempt).</summary>
    internal static string? SafePath(string root, string? subfolder, string filename)
    {
        if (string.IsNullOrEmpty(filename) || filename != Path.GetFileName(filename)) return null;
        var rootFull = Path.GetFullPath(root);
        var full = Path.GetFullPath(Path.Combine(rootFull, subfolder ?? "", filename));
        return full.StartsWith(rootFull + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) ? full : null;
    }

    /// <summary>ASP.NET answers 404 for a file whose type it does not know: the types of the Studio's own files that its list lacks.</summary>
    public static readonly Microsoft.AspNetCore.StaticFiles.FileExtensionContentTypeProvider StaticTypes = new() { Mappings = { [".glb"] = "model/gltf-binary", [".gltf"] = "model/gltf+json" } };

    static string ContentType(string path) => Path.GetExtension(path).ToLowerInvariant() switch
    {
        ".png" => "image/png", ".jpg" or ".jpeg" => "image/jpeg", ".webp" => "image/webp", ".gif" => "image/gif", ".bmp" => "image/bmp", ".wav" => "audio/wav", ".flac" => "audio/flac", ".mp3" => "audio/mpeg", ".opus" => "audio/ogg", ".glb" => "model/gltf-binary",
        ".mp4" or ".m4v" => "video/mp4", ".webm" => "video/webm", ".mkv" => "video/x-matroska", ".mov" => "video/quicktime", ".ivf" => "video/x-ivf", ".ogv" => "video/ogg", ".avi" => "video/x-msvideo", ".mpeg" or ".mpg" => "video/mpeg", ".3gp" => "video/3gpp", ".wmv" => "video/x-ms-wmv", _ => "application/octet-stream",
    };
}
