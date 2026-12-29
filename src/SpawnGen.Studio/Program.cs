using SpawnDev;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.RazorRenderer;
using SpawnDev.SpawnJS.WebWorkers;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;
using SpawnGen.Studio;

// No Blazor JS runtime (TJ 2026-12-10): SpawnJS's app host, the components rendered by SpawnDev.SpawnJS.RazorRenderer, the app booted
// by SpawnDev.SpawnJS.WebWorkers' bundle (main.classic.js) so a worker can boot it the same way, without a faux DOM.
var builder = SpawnJSAppBuilder.CreateDefault(args, out var JS);
if (JS.IsWindow) builder.RootComponents.Add<App>("#app");   // a worker is this app without a page (Run/EngineWorker.cs)
builder.Services.AddRazorRenderer();
builder.Services.AddWebWorkerService();

// The node types the editor offers: everything marked [Node] in the node assemblies. A node pack is one more AddAssembly.
builder.Services.AddSingleton(new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly));

// one page, one of each (Blazor's per-circuit "scoped" was the same thing in a browser)
builder.Services.AddSingleton(_ => new HttpClient { BaseAddress = new Uri(JS.AppBaseUri) });
builder.Services.AddSingleton<SpawnGen.Studio.Run.ServerClient>();
builder.Services.AddSingleton<SpawnGen.Studio.Run.BrowserEngine>();
builder.Services.AddSingleton<SpawnGen.Studio.Run.WorkerEngine>();
builder.Services.AddSingleton<SpawnGen.Studio.Run.IEngineWorker, SpawnGen.Studio.Run.EngineWorkerHost>();
// the tab that holds this browser's hive membership (SpawnDev.Hive; one per origin, by the Web Lock "spawngen-hive")
builder.Services.AddSingleton(sp => new SpawnDev.Hive.Membership.HiveTabLeadership("spawngen-hive", sp.GetRequiredService<SpawnJSRuntime>()));
builder.Services.AddSingleton<SpawnGen.Studio.Run.WorkerHiveEngine>();
builder.Services.AddSingleton<SpawnGen.Studio.Run.IHivePage>(sp => sp.GetRequiredService<SpawnGen.Studio.Run.WorkerHiveEngine>());
builder.Services.AddSingleton<SpawnGen.Studio.Run.BrowserHive>();

// which build this is, in the console and on window.spawngenBuild (issue reports, live checks: TJ 2026-12-12)
Console.WriteLine($"[spawngen] build {SpawnGen.Studio.BuildInfo.Summary}; {SpawnGen.Studio.BuildInfo.Libraries}");
try { JS.Set("spawngenBuild", SpawnGen.Studio.BuildInfo.Summary); } catch (Exception) { }
await builder.Build().RunAsync();
