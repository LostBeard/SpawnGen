using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnGen.Studio.Run;

/// <summary>What the browser gives a page and not its workers: localStorage, and asking for storage it will not clear.</summary>
public static class PageStorage
{
    const string ModelSizesKey = "spawngen.modelsizes";
    static bool _asked;

    /// <summary>The model sizes measured in earlier sessions (MlRuntime.ModelSizesJson), null when there are none or they cannot be read.</summary>
    public static string? ModelSizes(SpawnJSRuntime js)
    {
        try
        {
            using var storage = js.Get<Storage>("localStorage");
            return storage.GetItem(ModelSizesKey);
        }
        catch (Exception ex) { Console.WriteLine("[models] reading the saved model sizes: " + ex.Message); return null; }
    }

    public static void SaveModelSizes(SpawnJSRuntime js, string json)
    {
        try
        {
            using var storage = js.Get<Storage>("localStorage");
            storage.SetItem(ModelSizesKey, json);
        }
        catch (Exception ex) { Console.WriteLine("[models] saving the model sizes: " + ex.Message); }
    }

    /// <summary>Asks the browser, once a page, not to clear this site's storage when the disk runs low; it covers what a worker stores too. Without it Chrome
    /// emptied the model cache of a running page in the middle of a row of examples (2026-11-24), and every later model load failed.</summary>
    public static async Task AskToKeepAsync(SpawnJSRuntime js)
    {
        if (_asked) return;
        _asked = true;
        try
        {
            using var navigator = js.Get<Navigator>("navigator");
            using var storage = navigator.Storage;
            if (storage is null) return;
            bool persistent = await storage.Persisted() || await storage.Persist();
            Console.WriteLine(persistent
                ? "[models] this site's storage is persistent: the browser keeps downloaded models"
                : "[models] the browser did not make this site's storage persistent: it may clear downloaded models when the disk runs low");
        }
        catch (Exception ex) { Console.WriteLine("[models] asking for persistent storage: " + ex.Message); }
    }
}
