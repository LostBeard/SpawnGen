using System.Reflection;

namespace SpawnGen.Studio;

/// <summary>
/// Which build of the Studio this is: the commit and UTC build time (constants generated at build time, see SpawnGen.Studio.csproj's
/// SpawnGenBuildInfo target) and the versions of the libraries that do the work. Settings shows it with a Copy button, and the page logs it at
/// startup and sets it as window.spawngenBuild (TJ 2026-12-12: so an issue report can say which build it was, and a live check which build is
/// deployed).
/// </summary>
static partial class BuildInfo
{
    /// <summary>"1d93fcf, built 2026-12-12 06:40 UTC".</summary>
    public static string Summary => $"{Commit}, built {BuiltUtc} UTC";

    /// <summary>The libraries' versions, "SpawnDev.ILGPU.ML 5.8.65, SpawnDev.ILGPU 5.4.74, ...".</summary>
    public static string Libraries => string.Join(", ", new[]
    {
        typeof(SpawnDev.ILGPU.ML.InferenceSession).Assembly,
        typeof(SpawnDev.ILGPU.PersistentShaderCache).Assembly,
        typeof(SpawnDev.Codecs.Images.WebP.WebPLosslessEncoderGpu).Assembly,
        typeof(SpawnDev.SpawnJS.SpawnJSRuntime).Assembly,
        typeof(SpawnDev.SpawnJS.RazorRenderer.IServiceCollectionExtensions).Assembly,
    }.Select(a => $"{a.GetName().Name} {Version(a)}"));

    static string Version(Assembly assembly) =>
        assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0]
        ?? assembly.GetName().Version?.ToString() ?? "?";

    /// <summary>The text Copy puts on the clipboard: the build, the libraries and the browser.</summary>
    public static string Report(string? userAgent) =>
        string.Join('\n', new[] { $"SpawnGen Studio {Summary}", Libraries, userAgent ?? "" }.Where(line => line.Length > 0));
}
