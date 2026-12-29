using SpawnGen.Server;

namespace SpawnGen.Server.Tests;

public class StaticFilesTests
{
    /// <summary>
    /// The desktop app delivers every file the Studio ships: ASP.NET answers 404 for a type it does not know, so the 3D example's castle (.glb) was missing
    /// there while the website had it (found 2026-12-29 by the hive's offload drive).
    /// </summary>
    [Test]
    public void The_server_knows_the_type_of_every_file_the_Studio_ships()
    {
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !Directory.Exists(Path.Combine(root.FullName, "src", "SpawnGen.Studio", "wwwroot"))) root = root.Parent;
        Assert.That(root, Is.Not.Null, "the repository's folder");
        var files = Directory.GetFiles(Path.Combine(root!.FullName, "src", "SpawnGen.Studio", "wwwroot"), "*", SearchOption.AllDirectories);
        Assert.That(files, Has.Some.EndsWith(".glb"));
        Assert.That(files.Where(f => !ServerApp.StaticTypes.TryGetContentType(f, out _)).Select(Path.GetFileName), Is.Empty);
    }
}
