using System.Text.Json.Nodes;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// Every node type a shipped Example uses is a registered node (2026-12-10: a class inserted between LtxVideo's [Node] attribute and the
/// class took the attribute, LtxVideo dropped out of the registry, and the LTX Example opened as "LtxVideo (missing)"; the settings
/// harness skips unregistered types, so no unit test noticed).
/// </summary>
public class ExamplesUseRegisteredNodesTests
{
    [Test]
    public void Every_example_node_type_is_registered()
    {
        var repo = new DirectoryInfo(TestContext.CurrentContext.TestDirectory);
        while (!File.Exists(Path.Combine(repo.FullName, "SpawnGen.slnx"))) repo = repo.Parent!;
        var examples = Path.Combine(repo.FullName, "src", "SpawnGen.Studio", "wwwroot", "examples");
        var registry = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly);
        var missing = new List<string>();
        int checkedTypes = 0;
        foreach (var entry in JsonNode.Parse(File.ReadAllText(Path.Combine(examples, "index.json")))!.AsArray().OfType<JsonObject>())
        {
            var file = (string)entry["file"]!;
            foreach (var (id, node) in JsonNode.Parse(File.ReadAllText(Path.Combine(examples, file)))!.AsObject())
            {
                var type = (string?)node?["class_type"];
                if (type is null) continue;
                checkedTypes++;
                if (registry.GetSchema(type) is null) missing.Add($"{file} node {id}: {type}");
            }
        }
        TestContext.Out.WriteLine($"{checkedTypes} example nodes checked");
        Assert.That(missing, Is.Empty, "node types the Examples use that are not registered");
    }
}
