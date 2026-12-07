using System.Text.Json;
using System.Text.Json.Nodes;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// The settings the Examples are tested with besides their defaults (TJ, 2026-12-07: "What is the point in offering options when changing from
/// defaults breaks so easily? ... our testing harness is not testing non-defaults"). tools/studio-browser-test/example-variants.json is made here
/// from the real node registry and the shipped Examples: every option of every choice widget and both values of every switch, each once, on the
/// first Example that has that node (the Examples list starts with the cheapest), plus the hand-picked large settings of
/// example-variants-large.json. drive-example-variants.js runs them all in Chrome on the real GPU. Model-file and upload pickers are not
/// varied (another checkpoint is another download, not a setting).
/// </summary>
public class ExampleVariantsTests
{
    static DirectoryInfo Repo()
    {
        var d = new DirectoryInfo(TestContext.CurrentContext.TestDirectory);
        while (d is not null && !File.Exists(Path.Combine(d.FullName, "SpawnGen.slnx"))) d = d.Parent;
        return d ?? throw new InvalidOperationException("SpawnGen.slnx not found above the test folder.");
    }

    static readonly string[] Skip = ["filename_prefix", "text", "prompt", "caption", "seed", "noise_seed", "control_after_generate"];

    public static JsonObject Generate(string repo)
    {
        var registry = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly);
        var examplesDir = Path.Combine(repo, "src", "SpawnGen.Studio", "wwwroot", "examples");
        var index = JsonNode.Parse(File.ReadAllText(Path.Combine(examplesDir, "index.json")))!.AsArray();
        var seen = new HashSet<(string, string, string)>();
        var variants = new JsonArray();
        foreach (var entry in index.OfType<JsonObject>())
        {
            string file = (string)entry["file"]!, name = (string)entry["name"]!;
            var prompt = JsonNode.Parse(File.ReadAllText(Path.Combine(examplesDir, file)))!.AsObject();
            foreach (var (id, nodeJson) in prompt)
            {
                string type = (string)nodeJson!["class_type"]!;
                if (registry.GetSchema(type) is not { } schema) continue;
                foreach (var input in schema.Inputs)
                {
                    if (input.Widget is not { } w || Skip.Contains(input.Name) || w.Upload is not null) continue;
                    var current = nodeJson["inputs"]?[input.Name];
                    if (current is JsonArray) continue;   // linked
                    // an input of a dynamic combo's options (Save Audio (Advanced)'s format.quality): every choice of every option that has it,
                    // each with that option chosen (2026-12-07: quality 320k under flac changed nothing, and opus's own choices were never tried)
                    if (input.DynamicParent is { } parent && input.Variants is { } byOption)
                    {
                        foreach (var (option, variant) in byOption)
                            foreach (var choice in variant.Widget?.ResolveOptions() ?? [])
                            {
                                if (Equals(choice, variant.Widget?.Default?.ToString()) || !seen.Add((type, input.Name, option + "/" + choice))) continue;
                                variants.Add(new JsonObject
                                {
                                    ["example"] = file, ["example_name"] = name, ["name"] = $"{type}.{parent} = \"{option}\", {input.Name} = \"{choice}\"",
                                    ["set"] = new JsonObject { [id] = new JsonObject { [parent] = option, [input.Name] = choice } },
                                });
                            }
                        continue;
                    }
                    IEnumerable<JsonNode?> others;
                    if (w.Kind == WidgetKind.Boolean)
                    {
                        bool value = current?.GetValueKind() == JsonValueKind.True || (current is null && w.Default is true);
                        others = [JsonValue.Create(!value)];
                    }
                    else if (w.ResolveOptions() is { Count: > 1 } options)
                    {
                        // a model file is not a setting (another checkpoint is another download)
                        if (options.Any(o => ModelFolders.Resolve(o).Any() || CheckpointCatalog.Repos.ContainsKey(o))) continue;
                        string value = current?.GetValue<object>()?.ToString() ?? w.Default?.ToString() ?? "";
                        others = options.Where(o => o != value).Select(o => (JsonNode?)JsonValue.Create(o));
                    }
                    else continue;
                    foreach (var v in others)
                    {
                        if (!seen.Add((type, input.Name, v!.ToJsonString()))) continue;
                        var set = new JsonObject { [input.Name] = v.DeepClone() };
                        variants.Add(new JsonObject
                        {
                            ["example"] = file, ["example_name"] = name, ["name"] = $"{type}.{input.Name} = {v.ToJsonString()}",
                            ["set"] = new JsonObject { [id] = set },
                        });
                    }
                }
            }
        }
        // the hand-picked large settings, checked against the schema (an input that does not exist or a value out of range fails here)
        var large = JsonNode.Parse(File.ReadAllText(Path.Combine(repo, "tools", "studio-browser-test", "example-variants-large.json")))!["large"]!.AsArray();
        foreach (var l in large.OfType<JsonObject>())
        {
            string file = (string)l["example"]!;
            var prompt = JsonNode.Parse(File.ReadAllText(Path.Combine(examplesDir, file)))!.AsObject();
            foreach (var (id, inputs) in l["set"]!.AsObject())
            {
                var type = (string)prompt[id]!["class_type"]!;
                var schema = registry.GetSchema(type) ?? throw new InvalidOperationException($"{file}: node {id} ({type}) is not registered.");
                foreach (var (input, value) in inputs!.AsObject())
                {
                    var spec = schema.FindInput(input) ?? throw new InvalidOperationException($"{file}: {type} has no input '{input}'.");
                    if (value!.GetValueKind() == JsonValueKind.Number && spec.Widget is { } w
                        && (value.GetValue<double>() < (w.Min ?? double.MinValue) || value.GetValue<double>() > (w.Max ?? double.MaxValue)))
                        throw new InvalidOperationException($"{file}: {type}.{input} = {value} is outside {w.Min}..{w.Max}.");
                }
            }
            var name = index.OfType<JsonObject>().First(e => (string)e["file"]! == file)["name"]!.DeepClone();
            variants.Add(new JsonObject { ["example"] = file, ["example_name"] = name, ["name"] = "large: " + (string)l["name"]!, ["set"] = l["set"]!.DeepClone() });
        }
        return new JsonObject
        {
            ["about"] = "Generated by ExampleVariantsTests (REGEN=1 dotnet test --filter ExampleVariantsTests). Do not edit: change the Examples, the nodes or example-variants-large.json.",
            ["variants"] = variants,
        };
    }

    [Test]
    public void The_variants_file_matches_the_nodes_and_the_examples()
    {
        var repo = Repo().FullName;
        var path = Path.Combine(repo, "tools", "studio-browser-test", "example-variants.json");
        var made = Generate(repo).ToJsonString(new JsonSerializerOptions { WriteIndented = true });
        if (Environment.GetEnvironmentVariable("REGEN") == "1") File.WriteAllText(path, made + "\n");
        Assert.That(File.Exists(path), "example-variants.json is generated: REGEN=1");
        Assert.That(File.ReadAllText(path).TrimEnd(), Is.EqualTo(made), "example-variants.json is out of date: run with REGEN=1 and commit it");
        var variants = JsonNode.Parse(made)!["variants"]!.AsArray();
        TestContext.Out.WriteLine($"{variants.Count} variants");
        Assert.That(variants.Select(v => (string)v!["name"]!), Has.Some.Contains("185 frames"), "TJ's LTX settings are among them");
    }
}
