using System.Buffers.Binary;
using System.Text.Json.Nodes;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.Tests;

/// <summary>The mesh nodes against ComfyUI's numbers (bef11fc on the processor, 2026-12-27; Fixtures/mesh3d/README.md).</summary>
public class MeshNodesTests
{
    static string Folder => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "mesh3d");
    static Mesh3D Read(string file) => MeshFiles.Read(File.ReadAllBytes(Path.Combine(Folder, "in", file)), Path.GetExtension(file));

    static DynamicChoice Euler(double x, double y, double z) => new("euler_xyz", new Dictionary<string, object?> { ["angle_x"] = x, ["angle_y"] = y, ["angle_z"] = z });
    static DynamicChoice Turn(double w, double x, double y, double z) => new("quaternion", new Dictionary<string, object?> { ["qw"] = w, ["qx"] = x, ["qy"] = y, ["qz"] = z });
    static Mesh3D Fill(string file, double length, double weld = 1e-5, int points = 16) => MeshRepair.FillHoles(Read(file), length, weld, points, false);
    static Mesh3D Merge(params string[] files) => new MergeMeshes().Execute([.. files.Select(Read)]);

    static readonly Dictionary<string, Func<Mesh3D>> Cases = new()
    {
        ["read_a_glb"] = () => Read("a.glb"), ["read_b_glb"] = () => Read("b.glb"), ["read_c_glb"] = () => Read("c.glb"), ["read_d_glb"] = () => Read("d.glb"), ["read_e_glb"] = () => Read("e.glb"),
        ["read_f_obj"] = () => Read("f.obj"), ["read_g_stl"] = () => Read("g.stl"), ["read_h_stl"] = () => Read("h.stl"),
        ["rot_x90"] = () => new RotateMesh().Execute(Read("a.glb"), Euler(90, 0, 0)), ["rot_xyz"] = () => new RotateMesh().Execute(Read("a.glb"), Euler(30, 45, 60)), ["rot_q"] = () => new RotateMesh().Execute(Read("a.glb"), Turn(1, .5, 0, 0)),
        ["merge_ab"] = () => Merge("a.glb", "b.glb"), ["merge_ba"] = () => Merge("b.glb", "a.glb"), ["merge_ce"] = () => Merge("c.glb", "e.glb"), ["merge_dg"] = () => Merge("d.glb", "g.stl"), ["merge_aa"] = () => Merge("a.glb", "a.glb"),
        ["weld_e"] = () => Meshes.Weld(Read("e.glb"), 1e-5, 0), ["weld_e0"] = () => Meshes.Weld(Read("e.glb"), 0, 0), ["weld_a"] = () => Meshes.Weld(Read("a.glb"), 1e-5, 0), ["weld_e_abs"] = () => Meshes.Weld(Read("e.glb"), 1e-5, 1.5),
        ["weld_c"] = () => Meshes.Weld(Read("c.glb"), 1e-5, 0), ["k_w01"] = () => Meshes.Weld(Read("k.glb"), 0, .01), ["k_w03"] = () => Meshes.Weld(Read("k.glb"), .01, 0),
        ["smooth_a"] = () => Meshes.Smooth(Read("a.glb"), 180), ["smooth_e"] = () => Meshes.Smooth(Read("e.glb"), 180), ["smooth_we"] = () => Meshes.Smooth(Meshes.Weld(Read("e.glb"), 1e-5, 0), 180),
        ["smooth_we30"] = () => Meshes.Smooth(Meshes.Weld(Read("e.glb"), 1e-5, 0), 30), ["smooth_b0"] = () => Meshes.Smooth(Read("b.glb"), 60), ["i30"] = () => Meshes.Smooth(Read("i.glb"), 30), ["i17"] = () => Meshes.Smooth(Read("i.glb"), 17),
        ["i180"] = () => Meshes.Smooth(Read("i.glb"), 180), ["j60"] = () => Meshes.Smooth(Read("j.glb"), 60), ["j180"] = () => Meshes.Smooth(Read("j.glb"), 180), ["e30"] = () => Meshes.Smooth(Read("e.glb"), 30), ["a30"] = () => Meshes.Smooth(Read("a.glb"), 30),
        ["k_s"] = () => Meshes.Smooth(Read("k.glb"), 180),
        ["weld_l"] = () => Meshes.Weld(Read("l.glb"), 1e-5, 0), ["dec_m0"] = () => MeshRepair.Decimate(Read("m.glb"), 0, new()),
        ["fill_l0"] = () => Fill("l.glb", 0), ["fill_l1"] = () => Fill("l.glb", 1), ["fill_l035"] = () => Fill("l.glb", .35), ["fill_l9v4"] = () => Fill("l.glb", 99, points: 4), ["fill_m"] = () => Fill("m.glb", 1), ["fill_mdef"] = () => Fill("m.glb", .03), ["fill_mw0"] = () => Fill("m.glb", 1, 0),
        ["fill_n16"] = () => Fill("n.glb", 1), ["fill_n20"] = () => Fill("n.glb", 1, points: 20), ["fill_o"] = () => Fill("o.glb", 1), ["o_cTrue"] = () => MeshRepair.FillHoles(Read("o.glb"), 1, 0, 16, true), ["uneven"] = () => Fill("uneven.glb", 8.5, 0, 64),
        ["ring3"] = () => Fill("ring3.glb", 8.5, 0, 64), ["ring4"] = () => Fill("ring4.glb", 8.5, 0, 64), ["ring5"] = () => Fill("ring5.glb", 8.5, 0, 64), ["ring8"] = () => Fill("ring8.glb", 8.5, 0, 64), ["ring9"] = () => Fill("ring9.glb", 8.5, 0, 64), ["ring13"] = () => Fill("ring13.glb", 8.5, 0, 64),
    };
    static IEnumerable<string> Names => Cases.Keys;

    [TestCaseSource(nameof(Names))]
    public void As_ComfyUI(string name)
    {
        var mesh = Cases[name](); var wanted = JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, "out", name + ".json")))!; var values = wanted["values"]!;
        byte[]? Bytes(string key) => (string?)values[key]?["file"] is { } file ? File.ReadAllBytes(Path.Combine(Folder, "out", file)) : null;
        void Same(string key, float[]? mine, double tolerance)
        {
            var bytes = Bytes(key); Assert.That(mine is null, Is.EqualTo(bytes is null), $"{key}: there or not"); if (mine is null) return;
            Assert.That(mine, Has.Length.EqualTo(bytes!.Length / 4), key); double worst = 0; for (int i = 0; i < mine.Length; i++) worst = Math.Max(worst, Math.Abs(mine[i] - BitConverter.ToSingle(bytes, i * 4))); Assert.That(worst, Is.LessThanOrEqualTo(tolerance), key);
        }
        Assert.That(mesh.Faces, Is.EqualTo(Enumerable.Range(0, Bytes("faces")!.Length / 8).Select(i => (int)BitConverter.ToInt64(Bytes("faces")!, i * 8)).ToArray()), "faces");
        Same("vertices", mesh.Vertices, 1e-6); Same("uvs", mesh.Uvs, 1e-6); Same("vertex_colors", mesh.Colors, 1e-6); Same("normals", mesh.Normals, 2e-6);
        Assert.That(Meshes.Info(mesh), Is.EqualTo((string?)wanted["info"]));
        void Picture(string key, MeshTexture? mine) { Assert.That(mine is null, Is.EqualTo(Bytes(key) is null), $"{key}: there or not"); if (mine is not null) Same(key, ImageDecoder.Decode(mine.File).Data, 1e-6); }
        Picture("texture", mesh.BaseColor); Picture("metallic_roughness", mesh.MetallicRoughness); Picture("normal_map", mesh.NormalMap); Picture("emissive", mesh.Emissive);
        Assert.That(mesh.Material is null, Is.EqualTo(values["material"]?["dict"] is null), "material: there or not"); if (mesh.Material is not { } m) return;
        string Numbers(IEnumerable<float> v) => "[" + string.Join(", ", v.Select(x => Math.Round(x, 6).ToString("0.0#####", System.Globalization.CultureInfo.InvariantCulture))) + "]"; string? Text(string key) => (string?)values["material." + key]?["text"];
        Assert.That((Numbers(m.BaseColor), Numbers([m.Metallic]), Numbers([m.Roughness]), m.DoubleSided.ToString(), m.Emissive is { } e ? Numbers(e) : null), Is.EqualTo((Text("base_color_factor"), $"[{Text("metallic_factor")}]", $"[{Text("roughness_factor")}]", Text("double_sided"), Text("emissive_factor"))));
    }

    static JsonNode Json(byte[] glb) => JsonNode.Parse(glb.AsSpan(20, BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(12))))!;

    [TestCase("a")] [TestCase("b")] [TestCase("c")]
    public void The_file_is_laid_out_as_ComfyUIs(string name)
    {
        var mine = MeshFiles.WriteGlb(Read(name + ".glb")); var theirs = File.ReadAllBytes(Path.Combine(Folder, "out", $"read_{name}_glb_00001_.glb")); JsonNode a = Json(mine), b = Json(theirs);
        Assert.That(BinaryPrimitives.ReadInt32LittleEndian(mine.AsSpan(8)), Is.EqualTo(mine.Length)); a["asset"]!["generator"] = "ComfyUI"; int pictures = (b["images"] as JsonArray)?.Count ?? 0, own = (b["bufferViews"] as JsonArray)!.Count - pictures;
        // the pictures keep the bytes they had in the source file, and ComfyUI codes them again: only where and how long they are may differ
        foreach (var j in new[] { a, b }) { j["buffers"]![0]!["byteLength"] = 0; foreach (var v in (j["bufferViews"] as JsonArray)!.Skip(own)) { v!["byteOffset"] = 0; v["byteLength"] = 0; } }
        Assert.That(Normal(a), Is.EqualTo(Normal(b)));
        var again = MeshFiles.Read(mine, "glb"); var once = Read(name + ".glb"); Assert.That(again.Vertices, Is.EqualTo(once.Vertices)); Assert.That(again.Faces, Is.EqualTo(once.Faces)); Assert.That(again.Uvs, Is.EqualTo(once.Uvs)); Assert.That(again.Colors, Is.EqualTo(once.Colors)); Assert.That(again.BaseColor?.File, Is.EqualTo(once.BaseColor?.File));
    }
    /// <summary>Numbers in one way (1.0 and 1), names in one order.</summary>
    static string Normal(JsonNode? n) => n switch
    {
        JsonObject o => "{" + string.Join(",", o.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => p.Key + ":" + Normal(p.Value))) + "}", JsonArray l => "[" + string.Join(",", l.Select(Normal)) + "]",
        JsonValue v when v.GetValueKind() == System.Text.Json.JsonValueKind.Number => ((float)double.Parse(v.ToJsonString(), System.Globalization.CultureInfo.InvariantCulture)).ToString("0.#####", System.Globalization.CultureInfo.InvariantCulture), null => "null", _ => n.ToJsonString(),
    };

    [Test]
    public void Large_numbers_are_shown_as_ComfyUI_shows_them() => Assert.That(Meshes.Info(new Mesh3D(new float[14400 * 3], new int[28322 * 3])), Is.EqualTo("Vertices:   14,400 (14.4K)\nFaces:      28,322 (28.3K)\nAttributes: none"));

    /// <summary>A node of the test's own that gives a file: SpawnGen has no Load 3D yet.</summary>
    [Node("TestModelFile", Category = "test")]
    public sealed class TestModelFile { public Model3D Execute(string file) => new(File.ReadAllBytes(Path.Combine(Folder, "in", file)), Path.GetExtension(file)[1..]); }
    sealed class Services(object instance) : IServiceProvider { public object? GetService(Type type) => type.IsInstanceOfType(instance) ? instance : null; }

    [Test]
    public async Task A_workflow_of_them_all()
    {
        var registry = new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly).Add<TestModelFile>(); var store = new MemoryResultStore(); var executor = new PromptExecutor(registry, new Services(store)); var g = new PromptGraph(); static PromptInput From(string id, int slot = 0) => PromptInput.Link(id, slot);
        g.Add("a", "TestModelFile", ("file", "a.glb")); g.Add("e", "TestModelFile", ("file", "e.glb")); g.Add("ma", "Get3DComponents", ("model_3d", From("a"))); g.Add("me", "Get3DComponents", ("model_3d", From("e")));
        g.Add("turn", "RotateMesh", ("mesh", From("ma")), ("mode", "euler_xyz"), ("mode.angle_x", 90.0), ("mode.angle_y", 0.0), ("mode.angle_z", 0.0));
        g.Add("both", "MergeMeshes", ("meshes.mesh0", From("turn")), ("meshes.mesh1", From("me"))); g.Add("weld", "WeldVertices", ("mesh", From("both")), ("epsilon_rel", 1e-5), ("epsilon_abs", 0.0)); g.Add("smooth", "MeshSmoothNormals", ("mesh", From("weld")), ("crease_angle", 30.0));
        g.Add("info", "GetMeshInfo", ("mesh", From("smooth"))); g.Add("text", "PreviewAny", ("source", From("info", 1))); g.Add("save", "SaveGLB", ("mesh", From("info")), ("filename_prefix", "mesh")); g.Add("file", "MeshToFile3D", ("mesh", From("info"))); g.Add("save2", "SaveGLB", ("mesh", From("file")), ("filename_prefix", "file")); g.Add("show", "Preview3DModel", ("model", From("weld")));
        await executor.ExecuteAsync(g);
        var direct = store.Get("output", "mesh_00001_.glb", "")!; var viaFile = store.Get("output", "file_00001_.glb", "")!; Mesh3D one = MeshFiles.Read(direct, "glb"), two = MeshFiles.Read(viaFile, "glb");
        var wanted = Meshes.Smooth(Meshes.Weld(Meshes.Join([new RotateMesh().Execute(Read("a.glb"), Euler(90, 0, 0)), Read("e.glb")]), 1e-5, 0), 30);
        Assert.That(one.Vertices, Is.EqualTo(wanted.Vertices)); Assert.That(one.Faces, Is.EqualTo(wanted.Faces)); Assert.That(one.Normals, Is.EqualTo(wanted.Normals)); Assert.That(two.Vertices, Is.EqualTo(one.Vertices)); Assert.That(one.BaseColor, Is.Not.Null);
        Assert.That((string?)Json(direct)["asset"]!["extras"]?["prompt"], Does.Contain("MeshSmoothNormals"), "a mesh is saved with its workflow"); Assert.That(Json(viaFile)["asset"]!["extras"], Is.Null, "a file as it is");
    }

    [Test]
    public async Task Load_3D_gives_the_file_as_it_is()
    {
        var before = InputFiles.Store; var store = new MemoryInputStore(); InputFiles.Store = store;
        try
        {
            byte[] owl = File.ReadAllBytes(Path.Combine(Folder, "in", "a.glb")), obj = File.ReadAllBytes(Path.Combine(Folder, "in", "f.obj")); await store.SaveAsync("3d/b/owl.GLB", owl); await store.SaveAsync("3d/a.obj", obj); await store.SaveAsync("frog.obj", obj); await store.SaveAsync("picture.png", [1]); await store.SaveAsync("other/hidden.glb", owl);
            Assert.That(Load3DAdvanced.ModelNames(), Is.EqualTo(new[] { "none", "3d/a.obj", "3d/b/owl.GLB", "frog.obj" }));
            var node = new Load3DAdvanced(); var r = await node.ExecuteAsync("3d/b/owl.GLB [input]", null, 640, 480);
            Assert.That((r.Model!.Bytes, r.Model.Extension, r.Width, r.Height), Is.EqualTo((owl, "glb", 640L, 480L))); Assert.That(r.Info, Is.InstanceOf<ArrayValue>().And.Empty); Assert.That(r.Camera, Is.Null);
            var camera = new DictValue { ["zoom"] = 1L }; var info = new ArrayValue { new DictValue { ["scale"] = 2L } }; r = await node.ExecuteAsync("frog.obj", new DictValue { ["camera_info"] = camera, ["model_3d_info"] = info, ["image"] = "" }); Assert.That((r.Camera, r.Info, r.Model!.Extension), Is.EqualTo(((object)camera, (object)info, "obj")));
            r = await node.ExecuteAsync("frog.obj", ""); Assert.That(r.Camera, Is.Null, "workflows save the state as an empty text");
            Assert.That((await node.ExecuteAsync("none")).Model, Is.Null);
            Assert.That(async () => await node.ExecuteAsync("3d/gone.glb"), Throws.InstanceOf<FileNotFoundException>().With.Message.EqualTo("Invalid 3D model file: 3d/gone.glb")); Assert.That(async () => await node.ExecuteAsync("picture.png"), Throws.InstanceOf<FileNotFoundException>());
            // from the file to a mesh and back, as a prompt
            var registry = new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly); var results = new MemoryResultStore(); var g = new PromptGraph(); g.Add("l", "Load3DAdvanced", ("model_file", "3d/a.obj"), ("viewport_state", ""), ("width", 1024L), ("height", 1024L));
            g.Add("m", "Get3DComponents", ("model_3d", PromptInput.Link("l"))); g.Add("s", "SaveGLB", ("mesh", PromptInput.Link("m")), ("filename_prefix", "x")); g.Add("c", "PreviewAny", ("source", PromptInput.Link("l", 2))); await new PromptExecutor(registry, new Services(results)).ExecuteAsync(g);
            Assert.That(MeshFiles.Read(results.Get("output", "x_00001_.glb", "")!, "glb").Vertices, Is.EqualTo(Read("f.obj").Vertices));
        }
        finally { InputFiles.Store = before; }
    }

    [Test]
    public void The_inputs_are_ComfyUIs()
    {
        var registry = new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly);
        foreach (var (id, theirs) in JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, "object_info.json")))!.AsObject())
        {
            var mine = registry.GetSchema(id)!; Assert.That((mine.DisplayName, mine.Category), Is.EqualTo(((string?)theirs!["display_name"], (string?)theirs["category"])), id);
            Assert.That(mine.Outputs.Select(o => o.Name), Is.EqualTo((theirs["output_name"] as JsonArray)!.Select(n => (string?)n)), id);
            void Compare(string name, JsonArray given)
            {
                var input = mine.FindInput(name); Assert.That(input, Is.Not.Null, $"{id}: {name}"); if ((string?)given[0] != "FLOAT") return; var w = input!.Widget!; var o = given[1]!;
                Assert.That((Convert.ToDouble(w.Default), w.Min, w.Step), Is.EqualTo(((double)o["default"]!, (double?)o["min"], (double?)o["step"])), $"{id}: {name}"); if (o["max"] is { } max) Assert.That(w.Max, Is.EqualTo((double)max), $"{id}: {name}");
            }
            foreach (var (name, given) in theirs["input"]!["required"]!.AsObject())
                switch ((string?)given![0])
                {
                    case "COMFY_AUTOGROW_V3": Assert.That(new[] { ".mesh0", ".mesh1", ".mesh49", ".mesh50" }.Select(m => mine.FindInput(name + m) is not null), Is.EqualTo(new[] { true, true, true, false }), id); break;
                    case "COMFY_DYNAMICCOMBO_V3": foreach (var option in (given[1]!["options"] as JsonArray)!) foreach (var (inner, v) in option!["inputs"]!["required"]!.AsObject()) Compare($"{name}.{inner}", (JsonArray)v!); break;
                    default: Compare(name, (JsonArray)given); break;
                }
        }
    }

    [Test]
    public void A_large_mesh_is_done_quickly()
    {
        const int n = 420; var v = new float[n * n * 3]; var faces = new List<int>(); for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { int i = y * n + x; (v[i * 3], v[i * 3 + 1], v[i * 3 + 2]) = (x, y, MathF.Sin(x * .3f) * 4); if (x < n - 1 && y < n - 1) faces.AddRange([i, i + 1, i + n + 1, i, i + n + 1, i + n]); }
        var loose = new Mesh3D([.. faces.SelectMany(f => new[] { v[f * 3], v[f * 3 + 1], v[f * 3 + 2] })], [.. Enumerable.Range(0, faces.Count)]); var times = new List<string>(); var t = System.Diagnostics.Stopwatch.StartNew(); T Timed<T>(string what, Func<T> f) { t.Restart(); var r = f(); times.Add($"{what} {t.ElapsedMilliseconds} ms"); return r; }
        var all = System.Diagnostics.Stopwatch.StartNew(); var welded = Timed("weld", () => Meshes.Weld(loose, 1e-6, 0)); Timed("smooth 180", () => Meshes.Smooth(welded, 180)); var hard = Timed("smooth 30", () => Meshes.Smooth(welded, 30)); var few = Timed("decimate to 50,000", () => MeshRepair.Decimate(welded, 50000, new())); Assert.That(few.FaceCount, Is.LessThanOrEqualTo(50000).And.GreaterThan(49990)); Timed("fill", () => MeshRepair.FillHoles(loose, 1, 1e-6, 16, false)); var file = Timed("write", () => MeshFiles.WriteGlb(hard)); Timed("read", () => MeshFiles.Read(file, "glb"));
        TestContext.Out.WriteLine($"{loose.FaceCount:N0} faces: {string.Join(", ", times)}"); Assert.That(welded.VertexCount, Is.EqualTo(n * n)); Assert.That(all.Elapsed.TotalSeconds, Is.LessThan(15));
    }

    /// <summary>Against what ComfyUI reached with the same meshes (README.md): as many faces, the mean distance of their centres from the ball at most a tenth larger, and the worst one, which is chance, a quarter.</summary>
    [TestCase("ball.glb", 1000, false, 1000, .0137 * 1.25, .0073 * 1.1)] [TestCase("ball.glb", 100, false, 100, .1097 * 1.25, .0713 * 1.1)] [TestCase("ball.glb", 1000, true, 1000, .0146 * 1.25, .0076 * 1.1)] [TestCase("sheet.glb", 50, false, 50, 1e-6)] [TestCase("sheet.glb", 8, false, 8, .02)] [TestCase("sheet.glb", 8, true, 8, 1e-6)] [TestCase("boxf.glb", 4, false, 4, 9)]
    public void Decimate_keeps_the_shape(string file, int target, bool optimal, int wanted, double away, double meanAway = 9)
    {
        var mesh = MeshRepair.Decimate(Read(file), target, new(optimal)); Assert.That(mesh.FaceCount, Is.LessThanOrEqualTo(wanted).And.GreaterThanOrEqualTo(wanted - 1)); Assert.That((mesh.Uvs, mesh.Normals), Is.EqualTo(((float[]?)null, (float[]?)null))); double worst = 0, area = 0, colour = 0, sum = 0;
        System.Numerics.Vector3 At(int v) => new(mesh.Vertices[v * 3], mesh.Vertices[v * 3 + 1], mesh.Vertices[v * 3 + 2]); var edges = new Dictionary<(int, int), int>();
        for (int f = 0; f < mesh.FaceCount; f++)
        {
            int i = mesh.Faces[f * 3], j = mesh.Faces[f * 3 + 1], k = mesh.Faces[f * 3 + 2]; var middle = (At(i) + At(j) + At(k)) / 3; var n = System.Numerics.Vector3.Cross(At(j) - At(i), At(k) - At(i)); area += n.Length() / 2;
            if (file[0] == 'b' && file != "boxf.glb") { worst = Math.Max(worst, 1 - middle.Length()); sum += 1 - middle.Length(); Assert.That(System.Numerics.Vector3.Dot(n, middle), Is.GreaterThan(0), "no face is turned over"); }
            foreach (var (a, b) in new[] { (i, j), (j, k), (k, i) }) edges[a < b ? (a, b) : (b, a)] = edges.GetValueOrDefault(a < b ? (a, b) : (b, a)) + 1;
        }
        if (file == "sheet.glb") { for (int v = 0; v < mesh.VertexCount; v++) worst = Math.Max(worst, Math.Abs(At(v).Z - Math.Max(At(v).X - .5, 0))); Assert.That(area, Is.EqualTo(.5 + .5 * Math.Sqrt(2)).Within(.03)); } else Assert.That(edges.Values, Is.All.EqualTo(2), "it is still closed");
        if (mesh.Colors is { } c) for (int v = 0; v < mesh.Vertices.Length; v++) colour = Math.Max(colour, Math.Abs(c[v] - (mesh.Vertices[v] * .5 + .5)));
        TestContext.Out.WriteLine($"{file} to {target}: {mesh.FaceCount} faces, {mesh.VertexCount} vertices, off by {worst:F4}, mean {sum / mesh.FaceCount:F4}, area {area:F4}, colour {colour:F4}"); Assert.That(worst, Is.LessThanOrEqualTo(away)); Assert.That(sum / mesh.FaceCount, Is.LessThanOrEqualTo(meanAway)); Assert.That(colour, Is.LessThan(.001));
    }

    [Test]
    public void A_quaternion_without_length_is_refused() => Assert.That(() => new RotateMesh().Execute(Read("a.glb"), Turn(0, 0, 0, 0)), Throws.ArgumentException.With.Message.Contains("zero magnitude"));

    [Test]
    public void Damaged_files_end_with_a_message([Range(1, 6)] int seed)
    {
        var random = new Random(seed);
        foreach (var name in new[] { "a.glb", "b.glb", "d.glb", "f.obj", "g.stl", "h.stl" })
            for (int k = 0; k < 60; k++)
            {
                var file = File.ReadAllBytes(Path.Combine(Folder, "in", name)); for (int i = 0; i < 3; i++) file[random.Next(file.Length)] = (byte)random.Next(256); if (k % 3 == 0) file = file[..random.Next(file.Length)];
                try { Meshes.Smooth(Meshes.Weld(MeshFiles.Read(file, Path.GetExtension(name)), 1e-5, 0), 60); }
                catch (Exception e) when (e is InvalidDataException or NotSupportedException) { }
            }
    }
}
