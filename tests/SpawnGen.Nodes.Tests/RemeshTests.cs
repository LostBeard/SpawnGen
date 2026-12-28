using System.Numerics;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Hub;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>Remesh Mesh against ComfyUI's figures (bef11fc, 2026-12-27; Fixtures/mesh3d/README.md and remesh.py), and what surrounds it: pieces, smoothing, colours, fitting.</summary>
public class RemeshTests
{
    static Mesh3D Read(string file) => MeshFiles.Read(File.ReadAllBytes(Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "mesh3d", "in", file)), "glb");
    static MlRuntime? _runtime; [OneTimeTearDown] public void End() { _runtime?.Dispose(); _runtime = null; }
    sealed class Services(params object[] all) : IServiceProvider { public object? GetService(Type type) => all.FirstOrDefault(type.IsInstanceOfType); }

    [Node("TestMeshSource", Category = "test")] public sealed class TestMeshSource { public static Mesh3D? Mesh; public Mesh3D Execute(long number) => Mesh!; }
    [Node("TestMeshSink", Category = "test", IsOutput = true)] public sealed class TestMeshSink { public static Mesh3D? Mesh; public UiOutput Execute(Mesh3D mesh) { Mesh = mesh; return new UiOutput("text", new[] { "" }); } }

    static long _run;
    static async Task<Mesh3D> Remesh(Mesh3D mesh, params (string, object?)[] with)
    {
        var registry = new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly).AddAssembly(typeof(RemeshMesh).Assembly).Add<TestMeshSource>().Add<TestMeshSink>(); var g = new PromptGraph(); TestMeshSource.Mesh = mesh; g.Add("a", "TestMeshSource", ("number", ++_run));
        g.Add("r", "RemeshMesh", [("mesh", PromptInput.Link("a")), .. new (string, object?)[] { ("resolution", 64L), ("sign_mode", "udf") }.Where(d => with.All(w => w.Item1 != d.Item1)), .. with]); g.Add("s", "TestMeshSink", ("mesh", PromptInput.Link("r")));
        await new PromptExecutor(registry, new Services(_runtime ??= new MlRuntime(new FolderModelSource(Path.GetTempPath())))).ExecuteAsync(g); return TestMeshSink.Mesh!;
    }

    static (int Pieces, int Open, int Many, double Volume) Look(Mesh3D m)
    {
        var edges = new Dictionary<(int, int), int>(); double volume = 0; var parent = Enumerable.Range(0, m.VertexCount).ToArray(); int Root(int v) { while (parent[v] != v) v = parent[v] = parent[parent[v]]; return v; }
        for (int f = 0; f < m.Faces.Length; f += 3) { int a = m.Faces[f], b = m.Faces[f + 1], c = m.Faces[f + 2]; foreach (var (x, y) in new[] { (a, b), (b, c), (c, a) }) { var k = x < y ? (x, y) : (y, x); edges[k] = edges.GetValueOrDefault(k) + 1; parent[Root(x)] = Root(y); } volume += Vector3.Dot(At(m, a), Vector3.Cross(At(m, b), At(m, c))) / 6.0; }
        return (Enumerable.Range(0, m.VertexCount).Select(Root).Distinct().Count(), edges.Values.Count(n => n == 1), edges.Values.Count(n => n > 2), volume);
    }
    static Vector3 At(Mesh3D m, int v) => new(m.Vertices[v * 3], m.Vertices[v * 3 + 1], m.Vertices[v * 3 + 2]);
    static (double Low, double High) Radius(Mesh3D m, Vector3 about = default) { var r = Enumerable.Range(0, m.VertexCount).Select(v => (double)(At(m, v) - about).Length()).ToArray(); return (r.Min(), r.Max()); }

    [TestCase("sball.glb", 45192, 2, 0.0657)] [TestCase("sbox.glb", 44472, 2, 0.0956)] [TestCase("stwo.glb", 20800, 4, 0.0319)] [TestCase("shollow.glb", 94320, 4, 0.2050)]      // ComfyUI: 94,272 with 48 open edges
     [TestCase("ssheet.glb", 16412, 1, 0.0263)]
    public async Task The_skin_is_ComfyUIs(string file, int faces, int pieces, double volume)
    {
        var made = await Remesh(Read(file)); var look = Look(made); TestContext.Out.WriteLine($"{file}: {made.FaceCount} faces (ComfyUI {faces}), {look}"); Assert.That(made.FaceCount, Is.EqualTo(faces)); Assert.That(look.Open, Is.Zero); Assert.That(look.Pieces, Is.EqualTo(pieces)); Assert.That(look.Volume, Is.EqualTo(volume).Within(.0002));
    }

    [Test]
    public async Task The_options_do_what_ComfyUIs_do()
    {
        var ball = Read("sball.glb"); var (low, high) = Radius(await Remesh(ball)); Assert.That((low, high), Is.EqualTo((.3831, .4163)).Using<(double, double)>((a, b) => Math.Abs(a.Item1 - b.Item1) < .0002 && Math.Abs(a.Item2 - b.Item2) < .0002));
        var outer = await Remesh(ball, ("sign_mode.drop_inverted_components", true)); Assert.That(outer.FaceCount, Is.EqualTo(24300)); Assert.That(Look(outer), Is.EqualTo((1, 0, 0, .3014)).Using<(int, int, int, double)>((a, b) => (a.Item1, a.Item2, a.Item3) == (b.Item1, b.Item2, b.Item3) && Math.Abs(a.Item4 - b.Item4) < .0002));
        (low, high) = Radius(await Remesh(ball, ("project_back", 1.0))); Assert.That(low, Is.GreaterThan(.3990)); Assert.That(high, Is.LessThan(.4001));
        (low, high) = Radius(await Remesh(ball, ("band", 2.0))); Assert.That(low, Is.EqualTo(.3652).Within(.0003)); Assert.That(high, Is.EqualTo(.4342).Within(.0003));
        var one = await Remesh(Read("shollow.glb"), ("sign_mode.drop_inverted_components", true), ("sign_mode.drop_enclosed_components", true)); Assert.That(Look(one).Pieces, Is.EqualTo(1)); Assert.That(Look(one).Volume, Is.EqualTo(.5762).Within(.0005));
        // the colours are those of the place: the ball's are its position
        for (int v = 0; v < outer.VertexCount; v++) { var c = new Vector3(outer.Colors![v * 3], outer.Colors[v * 3 + 1], outer.Colors[v * 3 + 2]); Assert.That(Vector3.Distance(c, Vector3.Normalize(At(outer, v)) * .5f + new Vector3(.5f)), Is.LessThan(.003), $"vertex {v}"); }
        Assert.That(async () => await Remesh(ball, ("band", 3.0)), Throws.InnerException.InstanceOf<NotSupportedException>());
    }

    [TestCase("sball.glb", 22620, .2677)] [TestCase("sbox.glb", 22188, .3430)] [TestCase("shollow.glb", 47064, .2499)]
    public async Task Sdf_is_the_surface_itself(string file, int faces, double volume)
    {
        var made = await Remesh(Read(file), ("sign_mode", "sdf"), ("sign_mode.qef", true)); var look = Look(made); TestContext.Out.WriteLine($"sdf {file}: {made.FaceCount} faces (ComfyUI {faces}), {look}"); Assert.That((look.Open, look.Many), Is.EqualTo((0, 0))); Assert.That(made.FaceCount, Is.EqualTo(faces).Within(faces / 100)); Assert.That(look.Volume, Is.EqualTo(volume).Within(.0005));
        if (file == "sball.glb") { var (low, high) = Radius(made); Assert.That(low, Is.GreaterThan(.3990)); Assert.That(high, Is.LessThan(.4005)); }
        if (file != "sbox.glb") return; double Off(Mesh3D m) => Enumerable.Range(0, m.VertexCount).Max(v => Math.Abs(Math.Max(Math.Abs(At(m, v).X), Math.Max(Math.Abs(At(m, v).Y), Math.Abs(At(m, v).Z))) - .35)); Assert.That(Off(made), Is.LessThan(.0002), "sharp edges stay sharp"); Assert.That(Off(await Remesh(Read(file), ("sign_mode", "sdf"), ("sign_mode.qef", false))), Is.EqualTo(.0043).Within(.003), "without qef they are rounded");
    }

    [TestCase("sball.glb", 23292, .2834)] [TestCase("sbox.glb", 22188, .3660)] [TestCase("stwo.glb", 9388, .0658)] [TestCase("shollow.glb", 28812, .5421)]
    public async Task Solid_is_one_closed_body(string file, int faces, double volume)
    {
        var made = await Remesh(Read(file), ("sign_mode", "solid")); var look = Look(made); TestContext.Out.WriteLine($"solid {file}: {made.FaceCount} faces (ComfyUI {faces}), {look} (ComfyUI {volume})"); Assert.That((look.Pieces, look.Open, look.Many), Is.EqualTo((1, 0, 0))); Assert.That(made.FaceCount, Is.EqualTo(faces).Within(faces / 20)); Assert.That(look.Volume, Is.EqualTo(volume).Within(volume * .02));
    }

    [Test]
    public async Task Solid_closes_a_hole_that_lets_the_others_in()
    {
        // the ball with a hole of about three cells
        var ball = Read("sball.glb"); var open = ball with { Faces = [.. Enumerable.Range(0, ball.FaceCount).Where(f => !Enumerable.Range(0, 3).Any(k => Vector3.Distance(At(ball, ball.Faces[f * 3 + k]), new(.4f, 0, 0)) < .012f)).SelectMany(f => new[] { ball.Faces[f * 3], ball.Faces[f * 3 + 1], ball.Faces[f * 3 + 2] })] }; Assert.That(open.FaceCount, Is.LessThan(ball.FaceCount - 4));
        var made = await Remesh(open, ("sign_mode", "solid"), ("band", 2.0)); var look = Look(made); TestContext.Out.WriteLine($"hole of {ball.FaceCount - open.FaceCount} faces: {look}"); Assert.That((look.Pieces, look.Open, look.Many), Is.EqualTo((1, 0, 0))); Assert.That(look.Volume, Is.EqualTo(.2834).Within(.004), "filled, not a shell");
    }

    [Test]
    public async Task At_a_practical_size_it_is_quick_and_closed([Values("udf", "sdf", "solid")] string mode)
    {
        // 256 cells and 176,400 faces: the small meshes of the other tests did not show a stack that overflowed, nor a lookup that took ten seconds
        const int n = 297; var v = new float[n * n * 3]; var f = new List<int>(); for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { double a = i * 2 * Math.PI / n, b = j * 2 * Math.PI / n, r = .12 + .015 * Math.Sin(9 * a) * Math.Sin(7 * b); int p = i * n + j, q = (i + 1) % n * n + j, s = (i + 1) % n * n + (j + 1) % n, t = i * n + (j + 1) % n; (v[p * 3], v[p * 3 + 1], v[p * 3 + 2]) = ((float)((.33 + r * Math.Cos(b)) * Math.Cos(a)), (float)((.33 + r * Math.Cos(b)) * Math.Sin(a)), (float)(r * Math.Sin(b))); f.AddRange([p, q, s, p, s, t]); }
        var time = System.Diagnostics.Stopwatch.StartNew(); var made = await Remesh(new Mesh3D(v, [.. f]), ("resolution", 256L), ("sign_mode", mode)); time.Stop(); var look = Look(made); TestContext.Out.WriteLine($"{mode} at 256: {time.ElapsedMilliseconds} ms, {made.FaceCount} faces ({look.Pieces} pieces)"); Assert.That(look.Open, Is.Zero); Assert.That(look.Pieces, Is.EqualTo(mode == "udf" ? 2 : 1)); Assert.That(time.Elapsed.TotalSeconds, Is.LessThan(12));
    }

    [Test]
    public async Task Qef_makes_the_skin_of_a_box_sharp()
    {
        // the skin round a sharp edge is round by nature; its flat sides stay flat, and nothing sticks out
        foreach (var mode in new[] { "udf", "solid" }) { var plain = await Remesh(Read("sbox.glb"), ("sign_mode", mode)); var sharp = await Remesh(Read("sbox.glb"), ("sign_mode", mode), ("sign_mode.qef", true)); Assert.That(sharp.FaceCount, Is.EqualTo(plain.FaceCount), mode); Assert.That(Look(sharp).Open, Is.Zero, mode); double Far(Mesh3D m) => m.Vertices.Max(Math.Abs); Assert.That(Far(sharp), Is.EqualTo(Far(plain)).Within(.001), mode); }
        Assert.That(async () => await Remesh(Read("sbox.glb"), ("sign_mode", "sdf"), ("sign_mode.manifold", true)), Throws.InnerException.InstanceOf<NotSupportedException>());
    }

    [Test]
    public void The_inputs_are_ComfyUIs_in_their_order()
    {
        // a saved workflow lists the values by place
        var mine = new NodeRegistry().AddAssembly(typeof(RemeshMesh).Assembly).GetSchema("RemeshMesh")!; var theirs = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "mesh3d", "object_info_remesh.json")))!; var given = theirs["input"]!["required"]!.AsObject(); Assert.That((mine.DisplayName, mine.Category), Is.EqualTo(((string?)theirs["display_name"], (string?)theirs["category"])));
        Assert.That(mine.Inputs.Select(i => i.Name).Where(i => !i.Contains('.')), Is.EqualTo(given.Select(p => p.Key)));
        foreach (var (name, value) in given) if (value![1]!["default"] is { } d && (string?)value[0] is "INT" or "FLOAT" or "BOOLEAN") { var w = mine.FindInput(name)!.Widget!; Assert.That(Convert.ToDouble(w.Default), Is.EqualTo((string?)value[0] == "BOOLEAN" ? (bool)value[1]!["default"]! ? 1 : 0 : (double)value[1]!["default"]!), name); }
        foreach (var option in given["sign_mode"]![1]!["options"]!.AsArray()) Assert.That(mine.Inputs.Where(i => i.Name.StartsWith("sign_mode.")).Select(i => i.Name).Intersect(option!["inputs"]!["required"]!.AsObject().Select(p => "sign_mode." + p.Key)), Is.EquivalentTo(option["inputs"]!["required"]!.AsObject().Select(p => "sign_mode." + p.Key)), (string?)option["key"]);
        foreach (var option in given["sign_mode"]![1]!["options"]!.AsArray()) Assert.That(RemeshMesh.Modes().Single(m => m.Key == (string?)option!["key"]).Inputs.Select(i => i.Name), Is.EqualTo(option!["inputs"]!["required"]!.AsObject().Select(p => p.Key)));
    }

    [Test]
    public async Task A_large_mesh_far_away_comes_back_in_its_place()
    {
        // ComfyUI gives nothing at all for this one
        var ball = Read("sball.glb"); var far = ball with { Vertices = [.. ball.Vertices.Select((v, i) => v * 250 + (i % 3 == 0 ? 1000 : -40))] }; var made = await Remesh(far, ("sign_mode.drop_inverted_components", true), ("project_back", 1.0));
        var (low, high) = Radius(made, new(1000, -40, -40)); TestContext.Out.WriteLine($"radius {low:F3} to {high:F3} of 100"); Assert.That(low, Is.GreaterThan(99.7)); Assert.That(high, Is.LessThan(100.1)); Assert.That(Look(made).Open, Is.Zero); Assert.That(made.Colors, Is.Not.Null);
    }

    [Test]
    public async Task Smoothing_takes_the_grids_steps_away_and_small_pieces_go()
    {
        var box = Read("sbox.glb"); static double Rough(Mesh3D m) { var e = new Dictionary<(int, int), Vector3>(); double sum = 0; int n = 0; for (int f = 0; f < m.Faces.Length; f += 3) { var normal = Vector3.Normalize(Vector3.Cross(At(m, m.Faces[f + 1]) - At(m, m.Faces[f]), At(m, m.Faces[f + 2]) - At(m, m.Faces[f]))); for (int k = 0; k < 3; k++) { int a = m.Faces[f + k], b = m.Faces[f + (k + 1) % 3]; var key = a < b ? (a, b) : (b, a); if (e.Remove(key, out var other)) { sum += 1 - Vector3.Dot(normal, other); n++; } else e[key] = normal; } } return sum / n; }
        var plain = await Remesh(Read("stwo.glb")); var smooth = await Remesh(Read("stwo.glb"), ("smooth_iters", 3L)); Assert.That(smooth.FaceCount, Is.EqualTo(plain.FaceCount)); Assert.That(Rough(smooth), Is.LessThan(Rough(plain) * .9)); Assert.That(Look(smooth).Volume, Is.EqualTo(Look(plain).Volume).Within(.001));
        var ball = Read("sball.glb"); var crumb = Meshes.Join([ball with { Vertices = [.. ball.Vertices.Select(v => v * .8f)] }, ball with { Vertices = [.. ball.Vertices.Select((v, i) => v * .05f + (i % 3 == 0 ? .45f : 0))] }]);
        Assert.That(Look(await Remesh(crumb, ("sign_mode.drop_inverted_components", true), ("drop_small_components", 0.0))).Pieces, Is.EqualTo(2)); Assert.That(Look(await Remesh(crumb, ("sign_mode.drop_inverted_components", true), ("drop_small_components", .1))).Pieces, Is.EqualTo(1));
        var poles = await Remesh(ball, ("fix_poles", true)); Assert.That(Look(poles).Open, Is.Zero); Assert.That(poles.FaceCount, Is.LessThanOrEqualTo(45192));
    }
}
