using System.Numerics;
using System.Text.Json.Nodes;
using SpawnDev.ILGPU.ML;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>The texture nodes against ComfyUI's numbers (bef11fc, 2026-12-28; Fixtures/mesh3d/README.md), and SpawnGen's own Bake Texture from Mesh.</summary>
public class MeshTextureTests
{
    static string Folder => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "mesh3d"); static Mesh3D Read(string file) => MeshFiles.Read(File.ReadAllBytes(Path.Combine(Folder, "in", file)), "glb");
    static float[] Raw(string path) { var b = File.ReadAllBytes(path); var v = new float[b.Length / 4]; Buffer.BlockCopy(b, 0, v, 0, b.Length); return v; }
    static float[] Theirs(string name) { var shape = JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, "tex", name + ".json")))!["tensors"]![""]!["shape"]!.AsArray(); return Raw(Path.Combine(Folder, "tex", $"{name}_value_f32_{string.Join("x", shape.Select(n => (int)n!))}.raw")); }
    static ImageBatch Image(string file, int size) => new(1, size, size, 3, Raw(Path.Combine(Folder, "in", file))); static double Off(float[] a, float[] b) { Assert.That(a, Has.Length.EqualTo(b.Length)); double x = 0; for (int i = 0; i < a.Length; i++) x = Math.Max(x, Math.Abs(a[i] - b[i])); return x; }
    sealed class Services(object one) : IServiceProvider { public object? GetService(Type type) => type.IsInstanceOfType(one) ? one : null; }
    const double Bit = 1 / 255.0 + 1e-6;      // a picture is kept as a PNG here (cut off to 8 bits); ComfyUI does the same when it saves

    [Test]
    public void Pictures_go_on_as_ComfyUIs()
    {
        var a = Read("a.glb"); ImageBatch i = Image("tex.raw", 8), g = Image("tex2.raw", 4); (Mesh3D Mesh, string Name)[] cases = [(MeshTextures.Apply(a, i, null, null, null, null), "mesh_ap1"), (MeshTextures.Apply(a, i, g, i, g, i), "mesh_ap2"), (MeshTextures.Apply(a, i, null, g, null, null), "mesh_ap3")];
        foreach (var (mesh, name) in cases) { void Same(string key, MeshTexture? mine) => Assert.That(Off(MeshTextures.ToImage(mine!).Data, Raw(Path.Combine(Folder, "tex", $"{name}.{key}.bin"))), Is.LessThanOrEqualTo(Bit), $"{name} {key}"); Same("texture", mesh.BaseColor); Same("metallic_roughness", mesh.MetallicRoughness); Same("normal_map", mesh.NormalMap); Assert.That(mesh.Material, Is.EqualTo(a.Material)); Assert.That(mesh.OcclusionInRoughness, Is.EqualTo(name == "mesh_ap2")); }
        var turned = Raw(Path.Combine(Folder, "tex", "mesh_ap2.tangents.bin")); for (int k = 3; k < turned.Length; k += 4) turned[k] *= -1; Assert.That(Off(cases[1].Mesh.Tangents!, turned), Is.LessThan(1e-5), "the picture's top is up, not down (README)"); Assert.That(cases[0].Mesh.Tangents, Is.Null); var painted = Read("l.glb"); Assert.That(painted.Colors, Is.Not.Null); Assert.That(MeshTextures.Apply(painted, i, null, null, null, null).Colors, Is.Null, "or the colour counts twice");
        var j = JsonNode.Parse(MeshFiles.WriteGlb(cases[1].Mesh).AsSpan(20, BitConverter.ToInt32(MeshFiles.WriteGlb(cases[1].Mesh), 12)))!; var material = j["materials"]![0]!; Assert.That((int)material["occlusionTexture"]!["index"]!, Is.EqualTo((int)material["pbrMetallicRoughness"]!["metallicRoughnessTexture"]!["index"]!)); Assert.That(j["meshes"]![0]!["primitives"]![0]!["attributes"]!["TANGENT"], Is.Not.Null);
        Assert.That(MeshFiles.Read(MeshFiles.WriteGlb(cases[1].Mesh), "glb").OcclusionInRoughness, "and it is read again"); Assert.That(() => MeshTextures.Apply(Read("e.glb"), i, null, null, null, null), Throws.ArgumentException);
    }

    [Test]
    public void Pictures_come_off_as_ComfyUIs()
    {
        var (color, metal, rough, occlusion, normal) = new MeshTextureToImage().Execute(Read("a.glb")); foreach (var (mine, name) in new[] { (color, "ti_base"), (metal, "ti_metal"), (rough, "ti_rough"), (occlusion, "ti_occ"), (normal, "ti_norm") }) Assert.That(Off(mine.Data, Theirs(name)), Is.LessThan(1e-6), name); Assert.That(() => new MeshTextureToImage().Execute(Read("sball.glb")), Throws.ArgumentException);
    }

    [TestCase("a.glb", "uv_a")] [TestCase("l.glb", "uv_l")] [TestCase("sball.glb", "uv_n")] [TestCase("q1.glb", "uv_q1")] [TestCase("q5.glb", "uv_q5")]
    public void The_layout_looks_as_ComfyUIs(string file, string name)
    {
        // ground, line or piece at each pixel; which colour a piece has follows no rule in ComfyUI. A line may have a gap in another place
        var theirs = Theirs(name); int size = (int)Math.Sqrt(theirs.Length / 3); var mine = MeshTextures.Atlas(Read(file), size).Data; static int Kind(float[] d, int i) => d[i * 3 + 1] == 0 ? 1 : Math.Abs(d[i * 3] - 33 / 255f) < .001 && Math.Abs(d[i * 3 + 1] - 33 / 255f) < .001 ? 0 : 2; int gaps = 0, other = 0, lines = 0; for (int i = 0; i < size * size; i++) { int a = Kind(mine, i), b = Kind(theirs, i); if (b == 1) lines++; if (a == b) continue; if (a == 1) gaps++; else other++; } TestContext.Out.WriteLine($"{name}: {lines} line pixels, {gaps} gaps in theirs, {other} others differ"); if (other > 0) for (int y = 0; y < size && size < 100; y++) TestContext.Out.WriteLine("PIC " + string.Concat(Enumerable.Range(y * size, size).Select(i => ".#0"[Kind(mine, i)])) + "   " + string.Concat(Enumerable.Range(y * size, size).Select(i => Kind(mine, i) == Kind(theirs, i) ? ' ' : ".#0"[Kind(theirs, i)]))); Assert.That(gaps, Is.LessThanOrEqualTo(8)); Assert.That(other, Is.Zero);
    }

    /// <summary>A shape with a picture that changes with the place: a remeshed, reduced and unwrapped copy must show the same at the same places.</summary>
    [TestCase(true)] [TestCase(false)]
    public async Task A_remeshed_model_gets_its_picture_back(bool picture)
    {
        // the ball with UVs of its own (longitude, latitude) and a picture that is smooth across the seam, or with colours at its points
        const int n = 96; var v = new List<float>(); var uv = new List<float>(); var f = new List<int>(); for (int y = 0; y <= n / 2; y++) for (int x = 0; x <= n; x++) { double a = x * 2 * Math.PI / n, b = y * Math.PI / (n / 2); v.AddRange([(float)(.4 * Math.Sin(b) * Math.Cos(a)), (float)(.4 * Math.Cos(b)), (float)(-.4 * Math.Sin(b) * Math.Sin(a))]); uv.AddRange([x / (float)n, y / (n / 2f)]); if (x < n && y < n / 2) { int i = y * (n + 1) + x; f.AddRange([i, i + n + 1, i + n + 2, i, i + n + 2, i + 1]); } }
        // the same at both poles: glTF repeats a picture, so its first and last row run into each other
        static Vector3 Paint(Vector3 p) { p = Vector3.Normalize(p); return new(.5f + .4f * p.X, .5f + .4f * MathF.Cos(4 * p.Y), .5f + .4f * p.Z); } const int w = 512, h = 256; var image = new ImageBatch(1, h, w, 3); var gloss = new ImageBatch(1, h, w, 3); for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { double a = (x + .5) * 2 * Math.PI / w, b = (y + .5) * Math.PI / h; var c = Paint(new((float)(Math.Sin(b) * Math.Cos(a)), (float)Math.Cos(b), (float)(-Math.Sin(b) * Math.Sin(a)))); int o = (y * w + x) * 3; (image.Data[o], image.Data[o + 1], image.Data[o + 2]) = (c.X, c.Y, c.Z); (gloss.Data[o + 1], gloss.Data[o + 2]) = (c.Z, c.X); }
        var old = new Mesh3D([.. v], [.. f]) { Uvs = [.. uv] }; old = picture ? old with { BaseColor = MeshTextures.FromImage(image), MetallicRoughness = MeshTextures.FromImage(gloss) } : old with { Uvs = null, Colors = [.. Enumerable.Range(0, v.Count / 3).SelectMany(i => { var c = Paint(new(v[i * 3], v[i * 3 + 1], v[i * 3 + 2])); return new[] { MeshTextures.ToLinear(c.X), MeshTextures.ToLinear(c.Y), MeshTextures.ToLinear(c.Z) }; })] };
        RemeshTests.TestMeshSource.Mesh = old; using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath())); var registry = new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly).AddAssembly(typeof(RemeshMesh).Assembly).Add<RemeshTests.TestMeshSource>().Add<RemeshTests.TestMeshSink>(); var g = new PromptGraph(); static PromptInput From(string id, int slot = 0) => PromptInput.Link(id, slot);
        g.Add("o", "TestMeshSource", ("number", picture ? 1001L : 1002L)); g.Add("r", "RemeshMesh", ("mesh", From("o")), ("resolution", 64L), ("sign_mode", "sdf")); g.Add("d", "DecimateMesh", ("mesh", From("r")), ("target_face_count", 3000L), ("placement_mode", "midpoint")); g.Add("u", "UnwrapMesh", ("mesh", From("d")), ("segmenter", "pec"), ("resolution", 512L), ("padding", 2L), ("weld_distance", 0.0)); g.Add("n", "MeshSmoothNormals", ("mesh", From("u")), ("crease_angle", 180.0));
        g.Add("b", "BakeTextureFromMesh", ("mesh", From("n")), ("source", From("o")), ("texture_size", 512L)); g.Add("a", "ApplyTextureToMesh", ("mesh", From("n")), ("base_color", From("b")), ("metallic", From("b", 1)), ("roughness", From("b", 2))); g.Add("e", "TestMeshSink", ("mesh", From("a")));
        await new PromptExecutor(registry, new Services(runtime)).ExecuteAsync(g); var made = RemeshTests.TestMeshSink.Mesh!; Assert.That(made.FaceCount, Is.InRange(2990, 3000));
        // no seam shows: points at the same place have the same normal, and it looks outward
        Assert.That(made.Normals, Is.Not.Null); var there = new Dictionary<Vector3, Vector3>(); int seams = 0; for (int i = 0; i < made.VertexCount; i++) { Vector3 at = new(made.Vertices[i * 3], made.Vertices[i * 3 + 1], made.Vertices[i * 3 + 2]), nn = new(made.Normals![i * 3], made.Normals[i * 3 + 1], made.Normals[i * 3 + 2]); Assert.That(Vector3.Dot(nn, Vector3.Normalize(at)), Is.GreaterThan(.97f)); if (there.TryGetValue(at, out var other)) { seams++; Assert.That(Vector3.Distance(nn, other), Is.LessThan(1e-3f)); } else there[at] = nn; } Assert.That(seams, Is.GreaterThan(50));
        // at random places of the new surface, also close to the seams of its pieces
        var random = new Random(4); var shown = MeshTextures.ToImage(made.BaseColor!); var glossy = MeshTextures.ToImage(made.MetallicRoughness!); double worst = 0, sum = 0, worstGloss = 0; const int tries = 20000; for (int t = 0; t < tries; t++)
        {
            int face = random.Next(made.FaceCount); float s = random.NextSingle(), r = random.NextSingle(); if (s + r > 1) (s, r) = (1 - s, 1 - r); Vector3 k = new(1 - s - r, s, r); Vector3 p = default; float x = 0, y = 0; for (int c = 0; c < 3; c++) { int i = made.Faces[face * 3 + c]; p += new Vector3(made.Vertices[i * 3], made.Vertices[i * 3 + 1], made.Vertices[i * 3 + 2]) * k[c]; x += made.Uvs![i * 2] * k[c]; y += made.Uvs[i * 2 + 1] * k[c]; }
            var want = Paint(p); double off = 0; for (int c = 0; c < 3; c++) off = Math.Max(off, Math.Abs(MeshTextures.Sample(shown, x, y, c) - want[c])); worst = Math.Max(worst, off); sum += off; if (picture) worstGloss = Math.Max(worstGloss, Math.Max(Math.Abs(MeshTextures.Sample(glossy, x, y, 1) - want.Z), Math.Abs(MeshTextures.Sample(glossy, x, y, 2) - want.X)));
        }
        TestContext.Out.WriteLine($"{(picture ? "picture" : "colours")}: off by {sum / tries:F4} on average, {worst:F4} at most, gloss {worstGloss:F4}"); Assert.That(sum / tries, Is.LessThan(.006)); Assert.That(worst, Is.LessThan(.08)); Assert.That(worstGloss, Is.LessThan(.08)); File.WriteAllBytes(Path.Combine(TestContext.CurrentContext.WorkDirectory, $"baked-{picture}.glb"), MeshFiles.WriteGlb(made));
    }

    /// <summary>Names, inputs, defaults and limits as in ComfyUI, so that its workflows open and run.</summary>
    [TestCase("UnwrapMesh")] [TestCase("ApplyTextureToMesh")] [TestCase("MeshTextureToImage")] [TestCase("RenderUVAtlas")] [TestCase("BakeNormalMapFromMesh")] [TestCase("BakeAmbientOcclusion")]
    public void The_node_has_ComfyUIs_inputs(string name)
    {
        var mine = new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly).AddAssembly(typeof(UnwrapMesh).Assembly).GetSchema(name)!; var theirs = JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, "object_info_texture.json")))![name]!; Assert.That((mine.DisplayName, mine.Category), Is.EqualTo(((string?)theirs["display_name"], (string?)theirs["category"]))); Assert.That(mine.Outputs.Select(o => o.Name), Is.EqualTo(theirs["output_name"]!.AsArray().Select(o => (string?)o)));
        var want = new[] { "required", "optional" }.SelectMany(g => (theirs["input"]![g] as JsonObject ?? []).Select(p => (p.Key, Optional: g == "optional", Value: p.Value!.AsArray()))).ToArray(); Assert.That(mine.Inputs.Select(i => i.Name), Is.EqualTo(want.Select(w => w.Key))); foreach (var (key, optional, value) in want) { var input = mine.Inputs.Single(i => i.Name == key); Assert.That(input.ListedAsRequired, Is.Not.EqualTo(optional), key); if (value.Count > 1 && value[1]!["default"] is { } d) { static string Text(JsonNode n) => n.GetValueKind() == System.Text.Json.JsonValueKind.Number ? double.Parse(n.ToJsonString(), System.Globalization.CultureInfo.InvariantCulture).ToString("R") : n.ToString(); Assert.That(Text(System.Text.Json.JsonSerializer.SerializeToNode(input.Widget!.Default)!), Is.EqualTo(Text(d)), key); } }
    }

    /// <summary>Tint, metal and roughness of the original's material: in the pictures when the new mesh does not have them, and never twice.</summary>
    [Test]
    public void The_materials_factors_come_along_once()
    {
        var plain = new UnwrapMesh().Execute(Read("sball.glb"), "pec", 256, 2, 0) with { Colors = null, Material = null }; var grey = new ImageBatch(1, 4, 4, 3); Array.Fill(grey.Data, .6f); var old = plain with { BaseColor = MeshTextures.FromImage(grey), Material = new MeshMaterial([.5f, 1, .25f, 1], .3f, .6f, false) }; int inside = Array.FindIndex(MeshTextures.Lay(plain, 128).Face, f => f >= 0) * 3;
        var b = Bake(plain, old, 128); float shown = MeshTextures.ToImage(old.BaseColor!).Data[0]; for (int k = 0; k < 3; k++) Assert.That(MeshTextures.ToLinear(b.Base.Data[inside + k]), Is.EqualTo(MeshTextures.ToLinear(shown) * old.Material.BaseColor[k]).Within(1e-4)); Assert.That((b.Metallic.Data[inside], b.Roughness.Data[inside]), Is.EqualTo((.3f, .6f)));
        b = Bake(plain with { Material = old.Material }, old, 128); Assert.That((b.Base.Data[inside], b.Metallic.Data[inside], b.Roughness.Data[inside]), Is.EqualTo((shown, 1f, 1f)), "the new mesh has the factors itself"); b = Bake(plain, old with { Material = null }, 128); Assert.That((b.Base.Data[inside], b.Metallic.Data[inside], b.Roughness.Data[inside]), Is.EqualTo((shown, 0f, 1f)), "no material: not metal");
        static float Factor(Mesh3D m) { var file = MeshFiles.WriteGlb(m); return (float)JsonNode.Parse(file.AsSpan(20, BitConverter.ToInt32(file, 12)))!["materials"]![0]!["pbrMetallicRoughness"]!["metallicFactor"]!; } Assert.That((Factor(MeshTextures.Apply(plain, grey, null, null, null, null)), Factor(MeshTextures.Apply(plain, grey, grey, null, null, null))), Is.EqualTo((0f, 1f)), "as ComfyUI: a metal picture is not multiplied by 0");
    }

    static ImageBatch Relief(Mesh3D low, Mesh3D high, int size, double cage, bool front) => MeshDetail.NormalsAsync(new HostRays(), low, high, size, cage, front).GetAwaiter().GetResult();
    static ImageBatch Shade(Mesh3D low, Mesh3D high, int size, int samples, double reach, double strength, double bias) => MeshDetail.OcclusionAsync(new HostRays(), low, high, size, samples, reach, strength, bias).GetAwaiter().GetResult();
    static (ImageBatch Base, ImageBatch Metallic, ImageBatch Roughness, ImageBatch Occlusion) Bake(Mesh3D to, Mesh3D from, int size) => MeshTextures.BakeAsync(to, from, size).GetAwaiter().GetResult();

    [TestCase("ball.glb")] [TestCase("two.glb")] [TestCase("sbox.glb")]
    public async Task The_graphics_card_finds_the_same(string file)
    {
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath())); var card = new DeviceRays(runtime.Accelerator); var mesh = Read(file); var finder = new FaceFinder(mesh); var random = new Random(5); const int n = 100000; var places = new float[n * 8]; for (int i = 0; i < n; i++) { int f = random.Next(mesh.FaceCount) * 3; Vector3 At(int k) { int v = mesh.Faces[f + k] * 3; return new(mesh.Vertices[v], mesh.Vertices[v + 1], mesh.Vertices[v + 2]); } float s = random.NextSingle(), r = random.NextSingle(); if (s + r > 1) (s, r) = (1 - s, 1 - r); var d = Vector3.Normalize(new Vector3(random.NextSingle() - .5f, random.NextSingle() - .5f, random.NextSingle() - .5f)); if (i % 50 == 0) d = Vector3.UnitZ; var p = At(0) * (1 - s - r) + At(1) * s + At(2) * r + d * (random.NextSingle() - .5f) * .3f; p.CopyTo(places, i * 8); d.CopyTo(places, i * 8 + 3); (places[i * 8 + 6], places[i * 8 + 7]) = MathF.SinCos(i); }
        foreach (bool front in new[] { true, false }) { var a = await new HostRays().FacingAsync(finder, places, .2f, front, default); var b = await card.FacingAsync(finder, places, .2f, front, default); int other = 0; for (int i = 0; i < n; i++) if ((a[i * 4] < 0) != (b[i * 4] < 0) || a[i * 4] >= 0 && Math.Abs(Math.Abs(a[i * 4 + 3]) - Math.Abs(b[i * 4 + 3])) > 1e-4f) other++; TestContext.Out.WriteLine($"{file} front {front}: {other} of {n} places differ, {a.Where((_, i) => i % 4 == 0).Count(f => f >= 0)} found something"); Assert.That(other, Is.LessThanOrEqualTo(n / 2000), "edges met by a hair"); }
        var ways = new float[64 * 3]; for (int k = 0; k < 64; k++) { float v = (k + .5f) / 64, r = MathF.Sqrt(v); (ways[k * 3], ways[k * 3 + 1], ways[k * 3 + 2]) = (r * MathF.Cos(k * 2.4f), r * MathF.Sin(k * 2.4f), MathF.Sqrt(1 - v)); } var few = places[..(20000 * 8)]; var x = await new HostRays().BlockedAsync(finder, few, ways, .01f, 1, default); var y = await card.BlockedAsync(finder, few, ways, .01f, 1, default); long off = 0; for (int i = 0; i < x.Length; i++) off += Math.Abs(x[i] - y[i]); TestContext.Out.WriteLine($"{file}: {off} of {x.Length * 64} rays differ, {x.Sum()} blocked, on {runtime.Accelerator.Name}"); Assert.That(off, Is.LessThanOrEqualTo(x.Length * 64 / 2000)); Assert.That(x.Sum(), Is.GreaterThan(1000));
    }

    static Mesh3D Sheet(int n, Func<double, double, double> height) { var v = new List<float>(); var uv = new List<float>(); var f = new List<int>(); for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { double a = x / (n - 1.0), b = y / (n - 1.0); v.AddRange([(float)a, (float)b, (float)height(a, b)]); uv.AddRange([(float)a, (float)(1 - b)]); if (x < n - 1 && y < n - 1) { int i = y * n + x; f.AddRange([i, i + 1, i + n + 1, i, i + n + 1, i + n]); } } return new Mesh3D([.. v], [.. f]) { Uvs = [.. uv] }; }

    [TestCase("n_b")] [TestCase("n_w")]
    public void The_relief_is_as_ComfyUIs_with_green_up(string name)
    {
        var high = Sheet(129, name == "n_b" ? (x, y) => .03 * Math.Exp(-((x - .3) * (x - .3) + (y - .8) * (y - .8)) / .01) : (x, y) => .02 * Math.Sin(2 * Math.PI * 3 * x) * Math.Cos(2 * Math.PI * 2 * y)); var theirs = Theirs(name); for (int i = 1; i < theirs.Length; i += 3) theirs[i] = 1 - theirs[i]; Assert.That(Off(Relief(Sheet(2, (_, _) => 0), high, 64, .05, true).Data, theirs), Is.LessThan(2e-3)); if (name == "n_w") return;
        // the bump's upper side looks up: green above a half (glTF 2.0, 3.9.3)
        var mine = Relief(Sheet(2, (_, _) => 0), high, 64, .05, true); Assert.That(mine.Data[((int)((1 - .86) * 64) * 64 + (int)(.3 * 64)) * 3 + 1], Is.EqualTo(.62f).Within(.01f), "calculated: a slope of 0.25"); var away = Relief(Sheet(2, (_, _) => .3), high, 64, .05, true); Assert.That((away.Data.Where((_, i) => i % 3 == 0).Max(), away.Data.Where((_, i) => i % 3 == 2).Min()), Is.EqualTo((.5f, 1f)), "too far away");
        var turned = high with { Faces = [.. high.Faces.Reverse()] }; Assert.That(Relief(Sheet(2, (_, _) => 0), turned, 64, .05, true).Data[1], Is.EqualTo(.5f)); Assert.That(Off(Relief(Sheet(2, (_, _) => 0), turned, 64, .05, false).Data, mine.Data), Is.LessThan(1e-3));
    }

    [TestCase("ao_w", 2.0, .001)] [TestCase("ao_s", .2, .001)] [TestCase("ao_l", 2.0, .05)] [TestCase("ao_wave", .5, .01)]
    public void The_shade_is_as_ComfyUIs(string name, double reach, double bias)
    {
        const float h = .4f; var wall = new Mesh3D([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, h, 0, 0, h], [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]); var high = name == "ao_wave" ? Sheet(129, (x, y) => .02 * Math.Sin(2 * Math.PI * 3 * x) * Math.Cos(2 * Math.PI * 2 * y)) : wall; var theirs = Theirs(name); var mine = Shade(Sheet(2, (_, _) => 0), high, 64, 256, reach, 1, bias).Data;
        // both have noise: the means of blocks of 4 x 4 pixels
        double worst = 0; for (int y = 0; y < 64; y += 4) for (int x = 0; x < 64; x += 4) { double a = 0, b = 0; for (int i = 0; i < 16; i++) { int at = ((y + i / 4) * 64 + x + i % 4) * 3; a += mine[at]; b += theirs[at]; } worst = Math.Max(worst, Math.Abs(a - b) / 16); } TestContext.Out.WriteLine($"{name}: blocks off by {worst:F4} at most, mean {mine.Average():F4} and {theirs.Average():F4}"); Assert.That(worst, Is.LessThan(.015)); Assert.That(mine.Average(), Is.EqualTo(theirs.Average()).Within(.0005));
    }

    [Test]
    public void Rays_find_what_a_look_at_every_face_finds()
    {
        var mesh = Read("two.glb"); var finder = new FaceFinder(mesh); var random = new Random(3); int hits = 0; for (int t = 0; t < 400; t++)
        {
            Vector3 P(float r) => new(random.NextSingle() * 2 * r - r, random.NextSingle() * 2 * r - r, random.NextSingle() * 2 * r - r); var o = P(3); var d = Vector3.Normalize(P(1) - o); if (t % 10 == 0) d = Vector3.UnitX; float least = float.PositiveInfinity;
            for (int f = 0; f < mesh.FaceCount; f++) { Vector3 At(int k) { int v = mesh.Faces[f * 3 + k] * 3; return new(mesh.Vertices[v], mesh.Vertices[v + 1], mesh.Vertices[v + 2]); } Vector3 a = At(0), n = Vector3.Cross(At(1) - a, At(2) - a); float along = Vector3.Dot(n, d); if (along == 0) continue; float s = Vector3.Dot(n, a - o) / along; if (s < 0) continue; var p = o + d * s; bool inside = true; for (int k = 0; k < 3; k++) inside &= Vector3.Dot(Vector3.Cross(At((k + 1) % 3) - At(k), p - At(k)), n) >= 0; if (inside) least = Math.Min(least, s); }
            var hit = finder.Cast(o, d, 0, 100); if (float.IsInfinity(least)) { continue; } hits++; Assert.That(hit.Face, Is.GreaterThanOrEqualTo(0)); Assert.That(hit.Distance, Is.EqualTo(least).Within(1e-3)); Assert.That(finder.Cast(o, d, 0, 100, default, any: true).Face, Is.GreaterThanOrEqualTo(0)); Assert.That(finder.Cast(o, d, 0, least * .99f).Face, Is.EqualTo(-1));
        }
        Assert.That(hits, Is.GreaterThan(80));
    }

    [Test]
    public void The_two_bakes_are_quick()
    {
        var ball = Read("ball.glb"); var to = new UnwrapMesh().Execute(ball, "pec", 1024, 2, 0); var t = System.Diagnostics.Stopwatch.StartNew(); Relief(to, ball, 1024, .05, true); long normals = t.ElapsedMilliseconds; t.Restart(); Shade(to, ball, 1024, 64, .5, 1, .01); TestContext.Out.WriteLine($"1,024 x 1,024: normal map {normals} ms, occlusion {t.ElapsedMilliseconds} ms"); using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath())); var card = new DeviceRays(runtime.Accelerator); for (int k = 0; k < 2; k++) { t.Restart(); MeshDetail.NormalsAsync(card, to, ball, 1024, .05, true).GetAwaiter().GetResult(); normals = t.ElapsedMilliseconds; t.Restart(); MeshDetail.OcclusionAsync(card, to, ball, 1024, 64, .5, 1, .01).GetAwaiter().GetResult(); TestContext.Out.WriteLine($"1,024 x 1,024 on {runtime.Accelerator.Name}: normal map {normals} ms, occlusion {t.ElapsedMilliseconds} ms"); }
    }

    [Test]
    public void The_nearest_face_is_found_at_any_distance()
    {
        var mesh = Read("two.glb"); var finder = new FaceFinder(mesh); var random = new Random(7); Vector3 At(int v) => new(mesh.Vertices[v * 3], mesh.Vertices[v * 3 + 1], mesh.Vertices[v * 3 + 2]); for (int t = 0; t < 300; t++) { var p = new Vector3(random.NextSingle() * 6 - 3, random.NextSingle() * 6 - 3, random.NextSingle() * 6 - 3); float least = float.PositiveInfinity; for (int f = 0; f < mesh.FaceCount; f++) least = Math.Min(least, MeshParts.Nearest(p, At(mesh.Faces[f * 3]), At(mesh.Faces[f * 3 + 1]), At(mesh.Faces[f * 3 + 2])).Distance); var (face, s) = finder.Find(p); var q = At(mesh.Faces[face * 3]) * s.X + At(mesh.Faces[face * 3 + 1]) * s.Y + At(mesh.Faces[face * 3 + 2]) * s.Z; Assert.That(Vector3.Distance(p, q), Is.EqualTo(MathF.Sqrt(least)).Within(1e-4)); }
    }

    [Test]
    public void A_large_picture_is_baked_quickly()
    {
        var ball = Read("ball.glb"); var to = new UnwrapMesh().Execute(ball, "pec", 2048, 2, 0); var t = System.Diagnostics.Stopwatch.StartNew(); MeshTextures.Lay(to, 2048); var lay = t.ElapsedMilliseconds; t.Restart(); var finder = new FaceFinder(ball); var build = t.ElapsedMilliseconds; t.Restart(); int last = -1; for (int i = 0; i < 200000; i++) { int f = i / 40 % to.FaceCount, a = to.Faces[f * 3] * 3; float s = i % 40 / 40f; int c = to.Faces[f * 3 + 1] * 3; last = finder.Find(new(to.Vertices[a] * s + to.Vertices[c] * (1 - s), to.Vertices[a + 1] * s + to.Vertices[c + 1] * (1 - s), to.Vertices[a + 2] * s + to.Vertices[c + 2] * (1 - s)), default, last).Face; } TestContext.Out.WriteLine($"2,048 parts: lay {lay} ms, build {build} ms, 200,000 searches on one core {t.ElapsedMilliseconds} ms, {ball.FaceCount} faces, {Environment.ProcessorCount} cores"); t.Restart(); var b = Bake(to, ball, 2048); TestContext.Out.WriteLine($"2,048 x 2,048: {t.ElapsedMilliseconds} ms"); Assert.That(b.Occlusion.Data.Min(), Is.EqualTo(1f)); int black = 0; for (int i = 0; i < b.Base.Data.Length; i += 3) if (b.Base.Data[i] + b.Base.Data[i + 1] + b.Base.Data[i + 2] == 0) black++; Assert.That(black, Is.Zero, "no ground is left that could run into the pieces from afar"); Assert.That(t.Elapsed.TotalSeconds, Is.LessThan(10));
    }
}
