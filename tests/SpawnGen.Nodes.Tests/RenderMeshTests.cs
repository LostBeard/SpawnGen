using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using SpawnDev.ILGPU.ML;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>Cameras and Render Mesh against ComfyUI's values and pictures (bef11fc, 2026-12-28; Fixtures/mesh3d/README.md).</summary>
public class RenderMeshTests
{
    static string Folder => Path.Combine(TestContext.CurrentContext.TestDirectory, "Fixtures", "mesh3d"); static Mesh3D Read(string file) => MeshFiles.Read(File.ReadAllBytes(Path.Combine(Folder, "in", file)), "glb");
    static Camera3D Orbit(double yaw, double pitch, double distance) { double y = yaw * Math.PI / 180, p = pitch * Math.PI / 180; return Camera3D.LookAt(new Vector3((float)(Math.Sin(y) * Math.Cos(p)), (float)Math.Sin(p), (float)(Math.Cos(y) * Math.Cos(p))) * (float)distance, default); }
    static DynamicChoice Choice(string key, params (string, object?)[] values) => new(key, values.ToDictionary(v => v.Item1, v => v.Item2));

    [TestCase("c0")] [TestCase("c1")] [TestCase("c2")] [TestCase("c3")] [TestCase("p1")] [TestCase("q1")]
    public void The_camera_is_ComfyUIs(string name)
    {
        var node = new CreateCameraInfo(); var made = name switch
        {
            "c0" => node.Execute(Choice("orbit", ("yaw", 0.0), ("pitch", 0.0), ("distance", 4.0))), "c1" => node.Execute(Choice("orbit", ("yaw", 35.0), ("pitch", 20.0), ("distance", 4.0))), "c2" => node.Execute(Choice("orbit", ("yaw", 35.0), ("pitch", 20.0), ("distance", 3.0)), 1, .5, -.25, 10, 50, 2), "c3" => node.Execute(Choice("orbit", ("yaw", 90.0), ("pitch", 0.0), ("distance", 2.0)), camera_type: "orthographic"),
            "p1" => node.Execute(Choice("look_at", ("position_x", 1.0), ("position_y", 2.0), ("position_z", 3.0))), _ => node.Execute(Choice("quaternion", ("position_x", 1.0), ("position_y", 2.0), ("position_z", 3.0), ("quat_x", 0.0), ("quat_y", .38268343), ("quat_z", 0.0), ("quat_w", .92387953))),
        };
        var mine = JsonNode.Parse(JsonSerializer.Serialize(made))!; var theirs = JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, "render", $"cam_{name}.json")))!["text"]!; Same(mine, theirs, name);
        static void Same(JsonNode? a, JsonNode? b, string at) { if (b is JsonObject o) { Assert.That(a!.AsObject().Select(p => p.Key), Is.EqualTo(o.Select(p => p.Key)), at); foreach (var (k, v) in o) Same(a[k], v, $"{at}.{k}"); } else if (b!.GetValueKind() == JsonValueKind.Number) Assert.That((double)a!, Is.EqualTo((double)b).Within(2e-6), at); else Assert.That(a!.ToJsonString(), Is.EqualTo(b.ToJsonString()), at); }
        var back = Camera3D.From(made)!; Assert.That(back.ToValue()["fov"], Is.EqualTo(((DictValue)made)["fov"])); Assert.That(Vector3.Distance(back.Position, Camera3D.From(back.ToValue())!.Position), Is.Zero);
    }

    [TestCase("r_f_solid", "rsq.glb", "solid", 'f')] [TestCase("r_g_solid", "rsq.glb", "solid", 'g')] [TestCase("r_g_normal", "rsq.glb", "normal", 'g')] [TestCase("r_g_depth", "rsq.glb", "depth", 'g')] [TestCase("r_z_depth", "rsq.glb", "depth", 'z')] [TestCase("r_default", "rsq.glb", "solid", ' ')]
    [TestCase("q_ballsolid", "sball.glb", "solid", 'c')] [TestCase("q_ballnormal", "sball.glb", "normal", 'c')] [TestCase("q_ballvc", "sball.glb", "vertex colors", 'c')] [TestCase("q_boxtex", "a.glb", "texture", 'g')] [TestCase("q_boxsolid", "a.glb", "solid", 'g')] [TestCase("q_boxnormal", "a.glb", "normal", 'g')]
    [TestCase("q_d_far", "rfar.glb", "solid", ' ')] [TestCase("q_d_ball", "sball.glb", "solid", ' ')] [TestCase("q_d_box", "a.glb", "solid", ' ')] [TestCase("q_back", "rback.glb", "solid", 'g')] [TestCase("q_wide", "rsq.glb", "solid", ' ')] [TestCase("q_tall", "rsq.glb", "solid", ' ')] [TestCase("q_movedq", "rsq.glb", "solid", 'c')]
    public async Task The_picture_is_ComfyUIs(string name, string file, string mode, char view)
    {
        var path = Directory.GetFiles(Path.Combine(Folder, "render"), $"{name}_value_*.raw").Single(); var size = Path.GetFileNameWithoutExtension(path).Split('_')[^1].Split('x').Select(int.Parse).ToArray(); var bytes = File.ReadAllBytes(path); var theirs = new float[bytes.Length / 4]; Buffer.BlockCopy(bytes, 0, theirs, 0, bytes.Length);
        Camera3D? camera = view switch { 'f' => Orbit(0, 0, 4), 'g' => Orbit(35, 20, 4), 'z' => Orbit(0, 0, 4) with { Zoom = 2 }, 'c' => Orbit(0, 0, 6), _ => null }; var mesh = Read(file); if (name == "q_movedq") mesh = Camera3D.Place(mesh, new ArrayValue([JsonLiteral.FromJson(JsonDocument.Parse("""{"position":{"x":0.5,"y":0.25,"z":0},"quaternion":{"x":0,"y":0.24740396,"z":0,"w":0.96891242},"scale":{"x":2,"y":1,"z":1}}""").RootElement)]));
        var ground = name[0] == 'r' ? new[] { 32 / 255f, 64 / 255f, 96 / 255f } : [0f, 0f, 0f]; var (image, mask) = await MeshRender.DrawAsync(new HostRays(), mesh, mode, size[2], size[1], ground, camera); Assert.That(image.Data, Has.Length.EqualTo(theirs.Length)); int other = 0; double worst = 0; for (int i = 0; i < theirs.Length; i += 3) { double off = Math.Max(Math.Abs(image.Data[i] - theirs[i]), Math.Max(Math.Abs(image.Data[i + 1] - theirs[i + 1]), Math.Abs(image.Data[i + 2] - theirs[i + 2]))); if (off > 2e-3) other++; else worst = Math.Max(worst, off); }
        TestContext.Out.WriteLine($"{name}: {other} of {theirs.Length / 3} pixels differ, the others by {worst:F5} at most, {mask.Data.Count(v => v == 1)} covered"); Assert.That(other, Is.LessThanOrEqualTo(theirs.Length / 3 / 500), "edges met by a hair");
    }

    [Test]
    public async Task The_graphics_card_draws_the_same()
    {
        using var runtime = new MlRuntime(new FolderModelSource(Path.GetTempPath())); var mesh = Read("a.glb"); var camera = Orbit(35, 20, 8); var a = await MeshRender.DrawAsync(new HostRays(), mesh, "texture", 256, 192, [0, 0, 0], camera); var t = System.Diagnostics.Stopwatch.StartNew(); var b = await MeshRender.DrawAsync(new DeviceRays(runtime.Accelerator), mesh, "texture", 256, 192, [0, 0, 0], camera); int other = 0; for (int i = 0; i < a.Image.Data.Length; i++) if (Math.Abs(a.Image.Data[i] - b.Image.Data[i]) > 1e-3) other++; TestContext.Out.WriteLine($"{other} values differ, {t.ElapsedMilliseconds} ms"); Assert.That(other, Is.LessThan(150)); Assert.That(a.Mask.Data.Sum(), Is.GreaterThan(1000));
    }

    [Test]
    public void The_angle_in_words_is_ComfyUIs()
    {
        var node = new CameraAngle(); foreach (var c in JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, "angle.json")))!.AsArray()) { var (camera, prompt) = node.Execute((long)c![0]!, (long)c[1]!, (double)c[2]!); Assert.That(prompt, Is.EqualTo((string?)c[3])); var mine = JsonNode.Parse(JsonSerializer.Serialize(camera))!; Assert.That(mine.AsObject().Select(p => p.Key).Order(), Is.EqualTo(c[4]!.AsObject().Select(p => p.Key).Order())); foreach (var k in "xyz") Assert.That((double)mine["position"]![$"{k}"]!, Is.EqualTo((double)c[4]!["position"]![$"{k}"]!).Within(1e-5)); Assert.That((double)mine["zoom"]!, Is.EqualTo((double)c[4]!["zoom"]!).Within(1e-9)); }
        string Words(long h, long v, double z) => node.Execute(h, v, z).Prompt; string[] at = [Words(22, 0, 5), Words(23, 0, 5), Words(337, 0, 5), Words(338, 0, 5), Words(0, -16, 5), Words(0, -15, 5), Words(0, 14, 5), Words(0, 15, 5), Words(0, 44, 5), Words(0, 45, 5), Words(0, 0, 1.9), Words(0, 0, 2), Words(0, 0, 5.9), Words(0, 0, 6)];
        Assert.That(at.Select(s => s.Replace(" shot", "").Replace(" view", "")), Is.EqualTo(new[] { "front eye-level medium", "front-right quarter eye-level medium", "front-left quarter eye-level medium", "front eye-level medium", "front low-angle medium", "front eye-level medium", "front eye-level medium", "front elevated medium", "front elevated medium", "front high-angle medium", "front eye-level wide", "front eye-level medium", "front eye-level medium", "front eye-level close-up" }));
    }

    [Test]
    public async Task Preview_and_save_pass_the_view_on()
    {
        var store = new MemoryResultStore(); var services = new One(store); var model = new Model3D(File.ReadAllBytes(Path.Combine(Folder, "in", "a.glb"))); var camera = Orbit(35, 20, 4).ToValue(); var other = Orbit(0, 0, 4).ToValue(); var state = new DictValue { ["camera_info"] = camera };
        var a = await new Preview3DAdvanced().ExecuteAsync(model, services, state, 640, 480); Assert.That((a.Camera, a.Width, a.Height, a.Model), Is.EqualTo((camera, 640L, 480L, model))); Assert.That(((List<object?>)a.Ui["camera_info"]!)[0], Is.SameAs(camera)); Assert.That((a.Info as ArrayValue)!, Is.Empty);
        Assert.That((await new Preview3DAdvanced().ExecuteAsync(model, services, state, camera_info: other)).Camera, Is.SameAs(other), "a connected camera comes first"); Assert.That((await new Preview3DAdvanced().ExecuteAsync(model, services, JsonLiteral.ToJson(state))).Camera, Is.Not.Null, "the state as its text"); Assert.That((await new Preview3DAdvanced().ExecuteAsync(model, services, "")).Camera, Is.Null);
        var s = await new Save3DAdvanced().ExecuteAsync(model, services, "adv/x", state); Assert.That(((ResultFile)((List<object>)s.Ui["3d"]!)[0]).Filename, Is.EqualTo("x_00001.glb"));
    }
    sealed class One(object one) : IServiceProvider { public object? GetService(Type type) => type.IsInstanceOfType(one) ? one : null; }

    [TestCase("RenderMesh")] [TestCase("CreateCameraInfo")] [TestCase("CameraAngle")]
    public void The_node_has_ComfyUIs_inputs(string name)
    {
        var mine = new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly).AddAssembly(typeof(RenderMesh).Assembly).GetSchema(name)!; var theirs = JsonNode.Parse(File.ReadAllText(Path.Combine(Folder, "object_info_camera.json")))![name]!; Assert.That((mine.DisplayName, mine.Category), Is.EqualTo(((string?)theirs["display_name"], (string?)theirs["category"]))); Assert.That(mine.Outputs.Select(o => o.Name), Is.EqualTo(theirs["output_name"]!.AsArray().Select(o => (string?)o)));
        var want = new[] { "required", "optional" }.SelectMany(g => (theirs["input"]![g] as JsonObject ?? []).Select(p => p.Key)); Assert.That(mine.Inputs.Select(i => i.Name).Where(i => !i.Contains('.')), Is.EqualTo(want));
    }
}
