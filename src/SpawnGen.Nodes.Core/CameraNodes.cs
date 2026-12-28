using System.Numerics;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>A camera in the 3D viewer's world: Y up, looking along its own -Z (three.js), field of view vertical and in degrees.</summary>
public sealed record Camera3D(Vector3 Position, Vector3 Target, Quaternion Turn, double Fov = 35, double Zoom = 1, string Type = "perspective", bool CustomUp = false)
{
    /// <summary>Looking from one place to another, upright, or rolled about the direction of view.</summary>
    public static Camera3D LookAt(Vector3 position, Vector3 target, double roll = 0)
    {
        var back = MeshFiles.Unit(position - target); if (back == default) back = Vector3.UnitZ; var right = MeshFiles.Unit(Vector3.Cross(Vector3.UnitY, back)); if (right == default) right = Vector3.UnitX; var up = Vector3.Cross(back, right);
        var turn = Quaternion.CreateFromRotationMatrix(new Matrix4x4(right.X, right.Y, right.Z, 0, up.X, up.Y, up.Z, 0, back.X, back.Y, back.Z, 0, 0, 0, 0, 1)); if (roll != 0) turn = Quaternion.Normalize(turn * Quaternion.CreateFromAxisAngle(Vector3.UnitZ, (float)(roll * Math.PI / 180))); return new(position, target, turn, CustomUp: roll != 0);
    }

    /// <summary>From the front, 40 degrees, so far away that the mesh fits: the radius of the sphere around it / 0.35.</summary>
    public static Camera3D Front(Mesh3D mesh)
    {
        var (low, high) = Meshes.Bounds(mesh.Vertices); var middle = (low + high) / 2; float radius = 0; for (int v = 0; v < mesh.VertexCount; v++) radius = Math.Max(radius, Vector3.Distance(middle, MeshFiles.At(mesh.Vertices, v))); return LookAt(middle + Vector3.UnitZ * (Math.Max(radius, 1e-6f) / .35f), middle) with { Fov = 40 };
    }

    public DictValue ToValue()
    {
        static DictValue V(Vector3 v) => new() { ["x"] = (double)v.X, ["y"] = (double)v.Y, ["z"] = (double)v.Z }; var d = new DictValue { ["position"] = V(Position), ["target"] = V(Target), ["quaternion"] = new DictValue { ["x"] = (double)Turn.X, ["y"] = (double)Turn.Y, ["z"] = (double)Turn.Z, ["w"] = (double)Turn.W } }; if (CustomUp) d["useCustomUp"] = true; d["fov"] = Fov; d["cameraType"] = Type; d["zoom"] = Zoom; return d;
    }

    /// <summary>A viewer's or a node's camera; null when it says no position.</summary>
    public static Camera3D? From(object? value)
    {
        if (value is not DictValue d || Vector(d, "position") is not { } position) return null; var target = Vector(d, "target"); var camera = LookAt(position, target ?? default);
        // the target says where it looks; the quaternion counts only for a tilted camera (useCustomUp), or when there is no target
        bool own = d.TryGetValue("useCustomUp", out var c) && c is true; if ((own || target is null) && Turned(d) is { } turn) camera = camera with { Turn = turn, CustomUp = own }; return camera with { Fov = Number(d, "fov") is > 0 and var f ? f : 40, Zoom = Number(d, "zoom") is > 0 and var z ? z : 1, Type = d.TryGetValue("cameraType", out var t) && t is string s ? s : "perspective" };
    }

    static double? Number(DictValue d, string name) => d.TryGetValue(name, out var v) && v is not null and not string and not bool and IConvertible ? Convert.ToDouble(v, System.Globalization.CultureInfo.InvariantCulture) : null;
    static Vector3? Vector(DictValue d, string name) => d.TryGetValue(name, out var v) && v is DictValue p ? new((float)(Number(p, "x") ?? 0), (float)(Number(p, "y") ?? 0), (float)(Number(p, "z") ?? 0)) : null;
    static Quaternion? Turned(DictValue d) { if (!d.TryGetValue("quaternion", out var v) || v is not DictValue q) return null; var turn = new Quaternion((float)(Number(q, "x") ?? 0), (float)(Number(q, "y") ?? 0), (float)(Number(q, "z") ?? 0), (float)(Number(q, "w") ?? 0)); return turn.LengthSquared() > 1e-12f ? Quaternion.Normalize(turn) : null; }

    /// <summary>The mesh as a viewer's model_3d_info places it: its size, then its turn, then its position. The list's first entry counts; angles instead of a quaternion are taken too (three.js order XYZ), which ComfyUI refuses.</summary>
    public static Mesh3D Place(Mesh3D mesh, object? info)
    {
        if ((info is IEnumerable<object?> list ? list.FirstOrDefault() : info) is not DictValue d) return mesh; var scale = Vector(d, "scale") ?? Vector3.One; var move = Vector(d, "position") ?? default;
        var turn = Turned(d) ?? (Vector(d, "rotation") is { } r ? Quaternion.CreateFromAxisAngle(Vector3.UnitX, r.X) * Quaternion.CreateFromAxisAngle(Vector3.UnitY, r.Y) * Quaternion.CreateFromAxisAngle(Vector3.UnitZ, r.Z) : Quaternion.Identity); if (scale == Vector3.One && move == default && turn.IsIdentity) return mesh;
        var vertices = new float[mesh.Vertices.Length]; for (int v = 0; v < vertices.Length; v += 3) (Vector3.Transform(new Vector3(mesh.Vertices[v], mesh.Vertices[v + 1], mesh.Vertices[v + 2]) * scale, turn) + move).CopyTo(vertices, v); float[]? normals = null; if (mesh.Normals is { } n) { normals = new float[n.Length]; var by = new Vector3(1 / scale.X, 1 / scale.Y, 1 / scale.Z); for (int v = 0; v < n.Length; v += 3) MeshFiles.Unit(Vector3.Transform(new Vector3(n[v], n[v + 1], n[v + 2]) * by, turn)).CopyTo(normals, v); }
        return mesh with { Vertices = vertices, Normals = normals, Tangents = null };
    }
}

/// <summary>Draws a mesh from a camera, one ray for each pixel (rules measured with ComfyUI bef11fc: Fixtures/mesh3d/README.md, "Render Mesh").</summary>
public static class MeshRender
{
    public static async Task<(ImageBatch Image, MaskBatch Mask)> DrawAsync(IMeshRays rays, Mesh3D mesh, string mode, int width, int height, float[] background, Camera3D? camera, CancellationToken ct = default)
    {
        if (mesh.FaceCount == 0) throw new ArgumentException("Render Mesh: the mesh has no faces."); camera ??= Camera3D.Front(mesh); var picture = mode is "auto" or "texture" && mesh.BaseColor is { } b && mesh.Uvs is not null ? MeshTextures.ToImage(b) : null; bool colors = picture is null && mode is "auto" or "vertex colors" && mesh.Colors is not null;
        Vector3 right = Vector3.Transform(Vector3.UnitX, camera.Turn), up = Vector3.Transform(Vector3.UnitY, camera.Turn), back = Vector3.Transform(Vector3.UnitZ, camera.Turn); float half = (float)(Math.Tan(camera.Fov * Math.PI / 360) / camera.Zoom), step = 2 * half / height; int n = width * height; var places = new float[n * IMeshRays.Stride];
        await Breathing.RowsAsync(height, ct, y => { for (int x = 0; x < width; x++) { int o = (y * width + x) * IMeshRays.Stride; camera.Position.CopyTo(places, o); Vector3.Normalize(right * ((x + .5f - width / 2f) * step) - up * ((y + .5f - height / 2f) * step) - back).CopyTo(places, o + 3); } });
        var (low, high) = Meshes.Bounds(mesh.Vertices); float far = Vector3.Distance(camera.Position, (low + high) / 2) + Vector3.Distance(low, high); var hits = await rays.FirstAsync(new FaceFinder(mesh), places, far, ct);
        float nearest = float.PositiveInfinity, farthest = float.NegativeInfinity; if (mode == "depth") for (int i = 0; i < n; i++) if (hits[i * 4] >= 0) { nearest = Math.Min(nearest, hits[i * 4 + 3]); farthest = Math.Max(farthest, hits[i * 4 + 3]); }
        var image = new ImageBatch(1, height, width, 3); var mask = new MaskBatch(1, height, width); int cs = mesh.ColorSize;
        await Breathing.RowsAsync(height, ct, y =>
        {
            for (int i = y * width; i < (y + 1) * width; i++)
            {
                int f = (int)hits[i * 4]; Vector3 c = new(background[0], background[1], background[2]); if (f >= 0)
                {
                    mask.Data[i] = 1; float v = hits[i * 4 + 1], w = hits[i * 4 + 2], u = 1 - v - w; int a = mesh.Faces[f * 3], e = mesh.Faces[f * 3 + 1], g = mesh.Faces[f * 3 + 2]; Vector3 Mix(float[] d) => MeshFiles.At(d, a) * u + MeshFiles.At(d, e) * v + MeshFiles.At(d, g) * w; var ray = new Vector3(places[i * 8 + 3], places[i * 8 + 4], places[i * 8 + 5]);
                    if (mode == "depth") c = new(farthest > nearest ? (farthest - hits[i * 4 + 3]) / (farthest - nearest) : 1);
                    else if (picture is not null) { float s = mesh.Uvs![a * 2] * u + mesh.Uvs[e * 2] * v + mesh.Uvs[g * 2] * w, t = mesh.Uvs[a * 2 + 1] * u + mesh.Uvs[e * 2 + 1] * v + mesh.Uvs[g * 2 + 1] * w; c = new(MeshTextures.Sample(picture, s, t, 0, hold: true), MeshTextures.Sample(picture, s, t, 1, hold: true), MeshTextures.Sample(picture, s, t, 2, hold: true)); }
                    else if (colors && mode != "normal") { Vector3 Shown(int at) => new(MathF.Pow(Math.Clamp(mesh.Colors![at * cs], 0, 1), 1 / 2.2f), MathF.Pow(Math.Clamp(mesh.Colors[at * cs + 1], 0, 1), 1 / 2.2f), MathF.Pow(Math.Clamp(mesh.Colors[at * cs + 2], 0, 1), 1 / 2.2f)); c = Shown(a) * u + Shown(e) * v + Shown(g) * w; }      // points' colours are linear; ComfyUI takes the power 1 / 2.2 for sRGB, before mixing
                    else
                    {
                        var p = MeshFiles.At(mesh.Vertices, a); var flat = MeshFiles.Unit(Vector3.Cross(MeshFiles.At(mesh.Vertices, e) - p, MeshFiles.At(mesh.Vertices, g) - p)); if (Vector3.Dot(flat, ray) > 0) flat = -flat; var normal = mode == "normal" && mesh.Normals is { } d ? MeshFiles.Unit(Mix(d)) : flat;
                        c = mode == "normal" ? new Vector3(Vector3.Dot(normal, right), Vector3.Dot(normal, up), Vector3.Dot(normal, back)) * .5f + new Vector3(.5f) : new(.72f * Math.Max(.15f, -Vector3.Dot(flat, ray)));
                    }
                }
                c.CopyTo(image.Data, i * 3);
            }
        });
        return (image, mask);
    }
}

/// <summary>Create Camera Info: a camera from numbers.</summary>
[Node("CreateCameraInfo", Category = "3d", DisplayName = "Create Camera Info", OutputNames = ["camera_info"], OutputTypes = ["LOAD3D_CAMERA"], Description = "Makes a camera for Render Mesh and the 3D viewers: around a target by angles, from a place to a target, or by place and rotation. The world is Y-up, in the viewer's units.")]
public sealed class CreateCameraInfo
{
    static DynamicInput[] Place() => [DynamicInput.Float("position_x", 4, -1000, 1000, .01), DynamicInput.Float("position_y", 4, -1000, 1000, .01), DynamicInput.Float("position_z", 4, -1000, 1000, .01)];
    public static IReadOnlyList<DynamicOption> Modes() =>
    [
        new("orbit", DynamicInput.Float("yaw", 35, -360, 360, 1, "Around the target: 0 is the front, 90 its right side."), DynamicInput.Float("pitch", 30, -89, 89, 1, "Above 0 it looks down on the target."), DynamicInput.Float("distance", 4, .01, 1000, .01)), new("look_at", Place()),
        new("quaternion", [.. Place(), DynamicInput.Float("quat_x", 0, -1, 1, .001), DynamicInput.Float("quat_y", 0, -1, 1, .001), DynamicInput.Float("quat_z", 0, -1, 1, .001), DynamicInput.Float("quat_w", 1, -1, 1, .001)]),
    ];

    public object Execute([DynamicCombo(nameof(Modes)), Input(Tooltip = "How the camera is given.")] DynamicChoice mode, [Input(Min = -1000, Max = 1000, Step = .01, Tooltip = "What it looks at. Not used with quaternion.")] double target_x = 0, [Input(Min = -1000, Max = 1000, Step = .01)] double target_y = 0, [Input(Min = -1000, Max = 1000, Step = .01)] double target_z = 0,
        [Input(Min = -180, Max = 180, Step = 1, Tooltip = "Tilts the camera sideways, in degrees.")] double roll = 0, [Input(Min = 1, Max = 120, Step = 1, Tooltip = "Vertical field of view in degrees.")] double fov = 35, [Input(Min = .01, Max = 100, Step = .01, Tooltip = "Above 1 it shows less, larger.")] double zoom = 1, [Input(Options = ["perspective", "orthographic"])] string camera_type = "perspective", [Input(Type = "CAMERA_INFO_STATE", Socketless = true)] object? camera_info_state = null)
    {
        double At(string name, double or) => mode.Get(name, or); var target = new Vector3((float)target_x, (float)target_y, (float)target_z); Camera3D camera; if (mode.Key == "orbit") { double yaw = At("yaw", 35) * Math.PI / 180, pitch = At("pitch", 30) * Math.PI / 180; camera = Camera3D.LookAt(target + new Vector3((float)(Math.Sin(yaw) * Math.Cos(pitch)), (float)Math.Sin(pitch), (float)(Math.Cos(yaw) * Math.Cos(pitch))) * (float)At("distance", 4), target, roll); }
        else
        {
            var place = new Vector3((float)At("position_x", 4), (float)At("position_y", 4), (float)At("position_z", 4)); if (mode.Key == "look_at") camera = Camera3D.LookAt(place, target, roll); else { var q = new Quaternion((float)At("quat_x", 0), (float)At("quat_y", 0), (float)At("quat_z", 0), (float)At("quat_w", 1)); q = q.LengthSquared() > 1e-12f ? Quaternion.Normalize(q) : Quaternion.Identity; if (roll != 0) q *= Quaternion.CreateFromAxisAngle(Vector3.UnitZ, (float)(roll * Math.PI / 180)); camera = new(place, place - Vector3.Transform(Vector3.UnitZ, q), q, CustomUp: true); }
        }
        return (camera with { Fov = fov, Zoom = zoom, Type = camera_type }).ToValue();
    }
}

/// <summary>Compose Camera Angle Prompt: an angle as a camera and in the words picture models know (limits measured with ComfyUI bef11fc: Fixtures/mesh3d/angle.py).</summary>
[Node("CameraAngle", Category = "3d", DisplayName = "Compose Camera Angle Prompt", OutputNames = ["camera_info", "prompt"], OutputTypes = ["LOAD3D_CAMERA", null], Description = "Turns a camera angle into words for a picture model, such as \"front-right quarter view elevated shot medium shot\", and into a camera for Render Mesh.")]
public sealed class CameraAngle
{
    static readonly string[] Around = ["front view", "front-right quarter view", "right side view", "back-right quarter view", "back view", "back-left quarter view", "left side view", "front-left quarter view"];

    public (object Camera, string Prompt) Execute([Input(Min = 0, Max = 360, Tooltip = "Around the subject, in degrees: 0 is its front, 90 its right side, 180 its back.")] long horizontal_angle = 0, [Input(Min = -30, Max = 60, Tooltip = "Below 0 from below, above 0 from above.")] long vertical_angle = 0,
        [Input(Min = 0, Max = 10, Step = .1, Tooltip = "0 is a wide shot, 10 a close-up.")] double zoom = 5, [Input(Tooltip = "Not used here: ComfyUI shows it in its preview.")] ImageBatch? image = null, [Input(Tooltip = "Not used: kept from ComfyUI's workflows.")] string view = "")
    {
        double yaw = horizontal_angle * Math.PI / 180, pitch = vertical_angle * Math.PI / 180; var camera = Camera3D.LookAt(new Vector3((float)(Math.Sin(yaw) * Math.Cos(pitch)), (float)Math.Sin(pitch), (float)(Math.Cos(yaw) * Math.Cos(pitch))) * 6, default) with { Fov = 35, Zoom = 1 + zoom * .0875 };
        var value = camera.ToValue(); value.Remove("quaternion"); return (value, $"{Around[(horizontal_angle * 2 + 45) / 90 % 8]} {(vertical_angle < -15 ? "low-angle" : vertical_angle < 15 ? "eye-level" : vertical_angle < 45 ? "elevated" : "high-angle")} shot {(zoom < 2 ? "wide shot" : zoom < 6 ? "medium shot" : "close-up")}");
    }
}
