using System.Globalization;
using System.Numerics;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>What the mesh nodes do (rules measured with ComfyUI bef11fc: tests/SpawnGen.Nodes.Tests/Fixtures/mesh3d/README.md).</summary>
public static class Meshes
{
    public static (Vector3 Low, Vector3 High) Bounds(float[] vertices)
    {
        if (vertices.Length == 0) return default;
        Vector3 low = new(float.PositiveInfinity), high = new(float.NegativeInfinity);
        for (int i = 0; i < vertices.Length / 3; i++) { var p = MeshFiles.At(vertices, i); low = Vector3.Min(low, p); high = Vector3.Max(high, p); }
        return (low, high);
    }

    /// <summary>
    /// One mesh of several, one after another. UVs are 0 and colours 1 where a part has none, and colours have four values if one part's have. Normals and material
    /// are not kept; of the pictures the base colour of the first part that has one is.
    /// </summary>
    public static Mesh3D Join(IReadOnlyList<Mesh3D> parts)
    {
        int count = parts.Sum(p => p.VertexCount), size = parts.Max(p => p.ColorSize), at = 0, f = 0;
        var vertices = new float[count * 3]; var faces = new int[parts.Sum(p => p.Faces.Length)];
        var uvs = parts.Any(p => p.Uvs is not null) ? new float[count * 2] : null; var colors = size > 0 ? new float[count * size] : null; if (colors is not null) Array.Fill(colors, 1f);
        foreach (var part in parts)
        {
            part.Vertices.CopyTo(vertices, at * 3); part.Uvs?.CopyTo(uvs!, at * 2); foreach (int face in part.Faces) faces[f++] = face + at;
            if (part.Colors is { } from) for (int i = 0, own = part.ColorSize; i < part.VertexCount; i++) from.AsSpan(i * own, own).CopyTo(colors.AsSpan((at + i) * size));
            at += part.VertexCount;
        }
        return new Mesh3D(vertices, faces) { Uvs = uvs, Colors = colors, BaseColor = parts.FirstOrDefault(p => p.BaseColor is not null)?.BaseColor };
    }

    public static Mesh3D Rotate(Mesh3D mesh, Quaternion turn)
    {
        float[] Turned(float[] v) { var to = new float[v.Length]; for (int i = 0; i < v.Length / 3; i++) MeshFiles.Put(to, i, Vector3.Transform(MeshFiles.At(v, i), turn)); return to; }
        return mesh with { Vertices = Turned(mesh.Vertices), Normals = mesh.Normals is { } n ? Turned(n) : null, Tangents = mesh.Tangents is { } t ? TurnedTangents(t) : null };
        float[] TurnedTangents(float[] t) { var to = (float[])t.Clone(); for (int i = 0; i < t.Length; i += 4) { var v = Vector3.Transform(new(t[i], t[i + 1], t[i + 2]), turn); (to[i], to[i + 1], to[i + 2]) = (v.X, v.Y, v.Z); } return to; }
    }

    /// <summary>For each vertex the number of its group: those in one cell of a grid of <paramref name="cell"/> that begins at the lowest corner, cells in the order of x, y, z.</summary>
    static (int[] Group, int Count) Cells(float[] vertices, double cell)
    {
        int count = vertices.Length / 3; var low = Bounds(vertices).Low; var key = new (long X, long Y, long Z)[count]; var order = new int[count];
        long On(float v, float from) => (long)Math.Round(((double)v - from) / cell, MidpointRounding.ToEven);
        for (int i = 0; i < count; i++) { key[i] = (On(vertices[i * 3], low.X), On(vertices[i * 3 + 1], low.Y), On(vertices[i * 3 + 2], low.Z)); order[i] = i; }
        Array.Sort(((long X, long Y, long Z)[])key.Clone(), order); var group = new int[count]; int groups = 0;
        for (int i = 0; i < count; i++) { if (i > 0 && key[order[i]] != key[order[i - 1]]) groups++; group[order[i]] = groups; }
        return (group, count == 0 ? 0 : groups + 1);
    }

    static double Diagonal(float[] vertices) { var (low, high) = Bounds(vertices); return Vector3.Distance(low, high); }

    public static Mesh3D Weld(Mesh3D mesh, double relative, double absolute)
    {
        double cell = absolute > 0 ? absolute : relative * Diagonal(mesh.Vertices); if (!(cell > 0)) return mesh;
        var (group, count) = Cells(mesh.Vertices, cell); if (count == mesh.VertexCount) return mesh with { Uvs = null, Normals = null };      // nothing lies together: the points keep their order
        var members = new int[count]; foreach (int g in group) members[g]++;
        float[]? Mean(float[]? from, int size)
        {
            if (from is null) return null;
            var sum = new double[count * size]; for (int i = 0; i < group.Length; i++) for (int k = 0; k < size; k++) sum[group[i] * size + k] += from[i * size + k];
            var mean = new float[sum.Length]; for (int i = 0; i < mean.Length; i++) mean[i] = (float)(sum[i] / members[i / size]); return mean;
        }
        return mesh with { Vertices = Mean(mesh.Vertices, 3)!, Colors = Mean(mesh.Colors, mesh.ColorSize), Faces = Array.ConvertAll(mesh.Faces, v => group[v]), Uvs = null, Normals = null };
    }

    /// <summary>A normal for every vertex: the sum of its faces' cross products, so that a large face counts more.</summary>
    public static Mesh3D Smooth(Mesh3D mesh, double crease)
    {
        int faces = mesh.FaceCount; var cross = new Vector3[faces];
        for (int f = 0; f < faces; f++) { var a = MeshFiles.At(mesh.Vertices, mesh.Faces[f * 3]); cross[f] = Vector3.Cross(MeshFiles.At(mesh.Vertices, mesh.Faces[f * 3 + 1]) - a, MeshFiles.At(mesh.Vertices, mesh.Faces[f * 3 + 2]) - a); }
        if (crease >= 180)
        {
            // points at one place are smoothed together, though each stays a vertex of its own
            double cell = 1e-5 * Diagonal(mesh.Vertices); var (group, count) = cell > 0 ? Cells(mesh.Vertices, cell) : ([.. Enumerable.Range(0, mesh.VertexCount)], mesh.VertexCount);
            var sum = Sums(cross, i => group[mesh.Faces[i]], count, mesh.Faces.Length); var normals = new float[mesh.Vertices.Length]; for (int i = 0; i < group.Length; i++) MeshFiles.Put(normals, i, sum[group[i]]);
            return mesh with { Normals = normals };
        }
        // a corner's group: the faces at the vertex that hang together over edges that two faces share and that bend by no more than the angle
        var set = new int[mesh.Faces.Length]; for (int i = 0; i < set.Length; i++) set[i] = i;
        int Root(int i) { while (set[i] != i) i = set[i] = set[set[i]]; return i; }
        var edges = new Dictionary<(int, int), (int First, int Second, int Faces)>(); int Corner(int face, int vertex) => mesh.Faces[face * 3] == vertex ? face * 3 : mesh.Faces[face * 3 + 1] == vertex ? face * 3 + 1 : face * 3 + 2;
        for (int f = 0; f < faces; f++)
            for (int k = 0; k < 3; k++)
            {
                int a = mesh.Faces[f * 3 + k], b = mesh.Faces[f * 3 + (k + 1) % 3]; var key = a < b ? (a, b) : (b, a);
                edges[key] = edges.TryGetValue(key, out var e) ? (e.First, f, e.Faces + 1) : (f, -1, 1);
            }
        double least = Math.Cos(crease * Math.PI / 180);
        foreach (var ((a, b), e) in edges)
        {
            if (e.Faces != 2 || a == b || Vector3.Dot(MeshFiles.Unit(cross[e.First]), MeshFiles.Unit(cross[e.Second])) < least) continue;
            set[Root(Corner(e.First, a))] = Root(Corner(e.Second, a)); set[Root(Corner(e.First, b))] = Root(Corner(e.Second, b));
        }
        var number = new Dictionary<int, int>(); var from = new List<int>(); var corners = new int[mesh.Faces.Length];
        for (int i = 0; i < corners.Length; i++) { int root = Root(i); if (!number.TryGetValue(root, out int n)) { number[root] = n = from.Count; from.Add(mesh.Faces[i]); } corners[i] = n; }
        float[]? Take(float[]? values, int size) { if (values is null) return null; var to = new float[from.Count * size]; for (int i = 0; i < from.Count; i++) values.AsSpan(from[i] * size, size).CopyTo(to.AsSpan(i * size)); return to; }
        var split = Sums(cross, i => corners[i], from.Count, corners.Length); var result = new float[from.Count * 3]; for (int i = 0; i < from.Count; i++) MeshFiles.Put(result, i, split[i]);
        return mesh with { Vertices = Take(mesh.Vertices, 3)!, Uvs = Take(mesh.Uvs, 2), Colors = Take(mesh.Colors, mesh.ColorSize), Faces = corners, Normals = result };
    }

    static Vector3[] Sums(Vector3[] cross, Func<int, int> place, int count, int corners)
    {
        var sum = new double[count * 3]; for (int i = 0; i < corners; i++) { int p = place(i) * 3; var c = cross[i / 3]; sum[p] += c.X; sum[p + 1] += c.Y; sum[p + 2] += c.Z; }
        var result = new Vector3[count];
        for (int i = 0; i < count; i++) { double x = sum[i * 3], y = sum[i * 3 + 1], z = sum[i * 3 + 2], length = Math.Sqrt(x * x + y * y + z * z); if (length > 1e-20) result[i] = new((float)(x / length), (float)(y / length), (float)(z / length)); }
        return result;
    }

    public static string Info(Mesh3D mesh)
    {
        static string Count(int n) => n.ToString("N0", CultureInfo.InvariantCulture) + (n >= 1_000_000 ? $" ({(n / 1e6).ToString("0.0", CultureInfo.InvariantCulture)}M)" : n >= 1000 ? $" ({(n / 1e3).ToString("0.0", CultureInfo.InvariantCulture)}K)" : "");
        var has = new List<string>(); void Map(string name, MeshTexture? t) { if (t is not null) has.Add($"{name} {t.Width}×{t.Height}"); }
        if (mesh.Uvs is not null) has.Add("uvs"); if (mesh.Colors is not null) has.Add("vertex_colors"); if (mesh.Normals is not null) has.Add("normals");
        Map("texture", mesh.BaseColor); Map("metallic_roughness", mesh.MetallicRoughness); Map("normal_map", mesh.NormalMap);
        return $"Vertices:   {Count(mesh.VertexCount)}\nFaces:      {Count(mesh.FaceCount)}\nAttributes: {(has.Count == 0 ? "none" : string.Join(", ", has))}";
    }
}

/// <summary>Get 3D Components: a 3D file as an editable mesh.</summary>
[Node("Get3DComponents", Category = "3d", DisplayName = "Get 3D Components", OutputNames = ["mesh"], Description =
    "Takes a 3D file (GLB, GLTF, OBJ, STL) apart into a mesh for the mesh nodes. All parts of the scene become one mesh in its place; textures and material are those of the first part.")]
public sealed class Get3DComponents
{
    public async Task<Mesh3D> ExecuteAsync(
        [Input(Type = "FILE_3D_GLB,FILE_3D_GLTF,FILE_3D_OBJ,FILE_3D_STL,FILE_3D", Tooltip = "The 3D file. FBX and USDZ cannot be read: convert them to GLB first.")] Model3D model_3d)
    {
        var mesh = MeshFiles.Read(model_3d.Bytes, model_3d.Extension);
        // a WebP texture becomes a PNG here, so that every other node finds a PNG or a JPEG
        async Task<MeshTexture?> Known(MeshTexture? t)
        {
            if (t is null || t.Width > 0) return t;
            var (picture, _) = await ImageDecoder.DecodeFirstAsync(t.File); return new MeshTexture(PngWriter.Encode(picture), picture.Width, picture.Height);
        }
        return mesh with { BaseColor = await Known(mesh.BaseColor), MetallicRoughness = await Known(mesh.MetallicRoughness), NormalMap = await Known(mesh.NormalMap), Emissive = await Known(mesh.Emissive) };
    }
}

/// <summary>Create 3D File (from Mesh): the mesh as a .glb.</summary>
[Node("MeshToFile3D", Category = "3d", DisplayName = "Create 3D File (from Mesh)", OutputNames = ["model_3d"], Description = "The mesh as a GLB file for the nodes that save or show 3D files, with its UVs, colors, normals, textures and material.")]
public sealed class MeshToFile3D
{
    public Model3D Execute(Mesh3D mesh) => new(MeshFiles.WriteGlb(mesh));
}

/// <summary>Get Mesh Info: the mesh passed on, and its size and contents as text.</summary>
[Node("GetMeshInfo", Category = "3d/mesh", DisplayName = "Get Mesh Info", OutputNames = ["mesh", "info"])]
public sealed class GetMeshInfo
{
    public (Mesh3D Mesh, string Info) Execute(Mesh3D mesh) => (mesh, Meshes.Info(mesh));
}

/// <summary>Merge Meshes: several meshes as one.</summary>
[Node("MergeMeshes", Category = "3d/mesh", DisplayName = "Merge Meshes", OutputNames = ["mesh"], Description = "Several meshes as one. UVs and colors are kept; normals and material are not, and of the textures only the first color texture is.")]
public sealed class MergeMeshes
{
    public Mesh3D Execute([Autogrow(Prefix = "mesh", Min = 2, Max = 50)] IReadOnlyList<Mesh3D> meshes) => Meshes.Join(meshes);
}

/// <summary>Rotate Mesh: about the origin, by three angles or a quaternion.</summary>
[Node("RotateMesh", Category = "3d/mesh", DisplayName = "Rotate Mesh", OutputNames = ["mesh"], Description = "Rotates a mesh about the origin. euler_xyz: about the X, then the Y, then the Z axis of the world, in degrees. quaternion: (w, x, y, z) of any length.")]
public sealed class RotateMesh
{
    public static IReadOnlyList<DynamicOption> Modes() =>
    [
        new("euler_xyz", DynamicInput.Float("angle_x", 0, -360, 360, 0.1, "Rotation around the X axis in degrees."), DynamicInput.Float("angle_y", 0, -360, 360, 0.1, "Rotation around the Y axis in degrees."),
            DynamicInput.Float("angle_z", 0, -360, 360, 0.1, "Rotation around the Z axis in degrees.")),
        new("quaternion", DynamicInput.Float("qw", 1, -1, 1, 0.001), DynamicInput.Float("qx", 0, -1, 1, 0.001), DynamicInput.Float("qy", 0, -1, 1, 0.001), DynamicInput.Float("qz", 0, -1, 1, 0.001)),
    ];

    public Mesh3D Execute(Mesh3D mesh, [DynamicCombo(nameof(Modes))] DynamicChoice mode)
    {
        Quaternion turn;
        if (mode.Key == "quaternion")
        {
            turn = new((float)mode.Get("qx", 0.0), (float)mode.Get("qy", 0.0), (float)mode.Get("qz", 0.0), (float)mode.Get("qw", 1.0));
            if (turn.Length() < 1e-12f) throw new ArgumentException("RotateMesh: quaternion has zero magnitude");
            turn = Quaternion.Normalize(turn);
        }
        else
        {
            Quaternion About(Vector3 axis, string angle) => Quaternion.CreateFromAxisAngle(axis, (float)(mode.Get(angle, 0.0) * Math.PI / 180));
            turn = About(Vector3.UnitZ, "angle_z") * About(Vector3.UnitY, "angle_y") * About(Vector3.UnitX, "angle_x");
        }
        return Meshes.Rotate(mesh, turn);
    }
}

/// <summary>Weld Vertices: points at the same place become one.</summary>
[Node("WeldVertices", Category = "3d/mesh", DisplayName = "Weld Vertices", OutputNames = ["mesh"], Description = "Makes one vertex of those at the same place, for a mesh whose faces do not share any. Colors are averaged; UVs and normals are not kept.")]
public sealed class WeldVertices
{
    public Mesh3D Execute(Mesh3D mesh,
        [Input(Min = 0, Step = 1e-6, Tooltip = "How near is the same place, as a part of the mesh's diagonal: 1e-5 for rounding errors, 1e-3 for points that lie visibly close.")] double epsilon_rel = 1e-5,
        [Input(Min = 0, Step = 1e-6, Tooltip = "The same as a length. Used instead of epsilon_rel when above 0.")] double epsilon_abs = 0) => Meshes.Weld(mesh, epsilon_rel, epsilon_abs);
}

/// <summary>Smooth Mesh Normals: a mesh without normals looks faceted; this lets it look round.</summary>
[Node("MeshSmoothNormals", Category = "3d/mesh", DisplayName = "Smooth Mesh Normals", OutputNames = ["mesh"], Description = "Gives the mesh smooth normals, so that viewers show it round instead of faceted. With a crease angle below 180, sharper edges stay hard.")]
public sealed class MeshSmoothNormals
{
    public Mesh3D Execute(Mesh3D mesh,
        [Input(Min = 0, Max = 180, Step = 1, Tooltip = "Edges that bend by more than this many degrees stay hard. 180: everything is smooth; about 30 to 60 suits machines and buildings.")] double crease_angle = 180) => Meshes.Smooth(mesh, crease_angle);
}
