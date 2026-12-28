using System.Numerics;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>Pictures on the surface of a mesh (rules measured with ComfyUI bef11fc: tests/SpawnGen.Nodes.Tests/Fixtures/mesh3d/README.md).</summary>
public static class MeshTextures
{
    public static MeshTexture FromImage(ImageBatch image) => new(PngWriter.Encode(image), image.Width, image.Height);
    public static ImageBatch ToImage(MeshTexture texture) => ImageDecoder.Decode(texture.File);

    /// <summary>One channel of the first picture, enlarged to a size as torch's bilinear interpolation does it (the pixels' middles on each other, the edge repeated).</summary>
    static float[] Channel(ImageBatch image, int channel, int width, int height)
    {
        var to = new float[width * height]; int w = image.Width, h = image.Height, c = image.Channels; if (channel >= c) channel = 0;
        for (int y = 0; y < height; y++) { float v = Math.Clamp((y + .5f) * h / height - .5f, 0, h - 1); int y0 = (int)v, y1 = Math.Min(y0 + 1, h - 1); for (int x = 0; x < width; x++) { float u = Math.Clamp((x + .5f) * w / width - .5f, 0, w - 1); int x0 = (int)u, x1 = Math.Min(x0 + 1, w - 1); float a = u - x0, b = v - y0; float At(int i, int j) => image.Data[(j * w + i) * c + channel]; to[y * width + x] = (At(x0, y0) * (1 - a) + At(x1, y0) * a) * (1 - b) + (At(x0, y1) * (1 - a) + At(x1, y1) * a) * b; } }
        return to;
    }

    public static Mesh3D Apply(Mesh3D mesh, ImageBatch baseColor, ImageBatch? metallic, ImageBatch? roughness, ImageBatch? occlusion, ImageBatch? normalMap)
    {
        if (mesh.Uvs is null) throw new ArgumentException("Apply Texture to Mesh: the mesh has no UVs, so a picture has no place on it. Put Unwrap Mesh UVs before the bake.");
        mesh = mesh with { BaseColor = FromImage(baseColor), Colors = null };      // colours at the points are multiplied with a picture (glTF 2.0, 3.9.2): a mesh would have its colour twice. ComfyUI leaves them
         ImageBatch?[] parts = [occlusion, roughness, metallic];
        if (parts.Any(p => p is not null))
        {
            int w = parts.Max(p => p?.Width ?? 0), h = parts.Max(p => p?.Height ?? 0); var made = new ImageBatch(1, h, w, 3); for (int k = 0; k < 3; k++) { var from = parts[k] is { } p ? Channel(p, 0, w, h) : null; for (int i = 0; i < w * h; i++) made.Data[i * 3 + k] = from is null ? k == 0 ? 1 : 0 : from[i]; }
            mesh = mesh with { MetallicRoughness = FromImage(made), OcclusionInRoughness = occlusion is not null };
        }
        if (normalMap is null) return mesh; if (mesh.Normals is null) mesh = mesh with { Normals = Meshes.Smooth(mesh, 180).Normals };      // the bake looks from these; without normals in the file a viewer shows flat faces and leaves the tangents out
        return mesh with { NormalMap = FromImage(normalMap), Tangents = Tangents(mesh) };
    }

    /// <summary>At every vertex the direction in which U grows, along the surface, and on which side the picture's top is (w: 1 if the picture is not mirrored). Needed by a normal map; ComfyUI's w is the other one, see <see cref="MeshDetail.Normals"/>.</summary>
    public static float[] Tangents(Mesh3D mesh)
    {
        int n = mesh.VertexCount; Vector3[] along = new Vector3[n], down = new Vector3[n]; var normals = mesh.Normals ?? Meshes.Smooth(mesh, 180).Normals!; var uvs = mesh.Uvs!; Vector2 Uv(int v) => new(uvs[v * 2], uvs[v * 2 + 1]);
        for (int f = 0; f < mesh.Faces.Length; f += 3)
        {
            int i = mesh.Faces[f], j = mesh.Faces[f + 1], k = mesh.Faces[f + 2]; Vector3 e = MeshFiles.At(mesh.Vertices, j) - MeshFiles.At(mesh.Vertices, i), g = MeshFiles.At(mesh.Vertices, k) - MeshFiles.At(mesh.Vertices, i); Vector2 a = Uv(j) - Uv(i), b = Uv(k) - Uv(i); float det = a.X * b.Y - b.X * a.Y; if (Math.Abs(det) < 1e-20f) continue;
            Vector3 t = (e * b.Y - g * a.Y) / det, s = (g * a.X - e * b.X) / det; foreach (int v in new[] { i, j, k }) { along[v] += t; down[v] += s; }
        }
        var result = new float[n * 4]; for (int v = 0; v < n; v++) { var normal = MeshFiles.At(normals, v); var t = MeshFiles.Unit(along[v] - normal * Vector3.Dot(normal, along[v])); if (t == Vector3.Zero) t = MeshFiles.Unit(Vector3.Cross(normal, Math.Abs(normal.X) < .9f ? Vector3.UnitX : Vector3.UnitY)); (result[v * 4], result[v * 4 + 1], result[v * 4 + 2], result[v * 4 + 3]) = (t.X, t.Y, t.Z, Vector3.Dot(Vector3.Cross(normal, t), down[v]) < 0 ? 1 : -1); }
        return result;
    }

    /// <summary>For each pixel of a square picture the face whose UVs lie over its middle (-1: none), and the shares of the face's corners.</summary>
    public static (int[] Face, Vector3[] Shares) Lay(Mesh3D mesh, int size, bool layout = false)
    {
        // layout: as ComfyUI draws its layout picture, the whole range on size - 1 pixels and nothing from outside
        int scale = layout ? size - 1 : size;
        var face = new int[size * size]; Array.Fill(face, -1); var shares = new Vector3[size * size]; var uvs = mesh.Uvs ?? throw new ArgumentException("The mesh has no UVs. Put Unwrap Mesh UVs before this node.");
        for (int f = 0; f < mesh.FaceCount; f++)
        {
            Vector2 P(int k) => new Vector2(uvs[mesh.Faces[f * 3 + k] * 2], uvs[mesh.Faces[f * 3 + k] * 2 + 1]) * scale; Vector2 a = P(0), b = P(1), c = P(2); float det = (b.X - a.X) * (c.Y - a.Y) - (c.X - a.X) * (b.Y - a.Y); if (det == 0 || float.IsNaN(det)) continue;
            int x0 = (int)MathF.Floor(Math.Min(a.X, Math.Min(b.X, c.X)) - .5f), x1 = (int)MathF.Ceiling(Math.Max(a.X, Math.Max(b.X, c.X)) - .5f), y0 = (int)MathF.Floor(Math.Min(a.Y, Math.Min(b.Y, c.Y)) - .5f), y1 = (int)MathF.Ceiling(Math.Max(a.Y, Math.Max(b.Y, c.Y)) - .5f); if ((long)(x1 - x0) * (y1 - y0) > 64L * size * size) continue;      // UVs far outside: no picture
            for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++)
                {
                    float px = x + .5f - a.X, py = y + .5f - a.Y, v = (px * (c.Y - a.Y) - (c.X - a.X) * py) / det, w = ((b.X - a.X) * py - px * (b.Y - a.Y)) / det; if (v < -1e-5f || w < -1e-5f || v + w > 1.00001f || layout && ((uint)x >= scale || (uint)y >= scale)) continue; int i = ((y % size + size) % size) * size + (x % size + size) % size; face[i] = f; shares[i] = new(1 - v - w, v, w);      // outside of 0 to 1 it comes in again on the other side
                }
        }
        return (face, shares);
    }

    /// <summary>
    /// The ground between the pieces takes the colours beside it, ring by ring until it is full: a viewer takes smaller copies of a picture from afar, and there any ground runs into the pieces. Across the picture's edge too, it repeats.
    /// </summary>
    internal static void Spread(ImageBatch[] images, int[] face)
    {
        int w = images[0].Width, h = images[0].Height; var round = new int[face.Length]; var rim = new List<int>(); for (int i = 0; i < face.Length; i++) if (face[i] >= 0) round[i] = 1;      // 0: empty
        void Around(int i, int mark) { int x = i % w, y = i / w; for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { int at = (y + dy + h) % h * w + (x + dx + w) % w; if (round[at] == 0) { round[at] = mark; rim.Add(at); } } }
        for (int i = 0; i < face.Length; i++) if (face[i] >= 0) { int x = i % w, row = i - x; if (face[row + (x + 1) % w] < 0 || face[row + (x + w - 1) % w] < 0 || face[(i + w) % face.Length] < 0 || face[(i + face.Length - w) % face.Length] < 0) Around(i, 2); }
        for (int mark = 2; rim.Count > 0; mark++)
        {
            var now = rim; rim = []; foreach (var image in images)
            {
                int c = image.Channels; var data = image.Data; foreach (int i in now) { int x = i % w, y = i / w, n = 0; float r = 0, g = 0, b = 0; for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { int at = (y + dy + h) % h * w + (x + dx + w) % w; if (round[at] == 0 || round[at] >= mark) continue; n++; r += data[at * c]; g += data[at * c + 1]; b += data[at * c + 2]; } if (n > 0) (data[i * c], data[i * c + 1], data[i * c + 2]) = (r / n, g / n, b / n); }
            }
            foreach (int i in now) Around(i, mark + 1);
        }
    }

    /// <summary>
    /// The pictures of one mesh on the UVs of another that lies at the same place (SpawnGen's own: ComfyUI has no node for it). Every pixel of the new picture looks from its place on <paramref name="to"/> for the nearest place of
    /// <paramref name="from"/> that faces the same way, and takes what that one shows: picture x colour at the points x the material's factors, without the factors <paramref name="to"/> has itself.
    /// By glTF 2.0 (3.9.2) points' colours and factors are linear and the colour picture is sRGB.
    /// </summary>
    public static async Task<(ImageBatch Base, ImageBatch Metallic, ImageBatch Roughness, ImageBatch Occlusion)> BakeAsync(Mesh3D to, Mesh3D from, int size, CancellationToken ct = default)
    {
        if (from.BaseColor is null && from.Colors is null) throw new ArgumentException("Bake Texture from Mesh: the source has neither a picture nor colors at its points."); if (from.BaseColor is not null && from.Uvs is null) throw new ArgumentException("Bake Texture from Mesh: the source has a picture but no UVs.");
        var (face, shares) = Lay(to, size); var finder = new FaceFinder(from); var picture = from.BaseColor is { } b ? ToImage(b) : null; var rough = from.MetallicRoughness is { } m && from.Uvs is not null ? ToImage(m) : null; ImageBatch Empty(float v) { var i = new ImageBatch(1, size, size, 3); if (v != 0) Array.Fill(i.Data, v); return i; } ImageBatch color = Empty(0), metal = Empty(0), roughness = Empty(0), occlusion = Empty(1); int cs = from.ColorSize;
        var old = from.Material ?? new MeshMaterial([1, 1, 1, 1], rough is null ? 0 : 1, 1, true); var own = to.Material ?? new MeshMaterial([1, 1, 1, 1], 1, 1, true); static float Share(float a, float b) => b > 0 ? a / b : a; var tint = new float[3]; for (int k = 0; k < 3; k++) tint[k] = Share(old.BaseColor[k], own.BaseColor[k]); float metallic = Share(old.Metallic, own.Metallic), roughly = Share(old.Roughness, own.Roughness); bool plain = cs == 0 && tint.All(v => v == 1);
        void Row(int y)
        {
            Span<float> value = stackalloc float[3]; int last = -1; for (int x = 0; x < size; x++)
            {
                int i = y * size + x, f = face[i]; if (f < 0) continue; Vector3 a = MeshFiles.At(to.Vertices, to.Faces[f * 3]), e = MeshFiles.At(to.Vertices, to.Faces[f * 3 + 1]), g = MeshFiles.At(to.Vertices, to.Faces[f * 3 + 2]); var p = a * shares[i].X + e * shares[i].Y + g * shares[i].Z; var (s, w) = finder.Find(p, Vector3.Cross(e - a, g - a), last); if (s < 0) continue; last = s; int u0 = from.Faces[s * 3], u1 = from.Faces[s * 3 + 1], u2 = from.Faces[s * 3 + 2];
                for (int k = 0; k < 3; k++) value[k] = plain ? 1 : tint[k]; if (cs > 0) for (int k = 0; k < 3; k++) value[k] *= from.Colors![u0 * cs + k] * w.X + from.Colors[u1 * cs + k] * w.Y + from.Colors[u2 * cs + k] * w.Z;
                float shine = 1, dull = 1; if (!plain) for (int k = 0; k < 3; k++) value[k] = ToSrgb(value[k]); if (from.Uvs is { } uv && (picture ?? rough) is not null) { float u = uv[u0 * 2] * w.X + uv[u1 * 2] * w.Y + uv[u2 * 2] * w.Z, v = uv[u0 * 2 + 1] * w.X + uv[u1 * 2 + 1] * w.Y + uv[u2 * 2 + 1] * w.Z; if (picture is not null) for (int k = 0; k < 3; k++) { float s0 = Sample(picture, u, v, k); value[k] = plain ? s0 : ToSrgb(ToLinear(s0) * ToLinear(value[k])); } if (rough is not null) { dull = Sample(rough, u, v, 1); shine = Sample(rough, u, v, 2); if (from.OcclusionInRoughness) for (int k = 0; k < 3; k++) occlusion.Data[i * 3 + k] = Sample(rough, u, v, 0); } }
                for (int k = 0; k < 3; k++) { metal.Data[i * 3 + k] = Math.Min(1, shine * metallic); roughness.Data[i * 3 + k] = Math.Min(1, dull * roughly); }
                for (int k = 0; k < 3; k++) color.Data[i * 3 + k] = value[k];
            }
        }
        await Breathing.RowsAsync(size, ct, Row);
        Spread([color, metal, roughness, occlusion], face); return (color, metal, roughness, occlusion);
    }

    public static float ToSrgb(float v) => v <= .0031308f ? Math.Max(0, v) * 12.92f : v >= 1 ? 1 : 1.055f * MathF.Pow(v, 1 / 2.4f) - .055f;
    public static float ToLinear(float v) => v <= .04045f ? v / 12.92f : MathF.Pow((v + .055f) / 1.055f, 2.4f);

    /// <summary>A picture at a place, bilinear, repeated outside of 0 to 1 (glTF's default). hold: inside of 0 to 1 the opposite edge does not run in (as ComfyUI's Render Mesh reads it).</summary>
    public static float Sample(ImageBatch image, float u, float v, int channel, bool hold = false)
    {
        if (hold && u is >= 0 and <= 1) u = Math.Clamp(u, .5f / image.Width, 1 - .5f / image.Width); if (hold && v is >= 0 and <= 1) v = Math.Clamp(v, .5f / image.Height, 1 - .5f / image.Height);
        int w = image.Width, h = image.Height, c = image.Channels; float x = u * w - .5f, y = v * h - .5f; int x0 = (int)MathF.Floor(x), y0 = (int)MathF.Floor(y); float a = x - x0, b = y - y0; float At(int i, int j) => image.Data[((j % h + h) % h * w + (i % w + w) % w) * c + channel]; return (At(x0, y0) * (1 - a) + At(x0 + 1, y0) * a) * (1 - b) + (At(x0, y0 + 1) * (1 - a) + At(x0 + 1, y0 + 1) * a) * b;
    }

    static readonly (float R, float G, float B)[] Colors20 = [(31, 119, 180), (174, 199, 232), (255, 127, 14), (255, 187, 120), (44, 160, 44), (152, 223, 138), (214, 39, 40), (255, 152, 150), (148, 103, 189), (197, 176, 213), (140, 86, 75), (196, 156, 148), (227, 119, 194), (247, 182, 210), (127, 127, 127), (199, 199, 199), (188, 189, 34), (219, 219, 141), (23, 190, 207), (158, 218, 229)];

    /// <summary>The UV layout as a picture: each connected piece in a colour, its open edges black. ComfyUI's order of the colours follows no rule that could be found; here it is the order of the faces.</summary>
    public static ImageBatch Atlas(Mesh3D mesh, int size)
    {
        var (face, _) = Lay(mesh, size, layout: true); var parent = Enumerable.Range(0, mesh.VertexCount).ToArray(); int Root(int v) { while (parent[v] != v) v = parent[v] = parent[parent[v]]; return v; } for (int f = 0; f < mesh.Faces.Length; f += 3) for (int k = 1; k < 3; k++) { int a = Root(mesh.Faces[f]), b = Root(mesh.Faces[f + k]); if (a != b) parent[Math.Max(a, b)] = Math.Min(a, b); }
        var number = new Dictionary<int, int>(); var edges = new Dictionary<(int, int), int>(); for (int f = 0; f < mesh.Faces.Length; f += 3) { number.TryAdd(Root(mesh.Faces[f]), number.Count); for (int k = 0; k < 3; k++) { int a = mesh.Faces[f + k], b = mesh.Faces[f + (k + 1) % 3]; var e = (Math.Min(a, b), Math.Max(a, b)); edges[e] = edges.GetValueOrDefault(e) + 1; } }
        var image = new ImageBatch(1, size, size, 3); void Dot(int i, (float R, float G, float B) c) => (image.Data[i * 3], image.Data[i * 3 + 1], image.Data[i * 3 + 2]) = (c.R / 255, c.G / 255, c.B / 255); for (int i = 0; i < face.Length; i++) Dot(i, face[i] < 0 ? (33, 33, 33) : Colors20[number[Root(mesh.Faces[face[i] * 3])] % 20]);
        foreach (var ((a, b), times) in edges)
        {
            if (times != 1) continue; var uvs = mesh.Uvs!; Vector2 p = new Vector2(uvs[a * 2], uvs[a * 2 + 1]) * (size - 1), q = new Vector2(uvs[b * 2], uvs[b * 2 + 1]) * (size - 1); float far = Math.Max(Math.Abs(q.X - p.X), Math.Abs(q.Y - p.Y)); if (!(far < size * 8f)) continue; int steps = Math.Max(1, (int)far);
            for (int s = 0; s <= steps; s++) { var at = p + (q - p) * (s / (float)steps); int x = Math.Clamp((int)MathF.Floor(at.X), 0, size - 1), y = Math.Clamp((int)MathF.Floor(at.Y), 0, size - 1); Dot(y * size + x, (0, 0, 0)); }
        }
        return image;
    }
}

/// <summary>Finds the face of a mesh nearest to a point, at any distance: faces are listed in the cells of a grid they touch, and the search goes outward from the point's cell until nothing nearer can come.</summary>
public sealed class FaceFinder
{
    readonly Mesh3D _mesh; readonly Vector3 _low; readonly float _cell; readonly int _x, _y, _z; readonly int[] _start, _list; readonly Vector3[] _normal; readonly Vector4[] _ball;      // around each face: middle and radius
    public FaceFinder(Mesh3D mesh)
    {
        _mesh = mesh; var (low, high) = Meshes.Bounds(mesh.Vertices); var room = high - low; float longest = Math.Max(room.X, Math.Max(room.Y, room.Z)); if (!(longest > 0)) longest = 1; _low = low - new Vector3(longest * 1e-4f); room += new Vector3(longest * 2e-4f); _cell = Math.Max(longest / 256, MathF.Sqrt(2 * (room.X * room.Y + room.Y * room.Z + room.X * room.Z) / Math.Max(1, mesh.FaceCount)) * 1.5f);
        _x = (int)(room.X / _cell) + 1; _y = (int)(room.Y / _cell) + 1; _z = (int)(room.Z / _cell) + 1; _normal = new Vector3[mesh.FaceCount]; _ball = new Vector4[mesh.FaceCount]; var count = new int[_x * _y * _z + 1]; _list = [];
        for (int pass = 0; pass < 2; pass++)
        {
            if (pass == 1) { int sum = 0; for (int i = 0; i < count.Length; i++) (count[i], sum) = (sum, sum + count[i]); _list = new int[sum]; }
            for (int f = 0; f < mesh.FaceCount; f++) { var (a, b, c) = Corners(f); if (pass == 0) { _normal[f] = Vector3.Cross(b - a, c - a); var m = (a + b + c) / 3; _ball[f] = new(m, MathF.Sqrt(Math.Max(Vector3.DistanceSquared(m, a), Math.Max(Vector3.DistanceSquared(m, b), Vector3.DistanceSquared(m, c)))) * 1.0001f + 1e-12f); } var (x0, y0, z0) = Cell(Vector3.Min(a, Vector3.Min(b, c))); var (x1, y1, z1) = Cell(Vector3.Max(a, Vector3.Max(b, c))); for (int x = x0; x <= x1; x++) for (int y = y0; y <= y1; y++) for (int z = z0; z <= z1; z++) { int at = (x * _y + y) * _z + z; if (pass == 0) count[at]++; else _list[count[at]++] = f; } }
        }
        _start = new int[count.Length]; Array.Copy(count, 0, _start, 1, count.Length - 1);      // after the second pass count[i] is where i ends
    }
    /// <summary>The grid for a kernel: its corner, the cells' size and number, where each cell's faces begin, the faces, and of each face a corner and the two edges from it.</summary>
    public sealed record GridData(Vector3 Low, float Cell, int X, int Y, int Z, int[] Start, int[] List, float[] Corners);
    public GridData Data() { var corners = new float[_normal.Length * 9]; for (int f = 0; f < _normal.Length; f++) { var (a, b, c) = Corners(f); a.CopyTo(corners, f * 9); (b - a).CopyTo(corners, f * 9 + 3); (c - a).CopyTo(corners, f * 9 + 6); } return new(_low, _cell, _x, _y, _z, _start, _list, corners); }
    (Vector3, Vector3, Vector3) Corners(int f) => (MeshFiles.At(_mesh.Vertices, _mesh.Faces[f * 3]), MeshFiles.At(_mesh.Vertices, _mesh.Faces[f * 3 + 1]), MeshFiles.At(_mesh.Vertices, _mesh.Faces[f * 3 + 2]));
    (int, int, int) Cell(Vector3 p) => (Math.Clamp((int)((p.X - _low.X) / _cell), 0, _x - 1), Math.Clamp((int)((p.Y - _low.Y) / _cell), 0, _y - 1), Math.Clamp((int)((p.Z - _low.Z) / _cell), 0, _z - 1));

    /// <param name="facing">Only faces that look to the same side as this direction, if there are any within reach of the nearest at all; zero: every face</param>
    /// <param name="guess">A face that is probably near (that of the pixel beside): what is farther than it need not be looked at</param>
    public (int Face, Vector3 Shares) Find(Vector3 p, Vector3 facing = default, int guess = -1)
    {
        var (cx, cy, cz) = Cell(p); int best = -1, any = -1; float least = float.PositiveInfinity, leastAny = float.PositiveInfinity, reach = float.PositiveInfinity; Vector3 shares = default, sharesAny = default; int most = Math.Max(_x, Math.Max(_y, _z)); if (guess >= 0) Try(guess);
        for (int ring = 0; ring <= most; ring++)
        {
            float safe = ring == 0 ? 0 : Math.Max(0, Math.Min(Out(p.X - _low.X, cx, _x, ring - 1), Math.Min(Out(p.Y - _low.Y, cy, _y, ring - 1), Out(p.Z - _low.Z, cz, _z, ring - 1)))); safe *= safe; if (least <= safe || (any >= 0 && safe > leastAny * 9 + _cell * _cell)) break;      // a face that looks the other way is taken when none of the right side is anywhere near
            for (int x = Math.Max(0, cx - ring); x <= Math.Min(_x - 1, cx + ring); x++) for (int y = Math.Max(0, cy - ring); y <= Math.Min(_y - 1, cy + ring); y++)
                {
                    bool side = x == cx - ring || x == cx + ring || y == cy - ring || y == cy + ring; for (int z = side ? Math.Max(0, cz - ring) : cz - ring; z <= Math.Min(_z - 1, cz + ring); z += side || ring == 0 ? 1 : 2 * ring)
                    {
                        if (z < 0) continue; int at = (x * _y + y) * _z + z; if (_start[at] == _start[at + 1]) continue; var corner = _low + new Vector3(x, y, z) * _cell; if (best >= 0 && Vector3.DistanceSquared(p, Vector3.Clamp(p, corner, corner + new Vector3(_cell))) > least * 1.0001f) continue; for (int i = _start[at]; i < _start[at + 1]; i++) Try(_list[i]);
                    }
                }
        }
        return best >= 0 ? (best, shares) : (any, sharesAny);
        void Try(int f) { if (best >= 0) { var ball = _ball[f]; float far = reach + ball.W; if (Vector3.DistanceSquared(p, new(ball.X, ball.Y, ball.Z)) > far * far) return; } var (a, b, c) = Corners(f); var (d, s) = MeshParts.Nearest(p, a, b, c); if (d < leastAny) { leastAny = d; any = f; sharesAny = s; } if (d < least && (facing == default || Vector3.Dot(_normal[f], facing) > 0)) { least = d; best = f; shares = s; reach = MathF.Sqrt(d); } }
    }
    /// <summary>The first face a ray meets between two distances; <paramref name="any"/>: one it meets is enough.</summary>
    /// <param name="facing">Only faces that look to the same side as this direction; zero: every face</param>
    public (int Face, Vector3 Shares, float Distance) Cast(Vector3 o, Vector3 d, float from, float to, Vector3 facing = default, bool any = false)
    {
        // the part of the ray inside the grid
        float enter = from, leave = to; var high = _low + new Vector3(_x, _y, _z) * _cell; for (int k = 0; k < 3; k++) { if (d[k] == 0) { if (o[k] < _low[k] || o[k] > high[k]) return (-1, default, 0); continue; } float a = (_low[k] - o[k]) / d[k], b = (high[k] - o[k]) / d[k]; enter = Math.Max(enter, Math.Min(a, b)); leave = Math.Min(leave, Math.Max(a, b)); } if (enter > leave) return (-1, default, 0);
        var (x, y, z) = Cell(o + d * enter); int sx = d.X > 0 ? 1 : -1, sy = d.Y > 0 ? 1 : -1, sz = d.Z > 0 ? 1 : -1; float Wall(float place, float way, float low, int cell, int step) => way == 0 ? float.PositiveInfinity : (low + (cell + (step > 0 ? 1 : 0)) * _cell - place) / way; float tx = Wall(o.X, d.X, _low.X, x, sx), ty = Wall(o.Y, d.Y, _low.Y, y, sy), tz = Wall(o.Z, d.Z, _low.Z, z, sz), wx = d.X == 0 ? float.PositiveInfinity : _cell / Math.Abs(d.X), wy = d.Y == 0 ? float.PositiveInfinity : _cell / Math.Abs(d.Y), wz = d.Z == 0 ? float.PositiveInfinity : _cell / Math.Abs(d.Z);
        int best = -1; Vector3 shares = default; float least = to; while (true)
        {
            int at = (x * _y + y) * _z + z; for (int i = _start[at]; i < _start[at + 1]; i++)
            {
                int f = _list[i]; ref readonly var ball = ref _ball[f]; var m = new Vector3(ball.X, ball.Y, ball.Z) - o; float along = Vector3.Dot(m, d); if (Vector3.Dot(m, m) - along * along > ball.W * ball.W * 1.001f) continue; if (facing != default && Vector3.Dot(_normal[f], facing) <= 0) continue;
                var (a, b, c) = Corners(f); Vector3 e = b - a, g = c - a, h = Vector3.Cross(d, g); float det = Vector3.Dot(e, h); if (det == 0) continue; float inv = 1 / det; var s = o - a; float v = Vector3.Dot(s, h) * inv; if (v < -1e-5f || v > 1.00001f) continue; var q = Vector3.Cross(s, e); float w = Vector3.Dot(d, q) * inv; if (w < -1e-5f || v + w > 1.00001f) continue; float t = Vector3.Dot(g, q) * inv; if (t < from || t > least) continue; least = t; best = f; shares = new(1 - v - w, v, w); if (any) return (best, shares, least);
            }
            float next = Math.Min(tx, Math.Min(ty, tz)); if (next > leave || best >= 0 && least <= next) return best < 0 ? (-1, default, 0) : (best, shares, least);
            if (next == tx) { x += sx; tx += wx; if ((uint)x >= _x) break; } else if (next == ty) { y += sy; ty += wy; if ((uint)y >= _y) break; } else { z += sz; tz += wz; if ((uint)z >= _z) break; }
        }
        return best < 0 ? (-1, default, 0) : (best, shares, least);
    }

    /// <summary>How far it is along one axis from a place to the end of the cells looked at; where the grid ends nothing more can come.</summary>
    float Out(float at, int cell, int count, int ring) => Math.Min(cell - ring <= 0 ? float.PositiveInfinity : at - (cell - ring) * _cell, cell + ring >= count - 1 ? float.PositiveInfinity : (cell + ring + 1) * _cell - at);
}

/// <summary>Apply Texture to Mesh: pictures as the mesh's texture.</summary>
[Node("ApplyTextureToMesh", Category = "3d/texturing", DisplayName = "Apply Texture to Mesh", OutputNames = ["mesh"], Description = "Puts pictures on a mesh by its UVs. Use the mesh they were baked for. Colors at the mesh's points are taken off: the picture has them.")]
public sealed class ApplyTextureToMesh
{
    public Mesh3D Execute(Mesh3D mesh, ImageBatch base_color, ImageBatch? metallic = null, ImageBatch? roughness = null, ImageBatch? occlusion = null, ImageBatch? normal_map = null) => MeshTextures.Apply(mesh, base_color, metallic, roughness, occlusion, normal_map);
}

/// <summary>Mesh Texture to Image: a mesh's pictures as images.</summary>
[Node("MeshTextureToImage", Category = "3d/texturing", DisplayName = "Mesh Texture to Image", OutputNames = ["base_color", "metallic", "roughness", "occlusion", "normal_map"], Description = "Takes a mesh's pictures out as images. What a mesh does not have comes as a neutral picture.")]
public sealed class MeshTextureToImage
{
    public (ImageBatch, ImageBatch, ImageBatch, ImageBatch, ImageBatch) Execute(Mesh3D mesh)
    {
        if (mesh.BaseColor is null) throw new ArgumentException("Mesh Texture to Image: the mesh has no color picture. Bake one first; colors at the points are no picture."); var color = MeshTextures.ToImage(mesh.BaseColor); var rough = mesh.MetallicRoughness is { } m ? MeshTextures.ToImage(m) : null;
        ImageBatch Plain(float r, float g, float b) { var i = new ImageBatch(1, color.Height, color.Width, 3); for (int k = 0; k < i.Data.Length; k += 3) (i.Data[k], i.Data[k + 1], i.Data[k + 2]) = (r, g, b); return i; }
        ImageBatch One(int channel) { var i = new ImageBatch(1, rough!.Height, rough.Width, 3); for (int k = 0; k < i.Data.Length; k++) i.Data[k] = rough.Data[k / 3 * rough.Channels + channel]; return i; }
        return (color, rough is null ? Plain(0, 0, 0) : One(2), rough is null ? Plain(1, 1, 1) : One(1), rough is not null && mesh.OcclusionInRoughness ? One(0) : Plain(1, 1, 1), mesh.NormalMap is { } n ? MeshTextures.ToImage(n) : Plain(.5f, .5f, 1));
    }
}

/// <summary>Render UV Atlas: the UV layout as a picture.</summary>
[Node("RenderUVAtlas", Category = "3d/texturing", DisplayName = "Render UV Atlas", OutputNames = ["image"], Description = "Shows how a mesh's surface is laid out on its picture: each piece in a color.")]
public sealed class RenderUVAtlas { public ImageBatch Execute(Mesh3D mesh, [Input(Min = 64, Max = 4096, Step = 64)] long resolution = 1024) => MeshTextures.Atlas(mesh, (int)resolution); }

/// <summary>Bake Texture from Mesh (SpawnGen's own): a remeshed or reduced model gets the picture of the original.</summary>
[Node("BakeTextureFromMesh", Category = "3d/texturing", DisplayName = "Bake Texture from Mesh", OutputNames = ["base_color", "metallic", "roughness", "occlusion"], Description =
    "Draws the picture of one mesh for another of the same shape, so that a remeshed or decimated model looks like the original again. The new mesh needs UVs (Unwrap Mesh UVs); connect the images to Apply Texture to Mesh.")]
public sealed class BakeTextureFromMesh
{
    public async Task<(ImageBatch, ImageBatch, ImageBatch, ImageBatch)> ExecuteAsync([Input(Tooltip = "The new mesh, with UVs, that gets the picture.")] Mesh3D mesh, [Input(Tooltip = "The original with its picture, or with colors at its points. It has to lie at the same place.")] Mesh3D source, NodeContext context, [Input(Min = 64, Max = 8192, Step = 64)] long texture_size = 1024)
    { var b = await MeshTextures.BakeAsync(mesh, source, (int)texture_size, context.CancellationToken); return (b.Base, b.Metallic, b.Roughness, b.Occlusion); }
}
