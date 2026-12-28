using System.Numerics;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>What a remeshed surface needs afterwards: its loose pieces sorted out, smoothing, and the colours of the mesh it was made from.</summary>
public static class MeshParts
{
    /// <summary>For each vertex the lowest vertex of its connected piece.</summary>
    static int[] Pieces(Mesh3D mesh)
    {
        var parent = new int[mesh.VertexCount]; for (int i = 0; i < parent.Length; i++) parent[i] = i;
        int Root(int v) { while (parent[v] != v) v = parent[v] = parent[parent[v]]; return v; }
        void Join(int a, int b) { a = Root(a); b = Root(b); if (a != b) parent[Math.Max(a, b)] = Math.Min(a, b); }
        for (int f = 0; f < mesh.Faces.Length; f += 3) { Join(mesh.Faces[f], mesh.Faces[f + 1]); Join(mesh.Faces[f], mesh.Faces[f + 2]); }
        for (int i = 0; i < parent.Length; i++) parent[i] = Root(i); return parent;
    }

    /// <summary>
    /// Drops pieces: those with fewer faces than <paramref name="smallest"/> times the largest piece's; <paramref name="inward"/>: closed ones that face inward (a negative volume); <paramref name="enclosed"/>: those that lie inside the largest one.
    /// </summary>
    public static Mesh3D Drop(Mesh3D mesh, double smallest, bool inward = false, bool enclosed = false)
    {
        if (mesh.FaceCount == 0 || !(smallest > 0 || inward || enclosed)) return mesh;
        var piece = Pieces(mesh); var faces = new Dictionary<int, int>(); var volume = new Dictionary<int, double>();
        for (int f = 0; f < mesh.Faces.Length; f += 3)
        {
            int p = piece[mesh.Faces[f]]; faces[p] = faces.GetValueOrDefault(p) + 1; Vector3 a = MeshFiles.At(mesh.Vertices, mesh.Faces[f]), b = MeshFiles.At(mesh.Vertices, mesh.Faces[f + 1]), c = MeshFiles.At(mesh.Vertices, mesh.Faces[f + 2]);
            volume[p] = volume.GetValueOrDefault(p) + ((double)a.X * ((double)b.Y * c.Z - (double)b.Z * c.Y) - (double)a.Y * ((double)b.X * c.Z - (double)b.Z * c.X) + (double)a.Z * ((double)b.X * c.Y - (double)b.Y * c.X)) / 6;
        }
        var kept = faces.Keys.ToHashSet(); if (inward && volume.Values.Any(v => v >= 0)) kept.RemoveWhere(p => volume[p] < 0);
        int most = kept.Max(p => faces[p]), largest = kept.First(p => faces[p] == most); if (smallest > 0) kept.RemoveWhere(p => faces[p] < smallest * most);
        if (enclosed)
        {
            var one = new Dictionary<int, Vector3>(); for (int v = 0; v < piece.Length; v++) if (kept.Contains(piece[v]) && piece[v] != largest) one.TryAdd(piece[v], MeshFiles.At(mesh.Vertices, v));
            foreach (var (p, point) in one) if (Inside(mesh, piece, largest, point)) kept.Remove(p);
        }
        return kept.Count == faces.Count ? mesh : Keep(mesh, f => kept.Contains(piece[mesh.Faces[f * 3]]));
    }

    /// <summary>Does a ray from the point pass an odd number of the piece's faces? Its direction is a crooked one, so that it hits no edge of a regular grid.</summary>
    static bool Inside(Mesh3D mesh, int[] piece, int of, Vector3 point)
    {
        var way = Vector3.Normalize(new(.8017f, .4311f, .4139f)); bool inside = false;
        for (int f = 0; f < mesh.Faces.Length; f += 3)
        {
            if (piece[mesh.Faces[f]] != of) continue; Vector3 a = MeshFiles.At(mesh.Vertices, mesh.Faces[f]), e = MeshFiles.At(mesh.Vertices, mesh.Faces[f + 1]) - a, g = MeshFiles.At(mesh.Vertices, mesh.Faces[f + 2]) - a, h = Vector3.Cross(way, g);
            float det = Vector3.Dot(e, h); if (det == 0) continue; var s = point - a; float u = Vector3.Dot(s, h) / det; if (u < 0 || u > 1) continue; var q = Vector3.Cross(s, e); float v = Vector3.Dot(way, q) / det; if (v < 0 || u + v > 1) continue; if (Vector3.Dot(g, q) / det > 0) inside = !inside;
        }
        return inside;
    }

    /// <summary>The faces that <paramref name="wanted"/> names, and the vertices they use, in their old order.</summary>
    static Mesh3D Keep(Mesh3D mesh, Func<int, bool> wanted)
    {
        var faces = new List<int>(); var used = new bool[mesh.VertexCount]; for (int f = 0; f < mesh.FaceCount; f++) if (wanted(f)) for (int k = 0; k < 3; k++) { int v = mesh.Faces[f * 3 + k]; faces.Add(v); used[v] = true; }
        var number = new int[used.Length]; int count = 0; for (int v = 0; v < used.Length; v++) number[v] = used[v] ? count++ : -1;
        float[]? Take(float[]? values, int size) { if (values is null) return null; var to = new float[count * size]; for (int v = 0; v < used.Length; v++) if (used[v]) values.AsSpan(v * size, size).CopyTo(to.AsSpan(number[v] * size)); return to; }
        return mesh with { Vertices = Take(mesh.Vertices, 3)!, Uvs = Take(mesh.Uvs, 2), Normals = Take(mesh.Normals, 3), Colors = Take(mesh.Colors, mesh.ColorSize), Faces = [.. faces.Select(v => number[v])] };
    }

    /// <summary>Taubin's smoothing (1995): each vertex a part of the way to the mean of its neighbours, then a little more of the way back, so that the mesh does not shrink.</summary>
    public static Mesh3D Smooth(Mesh3D mesh, int rounds)
    {
        if (rounds <= 0) return mesh; int n = mesh.VertexCount; var edges = new HashSet<(int, int)>(); for (int f = 0; f < mesh.Faces.Length; f += 3) for (int k = 0; k < 3; k++) { int a = mesh.Faces[f + k], b = mesh.Faces[f + (k + 1) % 3]; if (a != b) edges.Add(a < b ? (a, b) : (b, a)); }
        var p = new Vector3[n]; for (int v = 0; v < n; v++) p[v] = MeshFiles.At(mesh.Vertices, v); var sum = new Vector3[n]; var count = new int[n]; foreach (var (a, b) in edges) { count[a]++; count[b]++; }
        for (int step = 0; step < rounds * 2; step++) { Array.Clear(sum); foreach (var (a, b) in edges) { sum[a] += p[b]; sum[b] += p[a]; } float part = step % 2 == 0 ? .5f : -.53f; for (int v = 0; v < n; v++) if (count[v] > 0) p[v] += (sum[v] / count[v] - p[v]) * part; }
        var to = new float[n * 3]; for (int v = 0; v < n; v++) MeshFiles.Put(to, v, p[v]); return mesh with { Vertices = to };
    }

    /// <summary>Two neighbours with three edges each, which the grid leaves where its quads meet in a T, become one.</summary>
    public static Mesh3D JoinPoles(Mesh3D mesh)
    {
        var near = new Dictionary<int, HashSet<int>>(); void Add(int a, int b) { if (!near.TryGetValue(a, out var s)) near[a] = s = []; s.Add(b); }
        for (int f = 0; f < mesh.Faces.Length; f += 3) for (int k = 0; k < 3; k++) { int a = mesh.Faces[f + k], b = mesh.Faces[f + (k + 1) % 3]; Add(a, b); Add(b, a); }
        var to = new int[mesh.VertexCount]; for (int v = 0; v < to.Length; v++) to[v] = v; var taken = new bool[to.Length]; var vertices = (float[])mesh.Vertices.Clone(); bool any = false;
        foreach (var (a, others) in near)
        {
            if (others.Count != 3 || taken[a]) continue; int b = others.FirstOrDefault(o => !taken[o] && near[o].Count == 3, -1); if (b < 0) continue;
            MeshFiles.Put(vertices, a, (MeshFiles.At(vertices, a) + MeshFiles.At(vertices, b)) / 2); to[b] = a; any = taken[a] = taken[b] = true; foreach (int o in others.Concat(near[b])) taken[o] = true;      // neighbours stay as they are in this pass
        }
        if (!any) return mesh; var moved = mesh with { Vertices = vertices, Faces = Array.ConvertAll(mesh.Faces, v => to[v]) }; return Keep(moved, f => moved.Faces[f * 3] != moved.Faces[f * 3 + 1] && moved.Faces[f * 3 + 1] != moved.Faces[f * 3 + 2] && moved.Faces[f * 3] != moved.Faces[f * 3 + 2]);
    }

    /// <summary>The colours of <paramref name="source"/> at points on, or close to, its surface: mixed from the corners of the face nearest to each. A point with no face near it gets those of the nearest vertex of the faces around.</summary>
    /// <param name="reach">How far from the surface a point may be</param>
    public static float[]? ColorsAt(Mesh3D source, float[] points, float reach)
    {
        if (source.Colors is not { } colors || source.FaceCount == 0) return null; int size = source.ColorSize, count = points.Length / 3; var (low, high) = Meshes.Bounds(source.Vertices); var room = high - low; low -= new Vector3(reach); room += new Vector3(2 * reach);
        // a grid of cells about as many as there are faces, and not finer than the reach
        float cell = Math.Max(reach, MathF.Pow(Math.Max(room.X, 1e-9f) * Math.Max(room.Y, 1e-9f) * Math.Max(room.Z, 1e-9f) / source.FaceCount, 1f / 3)); int nx = Cells(room.X), ny = Cells(room.Y), nz = Cells(room.Z); int Cells(float r) => Math.Clamp((int)(r / cell) + 1, 1, 1024);
        (int, int, int) Cell(Vector3 p) => (Math.Clamp((int)((p.X - low.X) / cell), 0, nx - 1), Math.Clamp((int)((p.Y - low.Y) / cell), 0, ny - 1), Math.Clamp((int)((p.Z - low.Z) / cell), 0, nz - 1)); var lists = new Dictionary<int, List<int>>();
        for (int f = 0; f < source.FaceCount; f++)
        {
            Vector3 a = MeshFiles.At(source.Vertices, source.Faces[f * 3]), b = MeshFiles.At(source.Vertices, source.Faces[f * 3 + 1]), c = MeshFiles.At(source.Vertices, source.Faces[f * 3 + 2]), r = new(reach); var (x0, y0, z0) = Cell(Vector3.Min(a, Vector3.Min(b, c)) - r); var (x1, y1, z1) = Cell(Vector3.Max(a, Vector3.Max(b, c)) + r);
            for (int x = x0; x <= x1; x++) for (int y = y0; y <= y1; y++) for (int z = z0; z <= z1; z++) { int key = (x * ny + y) * nz + z; if (!lists.TryGetValue(key, out var l)) lists[key] = l = []; l.Add(f); }
        }
        var result = new float[count * size]; Array.Fill(result, 1f);
        for (int i = 0; i < count; i++)
        {
            var p = MeshFiles.At(points, i); var (x, y, z) = Cell(p); if (!lists.TryGetValue((x * ny + y) * nz + z, out var faces)) continue; float least = float.PositiveInfinity; int best = -1; Vector3 share = default;
            foreach (int f in faces) { var (d, w) = Nearest(p, MeshFiles.At(source.Vertices, source.Faces[f * 3]), MeshFiles.At(source.Vertices, source.Faces[f * 3 + 1]), MeshFiles.At(source.Vertices, source.Faces[f * 3 + 2])); if (d < least) { least = d; best = f; share = w; } }
            for (int k = 0; k < size; k++) result[i * size + k] = colors[source.Faces[best * 3] * size + k] * share.X + colors[source.Faces[best * 3 + 1] * size + k] * share.Y + colors[source.Faces[best * 3 + 2] * size + k] * share.Z;
        }
        return result;
    }

    /// <summary>The place of a triangle nearest to a point: its squared distance and its shares of the corners (Ericson, Real-Time Collision Detection, 5.1.5).</summary>
    internal static (float Distance, Vector3 Shares) Nearest(Vector3 p, Vector3 a, Vector3 b, Vector3 c)
    {
        Vector3 ab = b - a, ac = c - a, ap = p - a; float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap); (float, Vector3) At(float v, float w) => (Vector3.DistanceSquared(p, a + ab * v + ac * w), new(1 - v - w, v, w));
        if (d1 <= 0 && d2 <= 0) return At(0, 0); var bp = p - b; float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp); if (d3 >= 0 && d4 <= d3) return At(1, 0); float vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) return At(d1 / (d1 - d3), 0);
        var cp = p - c; float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp); if (d6 >= 0 && d5 <= d6) return At(0, 1); float vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) return At(0, d2 / (d2 - d6)); float va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { float w = (d4 - d3) / (d4 - d3 + (d5 - d6)); return At(1 - w, w); } float sum = va + vb + vc; return sum == 0 ? At(0, 0) : At(vb / sum, vc / sum);
    }
}
