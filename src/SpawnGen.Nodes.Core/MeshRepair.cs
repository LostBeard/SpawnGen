using System.Numerics;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>Closing holes and taking triangles away (rules and figures measured with ComfyUI bef11fc: tests/SpawnGen.Nodes.Tests/Fixtures/mesh3d/README.md).</summary>
public static class MeshRepair
{
    const int FanUpTo = 8;
    /// <summary>
    /// A little weight of the edge's length, so that short edges go first where the surface is flat. Its size does not matter (2026-12-27: 0 to 0.01 on a ball and a ring: the mean distance stays within 4 %, the worst face jumps about).
    /// </summary>
    const double LengthWeight = 1e-6;

    public static Mesh3D FillHoles(Mesh3D mesh, double maxPerimeter, double weld, int maxVertices, bool chains)
    {
        mesh = weld > 0 ? Meshes.Weld(mesh, weld, 0) with { Uvs = null, Normals = null } : mesh with { Uvs = null, Normals = null }; if (!(maxPerimeter > 0)) return mesh;
        var faces = mesh.Faces; int count = mesh.FaceCount; var uses = new Dictionary<(int, int), int>(faces.Length);
        foreach (var (a, b) in Edges(faces)) { var key = a < b ? (a, b) : (b, a); uses[key] = uses.GetValueOrDefault(key) + 1; }
        var border = Edges(faces).Where(e => e.A != e.B && uses[e.A < e.B ? (e.A, e.B) : (e.B, e.A)] == 1).ToList();
        // connected pieces of the border
        var piece = new Dictionary<int, int>(); var degree = new Dictionary<int, int>(); int Root(int v) { while (piece[v] != v) v = piece[v] = piece[piece[v]]; return v; }
        foreach (var (a, b) in border) { piece.TryAdd(a, a); piece.TryAdd(b, b); degree[a] = degree.GetValueOrDefault(a) + 1; degree[b] = degree.GetValueOrDefault(b) + 1; int x = Root(a), y = Root(b); if (x != y) piece[Math.Max(x, y)] = Math.Min(x, y); }
        var length = new Dictionary<int, double>(); foreach (var (a, b) in border) length[Root(a)] = length.GetValueOrDefault(Root(a)) + Vector3.Distance(MeshFiles.At(mesh.Vertices, a), MeshFiles.At(mesh.Vertices, b));
        var vertices = new List<float>(mesh.Vertices); List<float>? colors = mesh.Colors is { } c ? [.. c] : null; int size = mesh.ColorSize; var apex = new Dictionary<int, int>();
        foreach (var group in piece.Keys.GroupBy(Root).OrderBy(g => g.Key))      // a piece's root is its lowest point
        {
            var points = group.ToList(); if (points.Count < 3 || points.Count > maxVertices || length[group.Key] > maxPerimeter || (!chains && points.Any(p => degree[p] != 2))) continue;
            if (points.Count <= FanUpTo) { apex[group.Key] = group.Key; continue; }
            apex[group.Key] = vertices.Count / 3; for (int k = 0; k < 3; k++) vertices.Add((float)points.Average(p => (double)mesh.Vertices[p * 3 + k])); if (colors is not null) for (int k = 0; k < size; k++) colors.Add((float)points.Average(p => (double)mesh.Colors![p * size + k]));
        }
        var all = new List<int>(faces); foreach (var (a, b) in border) if (apex.TryGetValue(Root(a), out int top) && a != top && b != top) all.AddRange([b, a, top]);
        return mesh with { Vertices = [.. vertices], Colors = colors?.ToArray(), Faces = [.. all] };
    }

    /// <summary>The first edges of all faces, then the second, then the third.</summary>
    static IEnumerable<(int A, int B)> Edges(int[] faces) { for (int k = 0; k < 3; k++) for (int f = 0; f + 2 < faces.Length; f += 3) yield return (faces[f + k], faces[f + (k + 1) % 3]); }

    /// <param name="Optimal">The place of least error for a joined point; false: the middle of the edge</param>
    /// <param name="Line">Weight of the distance to the edges themselves, which keeps ridges</param>
    /// <param name="Feature">Extra weight of edges that bend by at least <paramref name="FeatureAngle"/> degrees</param>
    /// <param name="Clamp">The place of least error stays on the edge</param>
    public sealed record DecimateOptions(bool Optimal = false, double Line = 0, double Feature = 0, double FeatureAngle = 30, bool Clamp = true);

    /// <summary>A symmetric quadric: the weighted sum of squared distances to planes (Garland and Heckbert, 1997).</summary>
    struct Quadric
    {
        double _xx, _xy, _xz, _yy, _yz, _zz, _x, _y, _z, _c;
        public void Plane(double nx, double ny, double nz, double d, double w) { _xx += w * nx * nx; _xy += w * nx * ny; _xz += w * nx * nz; _yy += w * ny * ny; _yz += w * ny * nz; _zz += w * nz * nz; _x += w * nx * d; _y += w * ny * d; _z += w * nz * d; _c += w * d * d; }
        public void Add(in Quadric o) { _xx += o._xx; _xy += o._xy; _xz += o._xz; _yy += o._yy; _yz += o._yz; _zz += o._zz; _x += o._x; _y += o._y; _z += o._z; _c += o._c; }
        public readonly double At(double x, double y, double z) => _xx * x * x + 2 * _xy * x * y + 2 * _xz * x * z + _yy * y * y + 2 * _yz * y * z + _zz * z * z + 2 * (_x * x + _y * y + _z * z) + _c;
        /// <summary>The place of least error; false where it is not one point (a flat surface, a straight ridge).</summary>
        public readonly bool Best(out double x, out double y, out double z)
        {
            double a = _yy * _zz - _yz * _yz, b = _xz * _yz - _xy * _zz, c = _xy * _yz - _xz * _yy, det = _xx * a + _xy * b + _xz * c, size = _xx + _yy + _zz; x = y = z = 0; if (!(Math.Abs(det) > 1e-9 * size * size * size)) return false;
            x = -(a * _x + b * _y + c * _z) / det; y = -(b * _x + (_xx * _zz - _xz * _xz) * _y + (_xy * _xz - _xx * _yz) * _z) / det; z = -(c * _x + (_xy * _xz - _xx * _yz) * _y + (_xx * _yy - _xy * _xy) * _z) / det; return true;
        }
    }

    /// <summary>
    /// Joins the two ends of an edge again and again, always the edge that changes the shape least, until <paramref name="target"/> faces are left. Not joined: what would turn a face over, pinch the surface, or pull a border in.
    /// </summary>
    public static Mesh3D Decimate(Mesh3D mesh, int target, DecimateOptions options, CancellationToken ct = default)
    {
        mesh = mesh with { Uvs = null, Normals = null }; if (target <= 0 || mesh.FaceCount <= target) return mesh;
        mesh = Meshes.Weld(mesh, 1e-5, 0); int nv = mesh.VertexCount, size = mesh.ColorSize;
        var f = (int[])mesh.Faces.Clone(); var p = Array.ConvertAll(mesh.Vertices, v => (double)v); var color = mesh.Colors is { } source ? Array.ConvertAll(source, v => (double)v) : null; var alive = new bool[f.Length / 3]; int left = 0;
        for (int t = 0; t < alive.Length; t++) if (f[t * 3] != f[t * 3 + 1] && f[t * 3 + 1] != f[t * 3 + 2] && f[t * 3] != f[t * 3 + 2]) { alive[t] = true; left++; }
        var around = new List<int>[nv]; for (int v = 0; v < nv; v++) around[v] = []; for (int t = 0; t < alive.Length; t++) if (alive[t]) for (int k = 0; k < 3; k++) around[f[t * 3 + k]].Add(t);
        Vector3d Point(int v) => new(p[v * 3], p[v * 3 + 1], p[v * 3 + 2]); Vector3d Normal(int t) => Vector3d.Cross(Point(f[t * 3 + 1]) - Point(f[t * 3]), Point(f[t * 3 + 2]) - Point(f[t * 3]));
        var q = new Quadric[nv]; var edges = new Dictionary<(int, int), (int First, int Second, int Count)>();
        for (int t = 0; t < alive.Length; t++)
        {
            if (!alive[t]) continue; var n = Normal(t); double area = n.Length; if (area > 0) { n /= area; double d = -Vector3d.Dot(n, Point(f[t * 3])); for (int k = 0; k < 3; k++) q[f[t * 3 + k]].Plane(n.X, n.Y, n.Z, d, area); }
            for (int k = 0; k < 3; k++) { int a = f[t * 3 + k], b = f[t * 3 + (k + 1) % 3]; var key = a < b ? (a, b) : (b, a); edges[key] = edges.TryGetValue(key, out var e) ? (e.First, t, e.Count + 1) : (t, -1, 1); }
        }
        var border = new bool[nv]; double sharp = Math.Cos(options.FeatureAngle * Math.PI / 180);
        foreach (var ((a, b), e) in edges)
        {
            Vector3d from = Point(a), along = Point(b) - from; double length = along.Length; if (length == 0) continue; along /= length;
            void Upright(int face, double weight) { var n = Normal(face); if (n.Length == 0) return; var side = Vector3d.Cross(along, n / n.Length); double d = -Vector3d.Dot(side, from); q[a].Plane(side.X, side.Y, side.Z, d, weight * length * length); q[b].Plane(side.X, side.Y, side.Z, d, weight * length * length); }
            if (e.Count != 2) { border[a] = border[b] = true; Upright(e.First, 100); }
            else if (options.Feature > 0 && Vector3d.Dot(Normal(e.First), Normal(e.Second)) < sharp * Normal(e.First).Length * Normal(e.Second).Length) { Upright(e.First, options.Feature); Upright(e.Second, options.Feature); }
            if (options.Line > 0)
            {
                // the distance to the line: to two planes through it
                var one = Vector3d.Cross(along, Math.Abs(along.X) < .8 ? new(1, 0, 0) : new(0, 1, 0)); one /= one.Length; var two = Vector3d.Cross(along, one);
                foreach (int v in new[] { a, b }) foreach (var n in new[] { one, two }) q[v].Plane(n.X, n.Y, n.Z, -Vector3d.Dot(n, from), options.Line * length * length);
            }
        }
        var version = new int[nv]; var queue = new PriorityQueue<(int A, int B, int VersionA, int VersionB), double>();
        void Offer(int a, int b) { var sum = q[a]; sum.Add(q[b]); var (x, _) = Place(a, b, sum); var d = Point(b) - Point(a); double l = Vector3d.Dot(d, d); queue.Enqueue((a, b, version[a], version[b]), Math.Max(sum.At(x.X, x.Y, x.Z), 0) + LengthWeight * l * l); }      // the last part: short edges first where the surface is flat
        (Vector3d Place, double Share) Place(int a, int b, in Quadric sum)
        {
            Vector3d from = Point(a), to = Point(b), along = to - from; if (border[a] != border[b]) return border[a] ? (from, 0) : (to, 1);
            if (!options.Optimal) return (from + along * .5, .5);
            double l = Vector3d.Dot(along, along); double Share(Vector3d x) => l > 0 ? Math.Clamp(Vector3d.Dot(x - from, along) / l, 0, 1) : .5;
            if (sum.Best(out var bx, out var by, out var bz)) { var best = new Vector3d(bx, by, bz); double s = Share(best); if (options.Clamp) return (from + along * s, s); var away = best - (from + along * .5); if (Vector3d.Dot(away, away) <= 4 * l) return (best, s); }
            double least = double.PositiveInfinity, share = .5; foreach (double s in new[] { .5, 0, 1 }) { var x = from + along * s; double error = sum.At(x.X, x.Y, x.Z); if (error < least - 1e-15) { least = error; share = s; } } return (from + along * share, share);
        }
        foreach (var ((a, b), _) in edges) Offer(a, b);
        var mark = new int[nv]; int stamp = 0; var near = new List<int>();
        while (left > target && queue.TryDequeue(out var next, out _))
        {
            var (a, b, va, vb) = next; if (version[a] != va || version[b] != vb) continue; if ((queue.Count & 0xFFFF) == 0) ct.ThrowIfCancellationRequested();
            // the faces between the two go; a point beside both must belong to one of them, or the surface would be pinched
            int shared = 0, common = 0; stamp++; foreach (int t in around[a]) for (int k = 0; k < 3; k++) { int v = f[t * 3 + k]; if (v == b) shared++; mark[v] = stamp; }
            mark[a] = mark[b] = 0; foreach (int t in around[b]) for (int k = 0; k < 3; k++) { int v = f[t * 3 + k]; if (mark[v] == stamp) { common++; mark[v] = 0; } }
            if (shared is 0 or > 2 || common != shared || (border[a] && border[b] && shared != 1) || (left - shared < 4 && !border[a])) continue;
            var sum = q[a]; sum.Add(q[b]); var (place, portion) = Place(a, b, sum);
            bool Turns(int moved, int other)
            {
                foreach (int t in around[moved])
                {
                    int i = f[t * 3], j = f[t * 3 + 1], k = f[t * 3 + 2]; if (i == other || j == other || k == other) continue; var was = Normal(t);
                    Vector3d x = i == moved ? place : Point(i), y = j == moved ? place : Point(j), z = k == moved ? place : Point(k), now = Vector3d.Cross(y - x, z - x); if (Vector3d.Dot(was, now) <= .2 * was.Length * now.Length) return true;
                }
                return false;
            }
            if (Turns(a, b) || Turns(b, a)) continue;
            (p[a * 3], p[a * 3 + 1], p[a * 3 + 2]) = (place.X, place.Y, place.Z); if (color is not null) for (int k = 0; k < size; k++) color[a * size + k] += (color[b * size + k] - color[a * size + k]) * portion;
            q[a] = sum; border[a] |= border[b]; version[a]++; version[b] = -1; near.Clear();
            foreach (int t in around[b]) { if (f[t * 3] == a || f[t * 3 + 1] == a || f[t * 3 + 2] == a) { alive[t] = false; left--; continue; } for (int k = 0; k < 3; k++) if (f[t * 3 + k] == b) f[t * 3 + k] = a; around[a].Add(t); }
            around[b] = []; stamp++; mark[a] = stamp; foreach (int t in around[a]) if (!alive[t]) for (int k = 0; k < 3; k++) { int v = f[t * 3 + k]; if (v != a && v != b) around[v].Remove(t); }
            around[a].RemoveAll(t => !alive[t]); foreach (int t in around[a]) for (int k = 0; k < 3; k++) { int v = f[t * 3 + k]; if (mark[v] != stamp) { mark[v] = stamp; near.Add(v); } }
            foreach (int v in near) Offer(a, v);
        }
        // what is left, numbered anew
        var number = new int[nv]; Array.Fill(number, -1); List<int> kept = [], result = []; for (int v = 0; v < nv; v++) if (around[v].Count > 0) { number[v] = kept.Count; kept.Add(v); } for (int t = 0; t < alive.Length; t++) if (alive[t]) for (int k = 0; k < 3; k++) result.Add(number[f[t * 3 + k]]);
        return mesh with { Vertices = [.. kept.SelectMany(v => new[] { (float)p[v * 3], (float)p[v * 3 + 1], (float)p[v * 3 + 2] })], Colors = color is null ? null : [.. kept.SelectMany(v => Enumerable.Range(0, size).Select(k => (float)color[v * size + k]))], Faces = [.. result] };
    }

    readonly record struct Vector3d(double X, double Y, double Z)
    {
        public double Length => Math.Sqrt(X * X + Y * Y + Z * Z);
        public static Vector3d operator +(Vector3d a, Vector3d b) => new(a.X + b.X, a.Y + b.Y, a.Z + b.Z);
        public static Vector3d operator -(Vector3d a, Vector3d b) => new(a.X - b.X, a.Y - b.Y, a.Z - b.Z);
        public static Vector3d operator *(Vector3d a, double s) => new(a.X * s, a.Y * s, a.Z * s);
        public static Vector3d operator /(Vector3d a, double s) => new(a.X / s, a.Y / s, a.Z / s);
        public static double Dot(Vector3d a, Vector3d b) => a.X * b.X + a.Y * b.Y + a.Z * b.Z;
        public static Vector3d Cross(Vector3d a, Vector3d b) => new(a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X);
    }
}

/// <summary>Fill Holes: closes small holes, for a mesh that has to be closed (3D printing).</summary>
[Node("FillHoles", Category = "3d/mesh", DisplayName = "Fill Holes", OutputNames = ["mesh"], Description = "Closes the holes of a mesh up to a length of their edge. The mesh is kept as it is; colors are averaged. UVs and normals are not kept.")]
public sealed class FillHoles
{
    public Mesh3D Execute(Mesh3D mesh,
        [Input(Min = 0, Step = 0.0001, Tooltip = "The longest edge of a hole that is closed, all around it, in the mesh's own units. 0: none is.")] double max_perimeter = 0.03,
        [Input(Min = 0, Step = 1e-6, Tooltip = "Points nearer than this part of the mesh's diagonal are made one first: a hole is only seen in a mesh whose faces share their points. 0: not.")] double weld_epsilon_rel = 1e-5,
        [Input(Min = 3, Max = 1024, Tooltip = "The most points a hole may have around it. A flat cap suits small holes only: 16 or less is best.")] long max_vertices = 16,
        [Input(Tooltip = "Also close openings that are not a simple ring, such as two holes that touch. The result can be rough.")] bool fill_chains = false) => MeshRepair.FillHoles(mesh, max_perimeter, weld_epsilon_rel, (int)max_vertices, fill_chains);
}

/// <summary>Decimate Mesh: fewer triangles for nearly the same shape.</summary>
[Node("DecimateMesh", Category = "3d/mesh", DisplayName = "Decimate Mesh", OutputNames = ["mesh"], Description = "Takes triangles away until the wanted number is left, always where the shape changes least. Colors are kept; UVs and normals are not.")]
public sealed class DecimateMesh
{
    public static IReadOnlyList<DynamicOption> Modes() =>
    [
        new("midpoint"),
        new("qem", DynamicInput.Float("line_quadric_weight", 0, 0, 100, 0.1, "Keeps ridges and valleys. 0: off."), DynamicInput.Float("feature_edge_quadric_weight", 0, 0, 1000, 1, "Keeps edges that bend sharply. 0: off."),
            DynamicInput.Float("feature_edge_min_dihedral_deg", 30, 0, 180, 1, "From how many degrees an edge bends sharply."), DynamicInput.Boolean("clamp_v_to_edge", true, "A joined point stays on the edge it comes from.")),
    ];

    public Mesh3D Execute(Mesh3D mesh, NodeContext context,
        [Input(Min = 0, Max = 50000000, Tooltip = "The most triangles that are left. 0: none is taken away.")] long target_face_count = 200000,
        [DynamicCombo(nameof(Modes)), Input(Tooltip = "Where a joined point goes. midpoint: the middle of the edge (recommended). qem: where the error is least.")] DynamicChoice? placement_mode = null) =>
        MeshRepair.Decimate(mesh, (int)target_face_count, placement_mode?.Key == "qem" ? new(true, placement_mode.Get("line_quadric_weight", 0.0), placement_mode.Get("feature_edge_quadric_weight", 0.0), placement_mode.Get("feature_edge_min_dihedral_deg", 30.0), placement_mode.Get("clamp_v_to_edge", true)) : new(), context.CancellationToken);
}
