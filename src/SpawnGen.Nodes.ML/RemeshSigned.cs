using System.Numerics;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// Remesh Mesh's modes that know inside from outside. The distances come from the library's grid (on the GPU), the surface from dual contouring as in Ju et al. (2002): a point in every cell the surface passes, a quad across every
/// edge of the grid whose ends lie on different sides. <c>sdf</c>: the side by the direction of the nearest face; <c>solid</c>: outside is what a ball rolling in from far away can reach.
/// </summary>
internal static class RemeshSigned
{
    /// <summary>The grid: the same as the library's own remesh, so that all modes give points in the same places.</summary>
    static MeshDistanceGrid Grid(Accelerator accelerator, Mesh3D mesh, int resolution, float band, out double scale) { scale = (resolution + 3.0 * band) / resolution; return MeshDistanceGrid.Build(accelerator, mesh.Vertices, mesh.Faces, resolution, (float)(resolution / scale), resolution * .5f); }

    public static async Task<NarrowBandRemesher.Result> SurfaceAsync(Accelerator accelerator, Mesh3D mesh, int resolution, float band, bool sharp)
    {
        var welded = Meshes.Weld(mesh, 1e-5, 0); var source = Grid(accelerator, mesh, resolution, band, out double scale); var result = new NarrowBandRemesher.Result { Source = source };
        var cells = await source.BandVoxelsAsync(0, .87f); if (cells.Length == 0) return result; var (corners, places) = Corners(cells, resolution); var near = await source.ProjectAsync(places);
        // the side of a corner: does it lie in the direction the nearest face, edge or point of the mesh looks?
        var faces = new Directions(welded with { Vertices = Array.ConvertAll(welded.Vertices, v => v * source.Scale + source.Offset) }); var value = new float[places.Length / 3];
        for (int i = 0; i < value.Length; i++) { Vector3 p = MeshFiles.At(places, i), q = MeshFiles.At(near, i), away = p - q; float d = away.Length(); value[i] = d == 0 ? 0 : Vector3.Dot(away, faces.At(q)) >= 0 ? d : -d; }
        Func<float[], Task<Vector3[]>>? normals = sharp ? async points => { var on = await source.ProjectAsync(points); var n = new Vector3[on.Length / 3]; for (int i = 0; i < n.Length; i++) n[i] = faces.FaceAt(MeshFiles.At(on, i)); return n; } : null;
        await ContourAsync(result, cells, corners, places, value, resolution, scale, normals); return result;
    }

    /// <summary>The library's skin (mode udf), but with its points where the planes meet: the direction of the skin at a place is the way from the nearest place of the mesh.</summary>
    public static async Task<NarrowBandRemesher.Result> SharpSkinAsync(Accelerator accelerator, Mesh3D mesh, int resolution, float band)
    {
        var source = Grid(accelerator, mesh, resolution, band, out double scale); var result = new NarrowBandRemesher.Result { Source = source }; var cells = await source.BandVoxelsAsync(band, .87f); if (cells.Length == 0) return result;
        var (corners, places) = Corners(cells, resolution); var value = await source.DistancesAsync(places); for (int i = 0; i < value.Length; i++) value[i] -= band; await ContourAsync(result, cells, corners, places, value, resolution, scale, points => AwayAsync(source, points)); return result;
    }

    static async Task<Vector3[]> AwayAsync(MeshDistanceGrid source, float[] points) { var on = await source.ProjectAsync(points); var way = new Vector3[on.Length / 3]; for (int i = 0; i < way.Length; i++) way[i] = MeshFiles.Unit(MeshFiles.At(points, i) - MeshFiles.At(on, i)); return way; }

    /// <summary>How far the skin of a solid lies outside, in cells: as ComfyUI's.</summary>
    const float Skin = .5f;
    const float Far = 1e9f;

    public static async Task<NarrowBandRemesher.Result> SolidAsync(Accelerator accelerator, Mesh3D mesh, int resolution, float closing, bool sharp)
    {
        var source = Grid(accelerator, mesh, resolution, closing, out double scale); var result = new NarrowBandRemesher.Result { Source = source }; int r = resolution, n = r + 1; long all = (long)n * n * n; if (all > int.MaxValue) throw new NotSupportedException("Remesh Mesh: solid is possible up to a resolution of 1,289.");
        // Corners are kept in blocks of 8 x 8 x 8. Only blocks near the surface know a distance for each corner; a block without one is empty space, and is outside as a whole or not at all.
        var cells = await source.BandVoxelsAsync(1.2f, 1.7f); if (cells.Length == 0) return result; var (_, places) = Corners(cells, r); var distances = await source.DistancesAsync(places); int blocks = n / 8 + 1; var near = new float[blocks * blocks * blocks][];
        for (int i = 0; i < distances.Length; i++) { int x = (int)places[i * 3], y = (int)places[i * 3 + 1], z = (int)places[i * 3 + 2]; ref var b = ref near[Block(x, y, z)]; if (b is null) Array.Fill(b = new float[512], Far); b[Within(x, y, z)] = distances[i]; }
        int Block(int x, int y, int z) => ((x >> 3) * blocks + (y >> 3)) * blocks + (z >> 3); static int Within(int x, int y, int z) => (x & 7) << 6 | (y & 7) << 3 | z & 7; float Distance(int x, int y, int z) => near[Block(x, y, z)] is { } b ? b[Within(x, y, z)] : Far;
        // a ball of the closing radius rolls in from the edge of the grid; what its middle reaches, and then everything within the ball, is outside
        var empty = new bool[near.Length]; var outside = new ulong[near.Length][]; float ball = Math.Max(closing, Skin); bool Out(int x, int y, int z) { int b = Block(x, y, z), w = Within(x, y, z); return outside[b] is { } o ? (o[w >> 6] >> (w & 63) & 1) != 0 : empty[b]; }
        void Mark(int x, int y, int z) { int b = Block(x, y, z), w = Within(x, y, z); (outside[b] ??= new ulong[8])[w >> 6] |= 1UL << (w & 63); } var front = new Queue<(int X, int Y, int Z)>(); var whole = new Stack<(int X, int Y, int Z)>(); var edge = new List<(int X, int Y, int Z)>();
        void Reach(int x, int y, int z)
        {
            if ((uint)x > r || (uint)y > r || (uint)z > r) return; int b = Block(x, y, z); if (near[b] is not null) { if (!Out(x, y, z) && Distance(x, y, z) >= ball) { Mark(x, y, z); front.Enqueue((x, y, z)); } return; }
            // an empty block: all of it at once, and on to everything that touches it
            if (empty[b]) return; empty[b] = true; int bx = x & ~7, by = y & ~7, bz = z & ~7; whole.Push((bx, by, bz));
        }
        void Blocks() { while (whole.TryPop(out var b)) for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) { Reach(b.X - 1, b.Y + i, b.Z + j); Reach(b.X + 8, b.Y + i, b.Z + j); Reach(b.X + i, b.Y - 1, b.Z + j); Reach(b.X + i, b.Y + 8, b.Z + j); Reach(b.X + i, b.Y + j, b.Z - 1); Reach(b.X + i, b.Y + j, b.Z + 8); } }
        for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) { Reach(a, b, 0); Reach(a, b, r); Reach(a, 0, b); Reach(a, r, b); Reach(0, a, b); Reach(r, a, b); } Blocks();
        while (front.TryDequeue(out var c)) { bool last = false; for (int s = 0; s < 6; s++) { int x = c.X + (s == 0 ? 1 : s == 1 ? -1 : 0), y = c.Y + (s == 2 ? 1 : s == 3 ? -1 : 0), z = c.Z + (s == 4 ? 1 : s == 5 ? -1 : 0); if ((uint)x > r || (uint)y > r || (uint)z > r || Out(x, y, z)) continue; if (Distance(x, y, z) >= ball) { Reach(x, y, z); if (whole.Count > 0) Blocks(); } else last = true; } if (last) edge.Add(c); }
        // back to the skin: from the last places of the ball's middle, no further than the ball is wide
        int wide = (int)MathF.Ceiling(ball); var inBall = new List<(int X, int Y, int Z)>(); for (int x = -wide; x <= wide; x++) for (int y = -wide; y <= wide; y++) for (int z = -wide; z <= wide; z++) if (x * x + y * y + z * z <= ball * ball + .01f) inBall.Add((x, y, z));
        var grown = new List<(int X, int Y, int Z)>(); foreach (var c in edge) foreach (var (dx, dy, dz) in inBall) { int x = c.X + dx, y = c.Y + dy, z = c.Z + dz; if ((uint)x > r || (uint)y > r || (uint)z > r || Out(x, y, z) || Distance(x, y, z) < Skin) continue; Mark(x, y, z); grown.Add((x, y, z)); }
        // the cells with corners on both sides
        var mixed = new HashSet<int>(); foreach (var (x, y, z) in edge.Concat(grown)) { for (int i = x - 1; i <= x; i++) for (int j = y - 1; j <= y; j++) for (int k = z - 1; k <= z; k++) { if (i < 0 || j < 0 || k < 0 || i >= r || j >= r || k >= r) continue; bool side = Out(i, j, k); for (int o = 1; o < 8; o++) if (Out(i + (o & 1), j + (o >> 1 & 1), k + (o >> 2)) != side) { mixed.Add((i * n + j) * n + k); break; } } }
        var ordered = mixed.ToArray(); Array.Sort(ordered); var used = new int[ordered.Length * 3]; for (int i = 0; i < ordered.Length; i++) { int c = ordered[i]; used[i * 3] = c / n / n; used[i * 3 + 1] = c / n % n; used[i * 3 + 2] = c % n; } if (used.Length == 0) return result;
        var (corners, spots) = Corners(used, r); var value = new float[spots.Length / 3];
        var on = await source.ProjectAsync(spots); for (int i = 0; i < value.Length; i++) value[i] = Out((int)spots[i * 3], (int)spots[i * 3 + 1], (int)spots[i * 3 + 2]) ? 1 : -1;
        // where the skin crosses an edge of the grid, from the end outside (a) to the one inside (b)
        float Crossing(int a, int b)
        {
            Vector3 one = MeshFiles.At(spots, a) - MeshFiles.At(on, a), two = MeshFiles.At(spots, b) - MeshFiles.At(on, b); float before = Math.Max(one.Length() - Skin, 0);
            // behind the wall the distance grows again, so there it counts on the other side; and in an opening that is closed there is no wall at all: half way
            float behind = Vector3.Dot(one, two) < 0 ? -(two.Length() + Skin) : two.Length() - Skin; return behind < 0 ? before / (before - behind) : .5f;
        }
        await ContourAsync(result, used, corners, spots, value, r, scale, sharp ? points => AwayAsync(source, points) : null, Crossing); return result;
    }

    /// <summary>The corners of the cells, each once: per cell their eight numbers (bit 0: +x, 1: +y, 2: +z), and their places.</summary>
    static (int[] Corners, float[] Places) Corners(int[] cells, int resolution)
    {
        int count = cells.Length / 3; long n = resolution + 1; var number = new Dictionary<long, int>(count * 2); var corners = new int[count * 8]; var places = new List<float>(count * 6);
        for (int i = 0; i < count; i++) for (int o = 0; o < 8; o++) { int x = cells[i * 3] + (o & 1), y = cells[i * 3 + 1] + (o >> 1 & 1), z = cells[i * 3 + 2] + (o >> 2); long key = (x * n + y) * n + z; if (!number.TryGetValue(key, out int at)) { number[key] = at = places.Count / 3; places.Add(x); places.Add(y); places.Add(z); } corners[i * 8 + o] = at; }
        return (corners, [.. places]);
    }

    /// <param name="value">At each corner: 0 or above outside, below 0 inside</param>
    /// <param name="crossing">How far from the corner outside to the one inside the surface lies (0 to 1); null: from the two values</param>
    /// <param name="normals">The direction of the surface at points of it; then the point of a cell lies where the planes there meet (sharp edges), else in the middle of the crossings</param>
    static async Task ContourAsync(NarrowBandRemesher.Result result, int[] cells, int[] corners, float[] places, float[] value, int resolution, double scale, Func<float[], Task<Vector3[]>>? normals, Func<int, int, float>? crossing = null)
    {
        int count = cells.Length / 3; var points = new Vector3[count]; var crossings = new Dictionary<long, int>(); var at = new List<float>(); var own = new List<int>[count];
        for (int i = 0; i < count; i++)
        {
            own[i] = []; for (int axis = 0; axis < 3; axis++) for (int o = 0; o < 8; o++)
                {
                    if ((o >> axis & 1) != 0) continue; int a = corners[i * 8 + o], b = corners[i * 8 + (o | 1 << axis)]; float va = value[a], vb = value[b]; if (va < 0 == vb < 0) continue; long key = a * (long)value.Length + b;      // not a << 32 | b: its hash is a ^ b, nearly the same for all
                    if (!crossings.TryGetValue(key, out int c)) { crossings[key] = c = at.Count / 3; float part = crossing is null ? va / (va - vb) : va >= 0 ? crossing(a, b) : 1 - crossing(b, a); var p = Vector3.Lerp(MeshFiles.At(places, a), MeshFiles.At(places, b), part); at.Add(p.X); at.Add(p.Y); at.Add(p.Z); } own[i].Add(c);
                }
        }
        var where = at.ToArray(); var direction = normals is null ? null : await normals(where);
        for (int i = 0; i < count; i++)
        {
            var low = new Vector3(cells[i * 3], cells[i * 3 + 1], cells[i * 3 + 2]); if (own[i].Count == 0) { points[i] = low + new Vector3(.5f); continue; } var middle = Vector3.Zero; foreach (int c in own[i]) middle += MeshFiles.At(where, c); middle /= own[i].Count;
            points[i] = direction is null ? middle : Vector3.Clamp(Meeting(own[i], where, direction, middle), low, low + Vector3.One);
        }
        // a quad across every edge that crosses: the four cells around it
        var cellAt = new Dictionary<long, int>(count); long R = resolution; for (int i = 0; i < count; i++) cellAt[(cells[i * 3] * R + cells[i * 3 + 1]) * R + cells[i * 3 + 2]] = i; int Cell(int x, int y, int z) => x < 0 || y < 0 || z < 0 || x >= R || y >= R || z >= R ? -1 : cellAt.GetValueOrDefault((x * R + y) * R + z, -1);
        var quads = new List<(int A, int B, int C, int D)>(); (int, int, int)[][] around = [[(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)], [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]];
        var q = new int[4]; for (int i = 0; i < count; i++) for (int axis = 0; axis < 3; axis++)
            {
                int o = 7 & ~(1 << axis); bool from = value[corners[i * 8 + o]] < 0, to = value[corners[i * 8 + 7]] < 0; if (from == to) continue; int x = cells[i * 3], y = cells[i * 3 + 1], z = cells[i * 3 + 2]; bool whole = true;
                for (int k = 0; k < 4; k++) { var (dx, dy, dz) = around[axis][k]; q[k] = Cell(x + dx, y + dy, z + dz); whole &= q[k] >= 0; } if (!whole) continue; quads.Add(from ? (q[0], q[1], q[2], q[3]) : (q[0], q[3], q[2], q[1]));      // the inside behind: it looks out
            }
        var number = new int[count]; Array.Fill(number, -1); var used = new List<int>(); int Number(int c) { if (number[c] < 0) { number[c] = used.Count; used.Add(c); } return number[c]; } var faces = new List<int>(quads.Count * 6);
        foreach (var (a, b, c, d) in quads)
        {
            // cut along the diagonal that bends less
            float Bend(int p, int q, int r, int s) { Vector3 one = Vector3.Cross(points[q] - points[p], points[r] - points[p]), two = Vector3.Cross(points[r] - points[p], points[s] - points[p]); float l = one.Length() * two.Length(); return l > 0 ? Vector3.Dot(one, two) / l : -1; }
            int i = Number(a), j = Number(b), k = Number(c), l = Number(d); faces.AddRange(Bend(a, b, c, d) >= Bend(b, c, d, a) ? [i, j, k, i, k, l] : [j, k, l, j, l, i]);
        }
        var vertices = new float[used.Count * 3]; for (int i = 0; i < used.Count; i++) { var p = points[used[i]]; for (int k = 0; k < 3; k++) vertices[i * 3 + k] = (float)((p[k] / resolution - .5) * scale); } result.Positions = vertices; result.Faces = [.. faces];
    }

    /// <summary>
    /// The place nearest to all planes through the crossings (least squares), seen from their middle. Directions in which the planes say next to nothing, along an edge or a flat surface, are left at the middle: Jacobi's eigenvectors
    /// of the 3 x 3 matrix, those below a tenth of the largest not used.
    /// </summary>
    static Vector3 Meeting(List<int> crossings, float[] where, Vector3[] direction, Vector3 middle)
    {
        double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0, bx = 0, by = 0, bz = 0; foreach (int c in crossings) { var n = direction[c]; double d = Vector3.Dot(n, MeshFiles.At(where, c) - middle); xx += n.X * n.X; xy += n.X * n.Y; xz += n.X * n.Z; yy += n.Y * n.Y; yz += n.Y * n.Z; zz += n.Z * n.Z; bx += n.X * d; by += n.Y * d; bz += n.Z * d; }
        double[,] a = { { xx, xy, xz }, { xy, yy, yz }, { xz, yz, zz } }, v = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
        for (int round = 0; round < 12; round++) for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++)
                {
                    if (Math.Abs(a[p, q]) < 1e-14) continue; double angle = (a[q, q] - a[p, p]) / (2 * a[p, q]), t = (angle >= 0 ? 1 : -1) / (Math.Abs(angle) + Math.Sqrt(angle * angle + 1)), cos = 1 / Math.Sqrt(t * t + 1), sin = t * cos;
                    for (int k = 0; k < 3; k++) { double kp = a[k, p], kq = a[k, q]; a[k, p] = cos * kp - sin * kq; a[k, q] = sin * kp + cos * kq; } for (int k = 0; k < 3; k++) { double pk = a[p, k], qk = a[q, k]; a[p, k] = cos * pk - sin * qk; a[q, k] = sin * pk + cos * qk; } for (int k = 0; k < 3; k++) { double kp = v[k, p], kq = v[k, q]; v[k, p] = cos * kp - sin * kq; v[k, q] = sin * kp + cos * kq; }
                }
        double most = Math.Max(a[0, 0], Math.Max(a[1, 1], a[2, 2])), x = 0, y = 0, z = 0; for (int k = 0; k < 3; k++) { if (!(a[k, k] > .1 * most)) continue; double part = (v[0, k] * bx + v[1, k] * by + v[2, k] * bz) / a[k, k]; x += v[0, k] * part; y += v[1, k] * part; z += v[2, k] * part; }
        return middle + new Vector3((float)x, (float)y, (float)z);
    }

    /// <summary>Which way a mesh looks at a place of its surface: a face's direction, on an edge its two faces', at a point its faces' by their angles there (Baerentzen and Aanaes, 2005: the only choice that always tells the side).</summary>
    sealed class Directions
    {
        const float Cell = 2; readonly Mesh3D _mesh; readonly Vector3[] _face, _vertex; readonly Dictionary<(int, int), Vector3> _edge = []; readonly Dictionary<(int, int, int), List<int>> _faces = [];
        public Directions(Mesh3D mesh)
        {
            _mesh = mesh; _face = new Vector3[mesh.FaceCount]; _vertex = new Vector3[mesh.VertexCount];
            for (int f = 0; f < _face.Length; f++)
            {
                var (a, b, c) = Points(f); _face[f] = MeshFiles.Unit(Vector3.Cross(b - a, c - a)); for (int k = 0; k < 3; k++) { int i = mesh.Faces[f * 3 + k], j = mesh.Faces[f * 3 + (k + 1) % 3], l = mesh.Faces[f * 3 + (k + 2) % 3]; Vector3 p = MeshFiles.At(mesh.Vertices, i), u = MeshFiles.Unit(MeshFiles.At(mesh.Vertices, j) - p), w = MeshFiles.Unit(MeshFiles.At(mesh.Vertices, l) - p); _vertex[i] += _face[f] * MathF.Acos(Math.Clamp(Vector3.Dot(u, w), -1, 1)); var key = i < j ? (i, j) : (j, i); _edge[key] = _edge.GetValueOrDefault(key) + _face[f]; }
                Vector3 low = Vector3.Min(a, Vector3.Min(b, c)) - new Vector3(.01f), high = Vector3.Max(a, Vector3.Max(b, c)) + new Vector3(.01f); var (x0, y0, z0) = At3(low); var (x1, y1, z1) = At3(high); for (int x = x0; x <= x1; x++) for (int y = y0; y <= y1; y++) for (int z = z0; z <= z1; z++) { if (!_faces.TryGetValue((x, y, z), out var l)) _faces[(x, y, z)] = l = []; l.Add(f); }
            }
        }
        static (int, int, int) At3(Vector3 p) => ((int)MathF.Floor(p.X / Cell), (int)MathF.Floor(p.Y / Cell), (int)MathF.Floor(p.Z / Cell)); (Vector3, Vector3, Vector3) Points(int f) => (MeshFiles.At(_mesh.Vertices, _mesh.Faces[f * 3]), MeshFiles.At(_mesh.Vertices, _mesh.Faces[f * 3 + 1]), MeshFiles.At(_mesh.Vertices, _mesh.Faces[f * 3 + 2]));
        (int Face, Vector3 Shares) Find(Vector3 p) { int best = -1; float least = float.PositiveInfinity; Vector3 shares = default; if (_faces.TryGetValue(At3(p), out var l)) foreach (int f in l) { var (a, b, c) = Points(f); var (d, s) = MeshParts.Nearest(p, a, b, c); if (d < least && _face[f] != Vector3.Zero) { least = d; best = f; shares = s; } } return (best, shares); }
        public Vector3 FaceAt(Vector3 p) { int f = Find(p).Face; return f < 0 ? Vector3.Zero : _face[f]; }
        public Vector3 At(Vector3 p)
        {
            var (f, s) = Find(p); if (f < 0) return Vector3.Zero; const float near = 1e-3f; int i = _mesh.Faces[f * 3], j = _mesh.Faces[f * 3 + 1], k = _mesh.Faces[f * 3 + 2]; if (s.X > 1 - near) return _vertex[i]; if (s.Y > 1 - near) return _vertex[j]; if (s.Z > 1 - near) return _vertex[k];
            Vector3 Edge(int a, int b) => _edge[a < b ? (a, b) : (b, a)]; return s.X < near ? Edge(j, k) : s.Y < near ? Edge(i, k) : s.Z < near ? Edge(i, j) : _face[f];
        }
    }
}
