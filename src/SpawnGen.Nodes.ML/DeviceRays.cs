using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnGen.Nodes.Core;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using IV = ILGPU.Runtime.ArrayView1D<int, ILGPU.Stride1D.Dense>;

namespace SpawnGen.Nodes.ML;

/// <summary>The bakes' rays on the graphics card, through the same grid as <see cref="FaceFinder.Cast"/>. In portions, so that no driver's time limit is met and the page gets its turn.</summary>
public sealed class DeviceRays(Accelerator accelerator) : IMeshRays
{
    const int Places = 65536, RaysAtOnce = 8;

    // In the browser both kernels start with boxed arguments and no launcher delegate exists at all. Creating one (ILGPU's stream loaders make a closure per combination of parameter types) killed the page in the AOT build, and only there: mono looks
    // the closure up among its compiled generic instances and dies on another entry in the same slot (mono_marshal_get_delegate_invoke, loader.c:1826, 2026-12-28). Which combinations it hits changes with every build, so only an AOT build can show it.
    static void Start(Accelerator accelerator, Kernel boxed, int count, params object[] args) => boxed.LaunchBoxed(accelerator.DefaultStream, new Index1D(count), args);

    sealed class Grid : IDisposable
    {
        public readonly MemoryBuffer1D<float, Stride1D.Dense> Info, Corners; public readonly MemoryBuffer1D<int, Stride1D.Dense> Start, List;
        public Grid(Accelerator a, FaceFinder f, float near, float far, bool front, bool both = true) { var d = f.Data(); Info = a.Allocate1D(new[] { d.Low.X, d.Low.Y, d.Low.Z, d.Cell, d.X, d.Y, d.Z, near, far, front ? 1f : 0, both ? 1f : 0 }); Start = a.Allocate1D(d.Start); List = a.Allocate1D(d.List.Length > 0 ? d.List : [0]); Corners = a.Allocate1D(d.Corners); }
        public void Dispose() { Info.Dispose(); Start.Dispose(); List.Dispose(); Corners.Dispose(); }
    }

    public Task<float[]> FacingAsync(FaceFinder finder, float[] places, float band, bool front, CancellationToken ct) => HitsAsync(finder, places, band, front, true, ct);
    public Task<float[]> FirstAsync(FaceFinder finder, float[] places, float far, CancellationToken ct) => HitsAsync(finder, places, far, false, false, ct);
    async Task<float[]> HitsAsync(FaceFinder finder, float[] places, float band, bool front, bool both, CancellationToken ct)
    {
        int n = places.Length / IMeshRays.Stride; if (n == 0) return []; using var grid = new Grid(accelerator, finder, 0, band, front, both); using var at = accelerator.Allocate1D(places); using var hits = accelerator.Allocate1D<float>(n * 4L); Action<Index1D, FV, IV, IV, FV, FV, FV, int> code = FacingKernel; var boxed = accelerator.LoadBoxedLaunchAutoGroupedKernel(code.Method, out _); var kernel = boxed is null ? accelerator.LoadAutoGroupedStreamKernel(code) : null;
        for (int first = 0; first < n; first += Places) { int count = Math.Min(Places, n - first); if (boxed is not null) Start(accelerator, boxed, count, grid.Info.View, grid.Start.View, grid.List.View, grid.Corners.View, at.View, hits.View, first); else kernel!(count, grid.Info.View, grid.Start.View, grid.List.View, grid.Corners.View, at.View, hits.View, first); await accelerator.SynchronizeAsync(); ct.ThrowIfCancellationRequested(); }
        return await hits.CopyToHostAsync();
    }

    public async Task<int[]> BlockedAsync(FaceFinder finder, float[] places, float[] rays, float near, float far, CancellationToken ct)
    {
        int n = places.Length / IMeshRays.Stride, m = rays.Length / 3; if (n == 0) return []; using var grid = new Grid(accelerator, finder, near, far, false); using var at = accelerator.Allocate1D(places); using var way = accelerator.Allocate1D(rays); using var blocked = accelerator.Allocate1D<int>(n); blocked.MemSetToZero(); Action<Index1D, FV, IV, IV, FV, FV, FV, IV, int, int, int> code = BlockedKernel; var boxed = accelerator.LoadBoxedLaunchAutoGroupedKernel(code.Method, out _); var kernel = boxed is null ? accelerator.LoadAutoGroupedStreamKernel(code) : null;
        for (int first = 0; first < n; first += Places) for (int ray = 0; ray < m; ray += RaysAtOnce) { int count = Math.Min(Places, n - first), end = Math.Min(m, ray + RaysAtOnce); if (boxed is not null) Start(accelerator, boxed, count, grid.Info.View, grid.Start.View, grid.List.View, grid.Corners.View, at.View, way.View, blocked.View, first, ray, end); else kernel!(count, grid.Info.View, grid.Start.View, grid.List.View, grid.Corners.View, at.View, way.View, blocked.View, first, ray, end); await accelerator.SynchronizeAsync(); ct.ThrowIfCancellationRequested(); }
        return await blocked.CopyToHostAsync();
    }

    static void FacingKernel(Index1D index, FV info, IV start, IV list, FV corners, FV places, FV hits, int first)
    {
        int i = index + first, o = i * IMeshRays.Stride; float px = places[o], py = places[o + 1], pz = places[o + 2], dx = places[o + 3], dy = places[o + 4], dz = places[o + 5], far = info[8]; int front = info[9] > 0 ? 1 : 0;
        int up = Walk(info, start, list, corners, px, py, pz, dx, dy, dz, 0, far, front, 0, out float t, out float v, out float w); if (up >= 0) far = t;
        if (info[10] > 0) { int down = Walk(info, start, list, corners, px, py, pz, -dx, -dy, -dz, 0, far, -front, 0, out float t2, out float v2, out float w2); if (down >= 0) { up = down; t = -t2; v = v2; w = w2; } }
        hits[i * 4] = up; hits[i * 4 + 1] = v; hits[i * 4 + 2] = w; hits[i * 4 + 3] = t;
    }

    static void BlockedKernel(Index1D index, FV info, IV start, IV list, FV corners, FV places, FV rays, IV blocked, int first, int from, int to)
    {
        int i = index + first, o = i * IMeshRays.Stride; float px = places[o], py = places[o + 1], pz = places[o + 2], nx = places[o + 3], ny = places[o + 4], nz = places[o + 5], sin = places[o + 6], cos = places[o + 7];
        float tx = 0, ty = nz, tz = -ny; if (MathF.Abs(nx) >= .9f) { tx = -nz; ty = 0; tz = nx; } float l = 1 / MathF.Sqrt(tx * tx + ty * ty + tz * tz); tx *= l; ty *= l; tz *= l; float bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx; float ux = tx * cos + bx * sin, uy = ty * cos + by * sin, uz = tz * cos + bz * sin, wx = bx * cos - tx * sin, wy = by * cos - ty * sin, wz = bz * cos - tz * sin;
        int count = 0; for (int k = from; k < to; k++) { float a = rays[k * 3], b = rays[k * 3 + 1], c = rays[k * 3 + 2]; if (Walk(info, start, list, corners, px, py, pz, ux * a + wx * b + nx * c, uy * a + wy * b + ny * c, uz * a + wz * b + nz * c, info[7], info[8], 0, 1, out _, out _, out _) >= 0) count++; } blocked[i] += count;
    }

    /// <summary><see cref="FaceFinder.Cast"/>: the nearest face along a ray (any: the first one found). front: 1 only faces that look along it, -1 against it, 0 all.</summary>
    static int Walk(FV info, IV start, IV list, FV corners, float ox, float oy, float oz, float dx, float dy, float dz, float from, float to, int front, int any, out float least, out float sv, out float sw)
    {
        least = to; sv = 0; sw = 0; float cell = info[3]; int nx = (int)info[4], ny = (int)info[5], nz = (int)info[6]; float lx = info[0], ly = info[1], lz = info[2], enter = from, leave = to;
        // no direction is exactly along a wall: a tiny one instead of 0 keeps the divisions finite
        float ex = MathF.Abs(dx) < 1e-9f ? 1e-9f : dx, ey = MathF.Abs(dy) < 1e-9f ? 1e-9f : dy, ez = MathF.Abs(dz) < 1e-9f ? 1e-9f : dz; float ix = 1 / ex, iy = 1 / ey, iz = 1 / ez;
        float a = (lx - ox) * ix, b = (lx + nx * cell - ox) * ix; enter = MathF.Max(enter, MathF.Min(a, b)); leave = MathF.Min(leave, MathF.Max(a, b)); a = (ly - oy) * iy; b = (ly + ny * cell - oy) * iy; enter = MathF.Max(enter, MathF.Min(a, b)); leave = MathF.Min(leave, MathF.Max(a, b)); a = (lz - oz) * iz; b = (lz + nz * cell - oz) * iz; enter = MathF.Max(enter, MathF.Min(a, b)); leave = MathF.Min(leave, MathF.Max(a, b)); if (enter > leave) return -1;
        int x = Math.Min(Math.Max((int)((ox + ex * enter - lx) / cell), 0), nx - 1), y = Math.Min(Math.Max((int)((oy + ey * enter - ly) / cell), 0), ny - 1), z = Math.Min(Math.Max((int)((oz + ez * enter - lz) / cell), 0), nz - 1); int sx = ex > 0 ? 1 : -1, sy = ey > 0 ? 1 : -1, sz = ez > 0 ? 1 : -1;
        float tx = (lx + (x + (ex > 0 ? 1 : 0)) * cell - ox) * ix, ty = (ly + (y + (ey > 0 ? 1 : 0)) * cell - oy) * iy, tz = (lz + (z + (ez > 0 ? 1 : 0)) * cell - oz) * iz, wx = cell * MathF.Abs(ix), wy = cell * MathF.Abs(iy), wz = cell * MathF.Abs(iz); int best = -1, most = nx + ny + nz + 3;
        for (int step = 0; step < most; step++)
        {
            int at = (x * ny + y) * nz + z, end = start[at + 1]; for (int k = start[at]; k < end; k++)
            {
                int f = list[k], o = f * 9; float e0 = corners[o + 3], e1 = corners[o + 4], e2 = corners[o + 5], g0 = corners[o + 6], g1 = corners[o + 7], g2 = corners[o + 8]; float h0 = dy * g2 - dz * g1, h1 = dz * g0 - dx * g2, h2 = dx * g1 - dy * g0, det = e0 * h0 + e1 * h1 + e2 * h2;
                // det is minus the face's normal along the ray
                if (det == 0 || front > 0 && det >= 0 || front < 0 && det <= 0) continue; float inv = 1 / det, s0 = ox - corners[o], s1 = oy - corners[o + 1], s2 = oz - corners[o + 2], v = (s0 * h0 + s1 * h1 + s2 * h2) * inv; if (v < -1e-5f || v > 1.00001f) continue; float q0 = s1 * e2 - s2 * e1, q1 = s2 * e0 - s0 * e2, q2 = s0 * e1 - s1 * e0, w = (dx * q0 + dy * q1 + dz * q2) * inv; if (w < -1e-5f || v + w > 1.00001f) continue;
                float t = (g0 * q0 + g1 * q1 + g2 * q2) * inv; if (t < from || t > least) continue; least = t; best = f; sv = v; sw = w; if (any != 0) return best;
            }
            float next = MathF.Min(tx, MathF.Min(ty, tz)); if (next > leave || best >= 0 && least <= next) return best;
            if (tx <= ty && tx <= tz) { x += sx; tx += wx; if (x < 0 || x >= nx) return best; } else if (ty <= tz) { y += sy; ty += wy; if (y < 0 || y >= ny) return best; } else { z += sz; tz += wz; if (z < 0 || z >= nz) return best; }
        }
        return best;
    }
}
