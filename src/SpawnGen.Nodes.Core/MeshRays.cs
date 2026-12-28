using System.Numerics;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>Who casts the rays of the bakes: the graphics card (SpawnGen.Nodes.ML's DeviceRays), or the processor here.</summary>
public interface IMeshRays
{
    /// <summary>Values of a place: position, direction (both 3), then sine and cosine of the angle its rays are turned by.</summary>
    public const int Stride = 8;
    /// <summary>For each place the nearest face of the mesh along its direction or against it, no further than <paramref name="band"/>: face (-1: none), shares of the second and third corner, and how far along the direction (negative: against it).</summary>
    /// <param name="front">Only faces that look to the side of the direction</param>
    Task<float[]> FacingAsync(FaceFinder finder, float[] places, float band, bool front, CancellationToken ct);
    /// <summary>For each place the first face along its direction, no further than <paramref name="far"/>; as <see cref="FacingAsync"/>.</summary>
    Task<float[]> FirstAsync(FaceFinder finder, float[] places, float far, CancellationToken ct);
    /// <summary>For each place how many of the rays (3 values each, about the direction) meet a face between two distances.</summary>
    Task<int[]> BlockedAsync(FaceFinder finder, float[] places, float[] rays, float near, float far, CancellationToken ct);
}

/// <summary>Long work in the browser's one thread: the page gets its turn again and again, and the work can be stopped. Elsewhere all cores share it.</summary>
public static class Breathing
{
    public static async Task RowsAsync(int count, CancellationToken ct, Action<int> row)
    {
        if (!OperatingSystem.IsBrowser()) { Parallel.For(0, count, new ParallelOptions { CancellationToken = ct }, row); return; }
        long last = Environment.TickCount64; for (int i = 0; i < count; i++) { row(i); if (Environment.TickCount64 - last < 40) continue; await Task.Delay(1, ct); last = Environment.TickCount64; } ct.ThrowIfCancellationRequested();
    }
}

public sealed class HostRays : IMeshRays
{
    const int Row = 256;
    public Task<float[]> FacingAsync(FaceFinder finder, float[] places, float band, bool front, CancellationToken ct) => HitsAsync(finder, places, band, front, true, ct);
    public Task<float[]> FirstAsync(FaceFinder finder, float[] places, float far, CancellationToken ct) => HitsAsync(finder, places, far, false, false, ct);
    static async Task<float[]> HitsAsync(FaceFinder finder, float[] places, float band, bool front, bool both, CancellationToken ct)
    {
        int n = places.Length / IMeshRays.Stride; var hits = new float[n * 4]; await Breathing.RowsAsync((n + Row - 1) / Row, ct, row =>
        {
            for (int i = row * Row; i < Math.Min(n, (row + 1) * Row); i++)
            {
                int o = i * IMeshRays.Stride; Vector3 p = new(places[o], places[o + 1], places[o + 2]), d = new(places[o + 3], places[o + 4], places[o + 5]); var up = finder.Cast(p, d, 0, band, front ? d : default); var down = both ? finder.Cast(p, -d, 0, up.Face >= 0 ? up.Distance : band, front ? d : default) : (-1, default, 0); var hit = down.Face >= 0 ? down : up;
                (hits[i * 4], hits[i * 4 + 1], hits[i * 4 + 2], hits[i * 4 + 3]) = (hit.Face, hit.Shares.Y, hit.Shares.Z, down.Face >= 0 ? -down.Distance : up.Distance);
            }
        }); return hits;
    }
    public async Task<int[]> BlockedAsync(FaceFinder finder, float[] places, float[] rays, float near, float far, CancellationToken ct)
    {
        int n = places.Length / IMeshRays.Stride; var blocked = new int[n]; await Breathing.RowsAsync((n + Row - 1) / Row, ct, row =>
        {
            for (int i = row * Row; i < Math.Min(n, (row + 1) * Row); i++)
            {
                int o = i * IMeshRays.Stride; Vector3 p = new(places[o], places[o + 1], places[o + 2]), d = new(places[o + 3], places[o + 4], places[o + 5]); var (t, b) = Across(d, places[o + 6], places[o + 7]); int count = 0; for (int k = 0; k < rays.Length; k += 3) if (finder.Cast(p, t * rays[k] + b * rays[k + 1] + d * rays[k + 2], near, far, default, any: true).Face >= 0) count++; blocked[i] = count;
            }
        }); return blocked;
    }
    /// <summary>Two directions across a third, turned about it (the device's kernel does the same).</summary>
    static (Vector3, Vector3) Across(Vector3 n, float sin, float cos) { var t = Vector3.Normalize(Math.Abs(n.X) < .9f ? new Vector3(0, n.Z, -n.Y) : new Vector3(-n.Z, 0, n.X)); var b = Vector3.Cross(n, t); return (t * cos + b * sin, b * cos - t * sin); }
}
