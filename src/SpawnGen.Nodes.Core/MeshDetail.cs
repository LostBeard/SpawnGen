using System.Numerics;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>What a simple mesh lost of a detailed one, as pictures: the directions of its surface and the shade in its crevices (measured with ComfyUI bef11fc: Fixtures/mesh3d/README.md, tex6.py to tex8.py).</summary>
public static class MeshDetail
{
    static (Mesh3D Low, Mesh3D High, int[] Face, Vector3[] Shares, FaceFinder Finder, float Size) Prepare(string node, Mesh3D low, Mesh3D high, int size)
    {
        if (low.Uvs is null) throw new ArgumentException($"{node}: low_poly has no UVs. Put Unwrap Mesh UVs before this node."); if (high.FaceCount == 0) throw new ArgumentException($"{node}: high_poly has no faces.");
        if (low.Normals is null) low = low with { Normals = Meshes.Smooth(low, 180).Normals }; if (high.Normals is null) high = high with { Normals = Meshes.Smooth(high, 180).Normals }; var (face, shares) = MeshTextures.Lay(low, size); var (a, b) = Meshes.Bounds(high.Vertices); return (low, high, face, shares, new FaceFinder(high), Vector3.Distance(a, b));
    }
    static Vector3 Mix(float[] values, Mesh3D mesh, int face, Vector3 s) => MeshFiles.At(values, mesh.Faces[face * 3]) * s.X + MeshFiles.At(values, mesh.Faces[face * 3 + 1]) * s.Y + MeshFiles.At(values, mesh.Faces[face * 3 + 2]) * s.Z;
    /// <summary>The pixels that show a place of the simple mesh, and for each its place and direction (<see cref="IMeshRays.Stride"/>).</summary>
    static async Task<(int[] Pixels, float[] Places)> PlacesAsync(Mesh3D low, int[] face, Vector3[] shares, int size, CancellationToken ct)
    {
        var row = new int[size + 1]; for (int y = 0; y < size; y++) { int n = 0; for (int x = 0; x < size; x++) if (face[y * size + x] >= 0) n++; row[y + 1] = row[y] + n; } var pixels = new int[row[size]]; var places = new float[pixels.Length * IMeshRays.Stride];
        await Breathing.RowsAsync(size, ct, y =>
        {
            int k = row[y]; for (int i = y * size; i < (y + 1) * size; i++)
            {
                if (face[i] < 0) continue; var p = Mix(low.Vertices, low, face[i], shares[i]); var n = MeshFiles.Unit(Mix(low.Normals!, low, face[i], shares[i])); if (n == default) n = Vector3.UnitZ;
                // each pixel turns its rays by its own angle: noise is finer to look at than rings
                uint seed = (uint)i * 2654435769u; seed ^= seed >> 15; seed *= 2246822519u; seed ^= seed >> 13; var (sin, cos) = MathF.SinCos(seed * (2 * MathF.PI / 4294967296f)); int o = k * IMeshRays.Stride; p.CopyTo(places, o); n.CopyTo(places, o + 3); places[o + 6] = sin; places[o + 7] = cos; pixels[k++] = i;
            }
        }); return (pixels, places);
    }

    /// <summary>
    /// The detailed mesh's directions as seen from the simple one's surface: red along U, green towards the picture's top, blue outward (glTF 2.0, 3.9.3: "+X is right and +Y is up"). ComfyUI's green points down and its TANGENT turns it over again;
    /// here both are the standard's way, so that programs that work out the tangents themselves (Blender does) show it right too.
    /// </summary>
    public static async Task<ImageBatch> NormalsAsync(IMeshRays rays, Mesh3D lowPoly, Mesh3D highPoly, int size, double cage, bool ignoreBackfaces, CancellationToken ct = default)
    {
        var (low, high, face, shares, finder, diagonal) = Prepare("Bake Normal Map from Mesh", lowPoly, highPoly, size); var tangents = MeshTextures.Tangents(low); var image = new ImageBatch(1, size, size, 3); for (int i = 0; i < size * size * 3; i++) image.Data[i] = i % 3 == 2 ? 1 : .5f;
        var (pixels, places) = await PlacesAsync(low, face, shares, size, ct); var hits = await rays.FacingAsync(finder, places, (float)cage * diagonal, ignoreBackfaces, ct); const int row = 512;
        await Breathing.RowsAsync((pixels.Length + row - 1) / row, ct, r =>
        {
            for (int k = r * row; k < Math.Min(pixels.Length, (r + 1) * row); k++)
            {
                int hit = (int)hits[k * 4]; if (hit < 0) continue; int i = pixels[k], f = face[i], o = k * IMeshRays.Stride; var s = shares[i]; Vector3 n = new(places[o + 3], places[o + 4], places[o + 5]); float hv = hits[k * 4 + 1], hw = hits[k * 4 + 2]; var h = MeshFiles.Unit(Mix(high.Normals!, high, hit, new(1 - hv - hw, hv, hw))); if (h == default) continue; if (Vector3.Dot(h, n) < 0) h = -h;
                Vector4 t4 = default; for (int c = 0; c < 3; c++) { int v = low.Faces[f * 3 + c] * 4; t4 += new Vector4(tangents[v], tangents[v + 1], tangents[v + 2], tangents[v + 3]) * s[c]; }
                var t = new Vector3(t4.X, t4.Y, t4.Z); t = MeshFiles.Unit(t - n * Vector3.Dot(n, t)); var b = Vector3.Cross(n, t) * (t4.W < 0 ? -1 : 1); (image.Data[i * 3], image.Data[i * 3 + 1], image.Data[i * 3 + 2]) = (Vector3.Dot(h, t) * .5f + .5f, Vector3.Dot(h, b) * .5f + .5f, Vector3.Dot(h, n) * .5f + .5f);
            }
        });
        MeshTextures.Spread([image], face); return image;
    }

    /// <summary>How much of the sky each place of the detailed mesh sees: rays in the directions of a matt surface (cosine) about the simple mesh's normal, as far as <paramref name="reach"/> x the mesh's diagonal; what is nearer than the bias does not count.</summary>
    public static async Task<ImageBatch> OcclusionAsync(IMeshRays rays, Mesh3D lowPoly, Mesh3D highPoly, int size, int samples, double reach, double strength, double bias, CancellationToken ct = default)
    {
        var (low, _, face, shares, finder, diagonal) = Prepare("Bake Ambient Occlusion", lowPoly, highPoly, size); float far = (float)reach * diagonal, near = (float)bias * diagonal; var ways = new float[samples * 3]; for (int k = 0; k < samples; k++) { float v = (k + .5f) / samples, r = MathF.Sqrt(v); var (sin, cos) = MathF.SinCos(k * 2.3999632f); (ways[k * 3], ways[k * 3 + 1], ways[k * 3 + 2]) = (r * cos, r * sin, MathF.Sqrt(1 - v)); }
        // from the detailed surface, in the direction of the simple one
        var (pixels, places) = await PlacesAsync(low, face, shares, size, ct); var hits = await rays.FacingAsync(finder, places, Math.Max(.05f * diagonal, near), true, ct); for (int k = 0; k < pixels.Length; k++) { float up = (hits[k * 4] >= 0 ? hits[k * 4 + 3] : 0) + near; int o = k * IMeshRays.Stride; for (int c = 0; c < 3; c++) places[o + c] += places[o + 3 + c] * up; }
        var blocked = await rays.BlockedAsync(finder, places, ways, near, far, ct); var image = new ImageBatch(1, size, size, 3); Array.Fill(image.Data, 1); for (int k = 0; k < pixels.Length; k++) { float light = Math.Clamp(1 - (float)strength * blocked[k] / samples, 0, 1); int i = pixels[k] * 3; (image.Data[i], image.Data[i + 1], image.Data[i + 2]) = (light, light, light); }
        MeshTextures.Spread([image], face); return image;
    }
}
