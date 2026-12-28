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
    static void Rows(int size, CancellationToken ct, Action<int> row) { if (OperatingSystem.IsBrowser()) for (int y = 0; y < size; y++) { ct.ThrowIfCancellationRequested(); row(y); } else Parallel.For(0, size, new ParallelOptions { CancellationToken = ct }, row); }

    /// <summary>The place of the detailed mesh above or below a point, along a direction and its opposite: the nearer of the two.</summary>
    static (int Face, Vector3 Shares, Vector3 Place) Facing(FaceFinder finder, Vector3 p, Vector3 n, float band, bool front)
    {
        var up = finder.Cast(p, n, 0, band, front ? n : default); var down = finder.Cast(p, -n, 0, up.Face >= 0 ? up.Distance : band, front ? n : default); return down.Face >= 0 ? (down.Face, down.Shares, p - n * down.Distance) : up.Face >= 0 ? (up.Face, up.Shares, p + n * up.Distance) : (-1, default, p);
    }

    /// <summary>
    /// The detailed mesh's directions as seen from the simple one's surface: red along U, green towards the picture's top, blue outward (glTF 2.0, 3.9.3: "+X is right and +Y is up"). ComfyUI's green points down and its TANGENT turns it over again;
    /// here both are the standard's way, so that programs that work out the tangents themselves (Blender does) show it right too.
    /// </summary>
    public static ImageBatch Normals(Mesh3D lowPoly, Mesh3D highPoly, int size, double cage, bool ignoreBackfaces, CancellationToken ct = default)
    {
        var (low, high, face, shares, finder, diagonal) = Prepare("Bake Normal Map from Mesh", lowPoly, highPoly, size); var tangents = MeshTextures.Tangents(low); var image = new ImageBatch(1, size, size, 3); for (int i = 0; i < size * size * 3; i++) image.Data[i] = i % 3 == 2 ? 1 : .5f; float band = (float)cage * diagonal;
        Rows(size, ct, y =>
        {
            for (int x = 0; x < size; x++)
            {
                int i = y * size + x, f = face[i]; if (f < 0) continue; var s = shares[i]; Vector3 p = Mix(low.Vertices, low, f, s), n = MeshFiles.Unit(Mix(low.Normals!, low, f, s)); if (n == default) continue; var (hit, hs, _) = Facing(finder, p, n, band, ignoreBackfaces); if (hit < 0) continue;
                var h = MeshFiles.Unit(Mix(high.Normals!, high, hit, hs)); if (h == default) continue; if (Vector3.Dot(h, n) < 0) h = -h; Vector4 t4 = default; for (int k = 0; k < 3; k++) { int v = low.Faces[f * 3 + k] * 4; t4 += new Vector4(tangents[v], tangents[v + 1], tangents[v + 2], tangents[v + 3]) * s[k]; }
                var t = new Vector3(t4.X, t4.Y, t4.Z); t = MeshFiles.Unit(t - n * Vector3.Dot(n, t)); var b = Vector3.Cross(n, t) * (t4.W < 0 ? -1 : 1); (image.Data[i * 3], image.Data[i * 3 + 1], image.Data[i * 3 + 2]) = (Vector3.Dot(h, t) * .5f + .5f, Vector3.Dot(h, b) * .5f + .5f, Vector3.Dot(h, n) * .5f + .5f);
            }
        });
        MeshTextures.Spread([image], face); return image;
    }

    /// <summary>How much of the sky each place of the detailed mesh sees: rays in the directions of a matt surface (cosine), as far as <paramref name="reach"/> x the mesh's diagonal; what is nearer than the bias does not count.</summary>
    public static ImageBatch Occlusion(Mesh3D lowPoly, Mesh3D highPoly, int size, int samples, double reach, double strength, double bias, CancellationToken ct = default)
    {
        var (low, high, face, shares, finder, diagonal) = Prepare("Bake Ambient Occlusion", lowPoly, highPoly, size); var image = new ImageBatch(1, size, size, 3); Array.Fill(image.Data, 1); float far = (float)reach * diagonal, near = (float)bias * diagonal, band = Math.Max(.05f * diagonal, near); var rays = new Vector3[samples]; for (int k = 0; k < samples; k++) { float v = (k + .5f) / samples, r = MathF.Sqrt(v); var (sin, cos) = MathF.SinCos(k * 2.3999632f); rays[k] = new(r * cos, r * sin, MathF.Sqrt(1 - v)); }
        Rows(size, ct, y =>
        {
            for (int x = 0; x < size; x++)
            {
                int i = y * size + x, f = face[i]; if (f < 0) continue; var s = shares[i]; Vector3 p = Mix(low.Vertices, low, f, s), n = MeshFiles.Unit(Mix(low.Normals!, low, f, s)); if (n == default) continue; var (hit, _, place) = Facing(finder, p, n, band, true); if (hit >= 0) p = place;      // from the detailed surface, in the direction of the simple one
                // each pixel turns the rays by its own angle: noise is finer to look at than rings
                uint seed = (uint)i * 2654435769u; seed ^= seed >> 15; seed *= 2246822519u; seed ^= seed >> 13; var (sin, cos) = MathF.SinCos(seed * (2 * MathF.PI / 4294967296f)); var t = MeshFiles.Unit(Vector3.Cross(n, Math.Abs(n.X) < .9f ? Vector3.UnitX : Vector3.UnitY)); var b = Vector3.Cross(n, t); (t, b) = (t * cos + b * sin, b * cos - t * sin); p += n * near; int blocked = 0;
                foreach (var ray in rays) if (finder.Cast(p, t * ray.X + b * ray.Y + n * ray.Z, near, far, default, any: true).Face >= 0) blocked++; float light = Math.Clamp(1 - (float)strength * blocked / samples, 0, 1); (image.Data[i * 3], image.Data[i * 3 + 1], image.Data[i * 3 + 2]) = (light, light, light);
            }
        });
        MeshTextures.Spread([image], face); return image;
    }
}

/// <summary>Bake Normal Map from Mesh: a detailed mesh's relief as a picture for a simple one.</summary>
[Node("BakeNormalMapFromMesh", Category = "3d/texturing", DisplayName = "Bake Normal Map from Mesh", OutputNames = ["normal_map"], Description = "Draws the fine relief of a detailed mesh for a simple one of the same shape, so that light falls on it as on the original. low_poly needs UVs. Connect the image to normal_map of Apply Texture to Mesh.")]
public sealed class BakeNormalMapFromMesh
{
    public ImageBatch Execute([Input(Tooltip = "The simple mesh, with UVs.")] Mesh3D low_poly, [Input(Tooltip = "The detailed mesh it was made from.")] Mesh3D high_poly, NodeContext context, [Input(Min = 64, Max = 8192, Step = 64)] long resolution = 1024,
        [Input(Min = 0.001, Max = 0.5, Step = 0.001, Tooltip = "How far from the simple surface the detailed one is looked for, as a part of the mesh's diagonal. Raise it if places stay flat, lower it if it takes the wrong side of a gap.")] double cage_distance = 0.05, [Input(Tooltip = "Leaves out surfaces that look the other way, such as the back of a thin wall.")] bool ignore_backfaces = true) => MeshDetail.Normals(low_poly, high_poly, (int)resolution, cage_distance, ignore_backfaces, context.CancellationToken);
}

/// <summary>Bake Ambient Occlusion: the shade in a detailed mesh's crevices as a picture for a simple one.</summary>
[Node("BakeAmbientOcclusion", Category = "3d/texturing", DisplayName = "Bake Ambient Occlusion", OutputNames = ["occlusion"], Description = "Draws how open each place of a mesh is: white where all light arrives, dark in crevices. low_poly needs UVs. Connect the image to occlusion of Apply Texture to Mesh.")]
public sealed class BakeAmbientOcclusion
{
    public ImageBatch Execute([Input(Tooltip = "The simple mesh, with UVs.")] Mesh3D low_poly, [Input(Tooltip = "The detailed mesh it was made from.")] Mesh3D high_poly, NodeContext context, [Input(Min = 64, Max = 8192, Step = 64)] long resolution = 1024, [Input(Min = 4, Max = 1024, Step = 4, Tooltip = "Rays for each pixel. More is smoother and slower.")] long samples = 64,
        [Input(Min = 0.01, Max = 2, Step = 0.01, Tooltip = "How far a ray goes, as a part of the mesh's diagonal. Less: only what is close gives shade.")] double max_distance = 0.5, [Input(Min = 0, Max = 2, Step = 0.05, Tooltip = "Above 1 darker, below 1 lighter.")] double strength = 1.0, [Input(Min = 0.0001, Max = 0.2, Step = 0.0005, Tooltip = "How far above the surface the rays begin, as a part of the mesh's diagonal. Raise it if even places have dark spots.")] double bias = 0.01)
        => MeshDetail.Occlusion(low_poly, high_poly, (int)resolution, (int)samples, max_distance, strength, bias, context.CancellationToken);
}
