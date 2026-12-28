using SpawnDev.ILGPU.ML.Trellis2;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// Remesh Mesh (figures measured with ComfyUI bef11fc: tests/SpawnGen.Nodes.Tests/Fixtures/mesh3d/README.md): a new, even mesh of a shape that may be cracked, doubled or passed through by itself. Its mode udf: a skin a band outside of every
/// surface, from the distances to the old mesh on a grid (the library's narrow-band dual contouring, on the GPU). The grid is a cube of edge 1 about the origin. ComfyUI cuts off what lies outside of it; here a mesh that does not
/// fit is moved and shrunk for the work, and gets its place and size back.
/// </summary>
[Node("RemeshMesh", Category = "3d/mesh", DisplayName = "Remesh Mesh (Narrow-Band DC)", OutputNames = ["mesh"], Description =
    "Makes a new, even mesh of a shape, also of one with cracks, double walls or parts that pass through each other. Use Decimate Mesh after it for a certain number of triangles. Colors are kept; UVs and normals are not.")]
public sealed class RemeshMesh
{
    public static IReadOnlyList<DynamicOption> Modes() =>
    [
        new("udf", DynamicInput.Boolean("qef", false, "On: sharp edges for machines and buildings; round shapes can get jagged."), DynamicInput.Boolean("drop_inverted_components", false, "The skin has an inside, too: a second surface within the first, facing inward. On: it goes, and only the outside is left."),
            DynamicInput.Boolean("drop_enclosed_components", false, "Drops parts that lie wholly inside the largest one. Leave it off if they belong there.")),
        new("sdf", DynamicInput.Boolean("qef", true, "On: sharp edges stay sharp. Off: they are rounded a little."), DynamicInput.Boolean("manifold", false, "Kept from ComfyUI's workflows; not possible here yet, so leave it off.")),
        new("solid", DynamicInput.Float("fill", 20, 0, 1000, 1, "Kept from ComfyUI's workflows and not used here: band says how wide the openings are that are closed."), DynamicInput.Boolean("qef", false, "On: sharp edges for machines and buildings; round shapes can get jagged.")),
    ];

    public async Task<Mesh3D> ExecuteAsync(Mesh3D mesh, NodeContext context, IServiceProvider services,
        [Input(Min = 32, Max = 2048, Tooltip = "How fine the grid is, and so the new mesh: 256 gives about 100,000 triangles, 512 about a million.")] long resolution = 512,
        [DynamicCombo(nameof(Modes)), Input(Tooltip = "udf: a closed skin around the shape, whatever state it is in. sdf: the surface itself, for a clean and closed mesh. solid: one closed body without anything inside, for 3D printing.")] DynamicChoice? sign_mode = null,
        [Input(Min = 0.5, Max = 4, Step = 0.1, Tooltip = "In cells of the grid. udf: how far outside of the old surface the skin lies; cracks narrower than that close. solid: openings of up to about twice this width are closed.")] double band = 1,
        [Input(Min = 0, Max = 1, Step = 0.05, Tooltip = "Moves the new points toward the old surface: 0 leaves them on the skin, 1 puts them on it.")] double project_back = 0,
        [Input(Tooltip = "Joins pairs of points that have three edges each, a small fault of this way of meshing.")] bool fix_poles = false,
        [Input(Min = 0, Max = 20, Tooltip = "Rounds of smoothing. 2 or 3 take the steps of the grid away.")] long smooth_iters = 0,
        [Input(Min = 0, Max = 0.5, Step = 0.005, Tooltip = "Drops loose pieces with fewer triangles than this part of the largest piece's. 0: none.")] double drop_small_components = 0.01,
        [Input(Min = 0, Max = 100000000, Tooltip = "A mesh with more points than this is made coarser first, to save memory.")] long precluster_max_verts = 20000000)
    {
        if (mesh.FaceCount == 0) throw new ArgumentException("Remesh Mesh: the mesh has no faces.");
        if (band > MeshDistanceGrid.Reach - 1) throw new NotSupportedException($"Remesh Mesh: a band of up to {MeshDistanceGrid.Reach - 1:0} cells is possible here. For a skin further outside, choose a lower resolution.");      // the distances are exact that far
        if (sign_mode?.Get("manifold", false) == true) throw new NotSupportedException("Remesh Mesh: manifold is not possible here yet. Turn it off, or choose solid for a body that is closed for certain.");
        if (precluster_max_verts > 0 && mesh.VertexCount > precluster_max_verts) for (double cell = 1e-4; mesh.VertexCount > precluster_max_verts && cell < .1; cell *= 1.5) mesh = Meshes.Weld(mesh, cell, 0);
        var (fitted, center, shrink) = Fit(mesh, (int)resolution, band); var accelerator = (await GpuHelpers.RuntimeAsync(services)).Accelerator; context.Status("remeshing");
        using var made = sign_mode?.Key switch
        {
            "sdf" => await RemeshSigned.SurfaceAsync(accelerator, mesh with { Vertices = fitted }, (int)resolution, (float)band, sign_mode.Get("qef", true)),
            "solid" => await RemeshSigned.SolidAsync(accelerator, mesh with { Vertices = fitted }, (int)resolution, (float)band, sign_mode.Get("qef", false)),
            "udf" when sign_mode.Get("qef", false) => await RemeshSigned.SharpSkinAsync(accelerator, mesh with { Vertices = fitted }, (int)resolution, (float)band),
            _ => await NarrowBandRemesher.RemeshAsync(accelerator, fitted, mesh.Faces, (int)resolution, (float)band, sign_mode?.Get("drop_inverted_components", false) ?? false),
        };
        context.CancellationToken.ThrowIfCancellationRequested();
        var result = new Mesh3D(made.Positions, made.Faces); if (result.FaceCount == 0) throw new InvalidOperationException("Remesh Mesh: nothing is left of the mesh at this resolution.");
        result = MeshParts.Drop(result, drop_small_components, inward: sign_mode?.Get("drop_inverted_components", false) ?? false, enclosed: sign_mode?.Get("drop_enclosed_components", false) ?? false); if (fix_poles) result = MeshParts.JoinPoles(result); result = MeshParts.Smooth(result, (int)smooth_iters);
        if (project_back > 0 || mesh.Colors is not null)
        {
            var source = made.Source; var on = await source.ProjectAsync(Array.ConvertAll(result.Vertices, v => v * source.Scale + source.Offset)); for (int i = 0; i < on.Length; i++) on[i] = (on[i] - source.Offset) / source.Scale;
            if (mesh.Colors is not null) result = result with { Colors = MeshParts.ColorsAt(mesh with { Vertices = fitted }, on, .25f / resolution) };
            if (project_back > 0) result = result with { Vertices = [.. result.Vertices.Select((v, i) => v + (on[i] - v) * (float)project_back)] };
        }
        return result with { Vertices = [.. result.Vertices.Select((v, i) => v / shrink + center[i % 3])], Material = mesh.Material, Unlit = mesh.Unlit };
    }

    /// <summary>The mesh inside of the grid's cube with room for the skin, and how to get back: position = fitted / shrink + center. One that fits is not moved.</summary>
    internal static (float[] Vertices, float[] Center, float Shrink) Fit(Mesh3D mesh, int resolution, double band)
    {
        var (low, high) = Meshes.Bounds(mesh.Vertices); float limit = .5f; if (new[] { low.X, low.Y, low.Z }.Min() >= -limit && new[] { high.X, high.Y, high.Z }.Max() <= limit) return (mesh.Vertices, [0, 0, 0], 1);
        var middle = (low + high) / 2; var size = high - low; float[] center = [middle.X, middle.Y, middle.Z]; float shrink = .98f / Math.Max(size.X, Math.Max(size.Y, size.Z)); return ([.. mesh.Vertices.Select((v, i) => (v - center[i % 3]) * shrink)], center, shrink);
    }
}
