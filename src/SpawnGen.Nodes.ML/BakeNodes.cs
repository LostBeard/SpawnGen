using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>Bake Normal Map from Mesh: a detailed mesh's relief as a picture for a simple one.</summary>
[Node("BakeNormalMapFromMesh", Category = "3d/texturing", DisplayName = "Bake Normal Map from Mesh", OutputNames = ["normal_map"], Description = "Draws the fine relief of a detailed mesh for a simple one of the same shape, so that light falls on it as on the original. low_poly needs UVs. Connect the image to normal_map of Apply Texture to Mesh.")]
public sealed class BakeNormalMapFromMesh
{
    public async Task<ImageBatch> ExecuteAsync([Input(Tooltip = "The simple mesh, with UVs.")] Mesh3D low_poly, [Input(Tooltip = "The detailed mesh it was made from.")] Mesh3D high_poly, NodeContext context, IServiceProvider services, [Input(Min = 64, Max = 8192, Step = 64)] long resolution = 1024,
        [Input(Min = 0.001, Max = 0.5, Step = 0.001, Tooltip = "How far from the simple surface the detailed one is looked for, as a part of the mesh's diagonal. Raise it if places stay flat, lower it if it takes the wrong side of a gap.")] double cage_distance = 0.05, [Input(Tooltip = "Leaves out surfaces that look the other way, such as the back of a thin wall.")] bool ignore_backfaces = true) => await MeshDetail.NormalsAsync(new DeviceRays((await GpuHelpers.RuntimeAsync(services)).Accelerator), low_poly, high_poly, (int)resolution, cage_distance, ignore_backfaces, context.CancellationToken);
}

/// <summary>Bake Ambient Occlusion: the shade in a detailed mesh's crevices as a picture for a simple one.</summary>
[Node("BakeAmbientOcclusion", Category = "3d/texturing", DisplayName = "Bake Ambient Occlusion", OutputNames = ["occlusion"], Description = "Draws how open each place of a mesh is: white where all light arrives, dark in crevices. low_poly needs UVs. Connect the image to occlusion of Apply Texture to Mesh.")]
public sealed class BakeAmbientOcclusion
{
    public async Task<ImageBatch> ExecuteAsync([Input(Tooltip = "The simple mesh, with UVs.")] Mesh3D low_poly, [Input(Tooltip = "The detailed mesh it was made from.")] Mesh3D high_poly, NodeContext context, IServiceProvider services, [Input(Min = 64, Max = 8192, Step = 64)] long resolution = 1024, [Input(Min = 4, Max = 1024, Step = 4, Tooltip = "Rays for each pixel. More is smoother and slower.")] long samples = 64,
        [Input(Min = 0.01, Max = 2, Step = 0.01, Tooltip = "How far a ray goes, as a part of the mesh's diagonal. Less: only what is close gives shade.")] double max_distance = 0.5, [Input(Min = 0, Max = 2, Step = 0.05, Tooltip = "Above 1 darker, below 1 lighter.")] double strength = 1.0, [Input(Min = 0.0001, Max = 0.2, Step = 0.0005, Tooltip = "How far above the surface the rays begin, as a part of the mesh's diagonal. Raise it if even places have dark spots.")] double bias = 0.01)
        => await MeshDetail.OcclusionAsync(new DeviceRays((await GpuHelpers.RuntimeAsync(services)).Accelerator), low_poly, high_poly, (int)resolution, (int)samples, max_distance, strength, bias, context.CancellationToken);
}
