using SpawnDev.ILGPU.ML.Trellis2;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>Unwrap Mesh UVs: the surface cut into pieces and laid flat beside each other (the library's atlas, which its TRELLIS.2 uses). ComfyUI's two ways of cutting are accepted, and both do the same here.</summary>
[Node("UnwrapMesh", Category = "3d/texturing", DisplayName = "Unwrap Mesh UVs", OutputNames = ["mesh"], Description = "Cuts the surface of a mesh into pieces and lays them flat, so that a picture can be put on it. Use it after Remesh and Decimate, before baking.")]
public sealed class UnwrapMesh
{
    public Mesh3D Execute(Mesh3D mesh, [Input(Options = ["pec", "adaptive"], Tooltip = "Kept from ComfyUI's workflows: both do the same here.")] string segmenter = "pec", [Input(Min = 0, Max = 8192, Step = 256, Tooltip = "The size of the picture the layout is made for. 0: 1024.")] long resolution = 1024,
        [Input(Min = 0, Max = 16, Tooltip = "Empty pixels between the pieces. 0: as many as there is room for.")] long padding = 1, [Input(Min = 0, Max = 1, Step = 0.0001, Tooltip = "Points nearer than this part of the mesh's size are made one first. 0: only those at the same place.")] double weld_distance = 0)
    {
        if (mesh.FaceCount == 0) throw new ArgumentException("Unwrap Mesh UVs: the mesh has no faces."); var welded = Meshes.Weld(mesh, weld_distance > 0 ? weld_distance : 1e-6, 0); var made = UvAtlas.Unwrap(welded.Vertices, welded.Faces, new UvAtlas.Options { Resolution = resolution > 0 ? (int)resolution : 1024, PaddingTexels = (int)padding });
        var uvs = (float[])made.Uvs.Clone(); for (int i = 1; i < uvs.Length; i += 2) uvs[i] = 1 - uvs[i];      // glTF counts V from the top
        float[]? Take(float[]? values, int size) { if (values is null) return null; var to = new float[made.SourceVertex.Length * size]; for (int v = 0; v < made.SourceVertex.Length; v++) values.AsSpan(made.SourceVertex[v] * size, size).CopyTo(to.AsSpan(v * size)); return to; }
        return new Mesh3D(made.Positions, made.Faces) { Uvs = uvs, Colors = Take(welded.Colors, welded.ColorSize), Material = mesh.Material, Unlit = mesh.Unlit };
    }
}
