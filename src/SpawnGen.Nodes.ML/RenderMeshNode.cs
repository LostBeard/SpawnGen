using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.ML;

/// <summary>Render Mesh: a mesh as a picture from a camera.</summary>
[Node("RenderMesh", Category = "3d/mesh", DisplayName = "Render Mesh", OutputNames = ["image", "mask"], Description = "Draws a mesh from a camera: with its picture or colors, as clay, or as normals or depth, for example to steer a picture model with it. Without a camera it is seen from the front.")]
public sealed class RenderMesh
{
    public async Task<(ImageBatch, MaskBatch)> ExecuteAsync(Mesh3D mesh, NodeContext context, IServiceProvider services, [Input(Options = ["auto", "texture", "vertex colors", "solid", "normal", "depth"], Tooltip = "auto: its picture if it has one, else the colors at its points, else clay.")] string mode = "auto", [Input(Min = 64, Max = 4096, Step = 8)] long width = 1024, [Input(Min = 64, Max = 4096, Step = 8)] long height = 1024,
        [Input(Color = true)] string background = "#000000", [Input(Type = "LOAD3D_MODEL_INFO", Tooltip = "How a 3D viewer placed the model. Connect it together with camera_info.")] object? model_3d_info = null, [Input(Type = "LOAD3D_CAMERA", Tooltip = "The camera of a 3D viewer or of Create Camera Info. Without one: from the front.")] object? camera_info = null)
    {
        var card = new DeviceRays((await GpuHelpers.RuntimeAsync(services)).Accelerator); return await MeshRender.DrawAsync(card, Camera3D.Place(mesh, model_3d_info), mode, (int)width, (int)height, PadImageNode.ParseColor(background), Camera3D.From(camera_info), context.CancellationToken);
    }
}
