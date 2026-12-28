using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Nodes;

namespace SpawnGen.Engine.Types;

/// <summary>A picture of a mesh as its file (PNG or JPEG), so that a texture that nothing changes is not decoded and coded again.</summary>
public sealed record MeshTexture(byte[] File, int Width, int Height)
{
    public string MimeType => File is [0xFF, 0xD8, ..] ? "image/jpeg" : "image/png";
}

/// <summary>The material's factors (glTF's names and defaults).</summary>
public sealed record MeshMaterial(float[] BaseColor, float Metallic, float Roughness, bool DoubleSided, float[]? Emissive = null);

/// <summary>
/// ComfyUI's MESH: triangles in one coordinate system. Positions, normals (3 values a vertex), UVs (2) and colours (<see cref="ColorSize"/>: 3 or 4) by vertex,
/// three vertex numbers a face. A value is never changed after it was made: a node returns a new one, which may share arrays with the old.
/// </summary>
[Socket("MESH")]
public sealed record Mesh3D(float[] Vertices, int[] Faces) : IPlainData
{
    public float[]? Uvs { get; init; }
    public float[]? Normals { get; init; }
    public float[]? Colors { get; init; }
    public MeshTexture? BaseColor { get; init; }
    public MeshTexture? MetallicRoughness { get; init; }
    public MeshTexture? NormalMap { get; init; }
    public MeshTexture? Emissive { get; init; }
    public MeshMaterial? Material { get; init; }
    public bool Unlit { get; init; }
    /// <summary>The metal-rough picture's red channel is the occlusion.</summary>
    public bool OcclusionInRoughness { get; init; }
    /// <summary>By vertex, for a normal map: where U grows (3 values) and the side of V (1 or -1).</summary>
    public float[]? Tangents { get; init; }

    public int VertexCount => Vertices.Length / 3;
    public int FaceCount => Faces.Length / 3;
    public int ColorSize => Colors is null || VertexCount == 0 ? 0 : Colors.Length / VertexCount;
}
