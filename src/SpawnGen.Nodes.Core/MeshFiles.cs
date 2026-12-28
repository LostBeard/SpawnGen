using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.Core;

/// <summary>
/// 3D files to a mesh and back, as ComfyUI's Get 3D Components and Create 3D File do it (measured: tests/SpawnGen.Nodes.Tests/Fixtures/mesh3d/README.md).
/// Formats: glTF 2.0 (Khronos), Wavefront OBJ, STL (text and binary).
/// </summary>
public static class MeshFiles
{
    /// <exception cref="InvalidDataException">The file is damaged</exception>
    /// <exception cref="NotSupportedException">A format, or a part of one, that is not read here</exception>
    public static Mesh3D Read(byte[] file, string extension)
    {
        try { return ReadAny(file, extension); }
        // a number, a name or a reference in the file that cannot be: what exactly it runs into depends on where the damage is
        catch (Exception e) when (e is IndexOutOfRangeException or ArgumentException or NullReferenceException or InvalidOperationException or FormatException or OverflowException or InvalidCastException)
        {
            throw new InvalidDataException($"The 3D file is damaged, or not a .{extension.TrimStart('.')} file.", e);
        }
    }

    static Mesh3D ReadAny(byte[] file, string extension) => extension.TrimStart('.').ToLowerInvariant() switch
    {
        "glb" or "gltf" => ReadGltf(file),
        "obj" => ReadObj(file),
        "stl" => ReadStl(file),
        var other => throw new NotSupportedException($"A .{other} file cannot be taken apart here. GLB, GLTF, OBJ and STL can: please convert it to GLB first."),
    };

    // ---------------------------------------------------------------- glTF

    /// <summary>One part of the scene (a primitive of a node), in the scene's coordinates.</summary>
    sealed record Part(float[] Positions, int[] Faces, float[]? Uvs, float[]? Normals, float[]? Colors, int ColorSize, int? Material);

    static Mesh3D ReadGltf(byte[] file)
    {
        JsonNode? root; ReadOnlyMemory<byte> binary = default;
        if (file.AsSpan().StartsWith("glTF"u8))
        {
            JsonNode? json = null;
            for (int at = 12; at + 8 <= file.Length;)
            {
                long length = BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(at)); uint type = BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(at + 4));
                if (at + 8 + length > file.Length) throw new InvalidDataException("The .glb file is cut off.");
                if (type == 0x4E4F534A) json = Parse(file.AsSpan(at + 8, (int)length)); else if (type == 0x004E4942 && binary.IsEmpty) binary = file.AsMemory(at + 8, (int)length);
                at += 8 + (int)length;
            }
            root = json;
        }
        else root = Parse(file);
        if (root is not JsonObject gltf) throw new InvalidDataException("This is no glTF file.");
        foreach (var needed in gltf["extensionsRequired"] as JsonArray ?? [])
            if ((string?)needed is { } name && name is not ("KHR_mesh_quantization" or "KHR_texture_transform" or "KHR_materials_unlit" or "EXT_texture_webp"))
                throw new NotSupportedException($"The 3D file needs {name}, which SpawnGen cannot read. Please save it without that compression or extension.");

        var buffers = (gltf["buffers"] as JsonArray ?? []).Select((b, i) => (string?)b?["uri"] is { } uri ? DataUri(uri) : i == 0 ? binary : throw new InvalidDataException("The glTF file has a buffer without data.")).ToArray();
        var parts = new List<Part>();
        var nodes = gltf["nodes"] as JsonArray ?? [];
        // from a stack, as ComfyUI: the last root and the last child come first
        var open = new Stack<(int Node, Matrix4x4 Parent, int Depth)>();
        var scene = (gltf["scenes"] as JsonArray)?[(int?)gltf["scene"] ?? 0];
        var children = nodes.SelectMany(n => (n?["children"] as JsonArray ?? []).Select(c => (int)c!)).ToHashSet();
        foreach (var r in scene?["nodes"] is JsonArray given ? given.Select(n => (int)n!) : Enumerable.Range(0, nodes.Count).Where(n => !children.Contains(n))) open.Push((r, Matrix4x4.Identity, 0));
        while (open.TryPop(out var next))
        {
            if (next.Depth > nodes.Count) throw new InvalidDataException("The glTF file's nodes go round in a circle.");
            var node = nodes[next.Node]!; var world = Local(node) * next.Parent;
            if ((int?)node["mesh"] is { } mesh)
                foreach (var primitive in gltf["meshes"]![mesh]!["primitives"] as JsonArray ?? [])
                    if (ReadPrimitive(gltf, buffers, primitive!, world) is { } part) parts.Add(part);
            foreach (var child in node["children"] as JsonArray ?? []) open.Push(((int)child!, world, next.Depth + 1));
        }
        if (parts.Count == 0) throw new InvalidDataException("The 3D file has no triangles.");
        var all = Join(parts);
        return parts[0].Material is { } material ? WithMaterial(all, gltf, buffers, gltf["materials"]![material]!) : all;
    }

    static JsonNode? Parse(ReadOnlySpan<byte> json)
    {
        try { return JsonNode.Parse(json.TrimStart(Encoding.UTF8.Preamble)); }
        catch (JsonException e) { throw new InvalidDataException("This is no glTF file: " + e.Message); }
    }

    static byte[] DataUri(string uri) => uri.StartsWith("data:", StringComparison.Ordinal) && uri.IndexOf(";base64,", StringComparison.Ordinal) is > 0 and var at
        ? Convert.FromBase64String(uri[(at + 8)..]) : throw new NotSupportedException($"The glTF file keeps its data in another file ({(uri.Length > 60 ? uri[..60] : uri)}). Please save it as one .glb file.");

    static Matrix4x4 Local(JsonNode node)
    {
        float[]? V(string name) => (node[name] as JsonArray)?.Select(v => (float)v!).ToArray();
        // glTF stores columns, and System.Numerics multiplies row vectors: the 16 numbers in their order are its rows
        if (V("matrix") is { Length: 16 } m) return new Matrix4x4(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]);
        var result = Matrix4x4.Identity;
        if (V("scale") is { Length: 3 } s) result *= Matrix4x4.CreateScale(s[0], s[1], s[2]);
        if (V("rotation") is { Length: 4 } r) result *= Matrix4x4.CreateFromQuaternion(new Quaternion(r[0], r[1], r[2], r[3]));
        if (V("translation") is { Length: 3 } t) result *= Matrix4x4.CreateTranslation(t[0], t[1], t[2]);
        return result;
    }

    static Part? ReadPrimitive(JsonObject gltf, ReadOnlyMemory<byte>[] buffers, JsonNode primitive, Matrix4x4 world)
    {
        int mode = (int?)primitive["mode"] ?? 4; var attributes = primitive["attributes"]!;
        if (mode is < 4 or > 6 || (int?)attributes["POSITION"] is not { } position) return null;      // points and lines
        float[] Values(string name, out int size) { size = 0; return (int?)attributes[name] is { } a ? Accessor(gltf, buffers, a, out size) : []; }
        var points = Accessor(gltf, buffers, position, out _); int count = points.Length / 3;
        if (!world.IsIdentity) for (int i = 0; i < count; i++) Put(points, i, Vector3.Transform(At(points, i), world));      // else the numbers stay as they are in the file
        var order = (int?)primitive["indices"] is { } indices ? Array.ConvertAll(Accessor(gltf, buffers, indices, out _, asDouble: true), v => (int)v) : Enumerable.Range(0, count).ToArray();
        var faces = mode switch
        {
            4 => order[..(order.Length / 3 * 3)],
            5 => [.. Enumerable.Range(0, Math.Max(0, order.Length - 2)).SelectMany(i => i % 2 == 0 ? new[] { order[i], order[i + 1], order[i + 2] } : [order[i + 2], order[i + 1], order[i]])],
            _ => (int[])[.. Enumerable.Range(1, Math.Max(0, order.Length - 2)).SelectMany(i => new[] { order[0], order[i], order[i + 1] })],
        };
        if (faces.Any(f => f < 0 || f >= count)) throw new InvalidDataException("The 3D file has a face with a point that is not there.");
        if (world.GetDeterminant() < 0) for (int i = 0; i < faces.Length; i += 3) (faces[i], faces[i + 2]) = (faces[i + 2], faces[i]);
        var normals = Values("NORMAL", out _); var uvs = Values("TEXCOORD_0", out _); var colors = Values("COLOR_0", out int colorSize);
        if (normals.Length > 0 && !world.IsIdentity)
        {
            var turn = Matrix4x4.Invert(world, out var inverse) ? Matrix4x4.Transpose(inverse) : world;
            for (int i = 0; i < count; i++) Put(normals, i, Unit(Vector3.TransformNormal(At(normals, i), turn)));
        }
        return new Part(points, faces, uvs.Length == count * 2 ? uvs : null, normals.Length == count * 3 ? normals : null, colorSize is 3 or 4 && colors.Length == count * colorSize ? colors : null, colorSize, (int?)primitive["material"]);
    }

    static float[] Accessor(JsonObject gltf, ReadOnlyMemory<byte>[] buffers, int index, out int size) => Array.ConvertAll(Accessor(gltf, buffers, index, out size, asDouble: true), v => (float)v);

    static double[] Accessor(JsonObject gltf, ReadOnlyMemory<byte>[] buffers, int index, out int size, bool asDouble)
    {
        var a = gltf["accessors"]![index]!; int count = (int)a["count"]!, kind = (int)a["componentType"]!; bool normalized = (bool?)a["normalized"] ?? false;
        size = (string?)a["type"] switch { "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, var t => throw new InvalidDataException($"The glTF file has data of the kind {t} where none is expected.") };
        if (a["sparse"] is not null) throw new NotSupportedException("The 3D file has sparse data, which SpawnGen cannot read.");
        int width = kind switch { 5120 or 5121 => 1, 5122 or 5123 => 2, 5125 or 5126 => 4, _ => throw new InvalidDataException($"The glTF file has numbers of the unknown kind {kind}.") };
        if ((int?)a["bufferView"] is not { } viewIndex) return new double[checked(Math.Min(count, 50_000_000) * size)];      // the specification: zeros
        var view = gltf["bufferViews"]![viewIndex]!; var data = buffers[(int?)view["buffer"] ?? 0].Span; long start = ((long?)view["byteOffset"] ?? 0) + ((long?)a["byteOffset"] ?? 0), step = (long?)view["byteStride"] ?? width * size;
        if (count > 0 && (start < 0 || start + step * (count - 1) + width * size > data.Length)) throw new InvalidDataException("The 3D file is cut off, or points outside of its data.");
        if (count < 0 || step < 0) throw new InvalidDataException("The 3D file has a negative length.");
        var result = new double[checked(count * size)];
        for (int i = 0; i < count; i++)
            for (int k = 0; k < size; k++)
            {
                var b = data[(int)(start + i * step + k * width)..];
                result[i * size + k] = kind switch
                {
                    5120 => normalized ? Math.Max((sbyte)b[0] / 127.0, -1) : (sbyte)b[0],
                    5121 => normalized ? b[0] / 255.0 : b[0],
                    5122 => BinaryPrimitives.ReadInt16LittleEndian(b) is var s && normalized ? Math.Max(s / 32767.0, -1) : BinaryPrimitives.ReadInt16LittleEndian(b),
                    5123 => normalized ? BinaryPrimitives.ReadUInt16LittleEndian(b) / 65535.0 : BinaryPrimitives.ReadUInt16LittleEndian(b),
                    5125 => BinaryPrimitives.ReadUInt32LittleEndian(b),
                    _ => BinaryPrimitives.ReadSingleLittleEndian(b),
                };
            }
        return result;
    }

    static Mesh3D Join(List<Part> parts)
    {
        var joined = Meshes.Join([.. parts.Select(p => new Mesh3D(p.Positions, p.Faces) { Uvs = p.Uvs, Colors = p.Colors })]);
        return parts.All(p => p.Normals is not null) ? joined with { Normals = [.. parts.SelectMany(p => p.Normals!)] } : joined;
    }

    static Mesh3D WithMaterial(Mesh3D mesh, JsonObject gltf, ReadOnlyMemory<byte>[] buffers, JsonNode material)
    {
        var pbr = material["pbrMetallicRoughness"]; float[]? Numbers(JsonNode? n) => (n as JsonArray)?.Select(v => (float)v!).ToArray();
        MeshTexture? Texture(JsonNode? info)
        {
            if ((int?)info?["index"] is not { } index) return null;
            var texture = gltf["textures"]![index]!; if (((int?)texture["extensions"]?["EXT_texture_webp"]?["source"] ?? (int?)texture["source"]) is not { } source) return null;
            var image = gltf["images"]![source]!; byte[] file;
            if ((string?)image["uri"] is { } uri) file = DataUri(uri);
            else { var view = gltf["bufferViews"]![(int)image["bufferView"]!]!; file = buffers[(int?)view["buffer"] ?? 0].Slice((int?)view["byteOffset"] ?? 0, (int)view["byteLength"]!).ToArray(); }
            var (width, height) = PictureSize(file); return new MeshTexture(file, width, height);
        }
        return mesh with
        {
            BaseColor = Texture(pbr?["baseColorTexture"]), MetallicRoughness = Texture(pbr?["metallicRoughnessTexture"]), NormalMap = Texture(material["normalTexture"]), Emissive = Texture(material["emissiveTexture"]),
            OcclusionInRoughness = (int?)material["occlusionTexture"]?["index"] is { } shared && shared == (int?)pbr?["metallicRoughnessTexture"]?["index"],
            Unlit = material["extensions"]?["KHR_materials_unlit"] is not null,
            Material = new MeshMaterial(Numbers(pbr?["baseColorFactor"]) ?? [1, 1, 1, 1], (float?)pbr?["metallicFactor"] ?? 1, (float?)pbr?["roughnessFactor"] ?? 1, (bool?)material["doubleSided"] ?? false, Numbers(material["emissiveFactor"])),
        };
    }

    /// <summary>Width and height from a PNG's IHDR or a JPEG's frame header; (0, 0) for another kind, which <see cref="Get3DComponents"/> turns into a PNG.</summary>
    internal static (int Width, int Height) PictureSize(ReadOnlySpan<byte> file)
    {
        if (file.Length >= 24 && file[..4].SequenceEqual((ReadOnlySpan<byte>)[0x89, 0x50, 0x4E, 0x47])) return (BinaryPrimitives.ReadInt32BigEndian(file[16..]), BinaryPrimitives.ReadInt32BigEndian(file[20..]));
        if (file is not [0xFF, 0xD8, ..]) return default;
        for (int at = 2; at + 9 < file.Length;)
        {
            if (file[at] != 0xFF) { at++; continue; }
            byte marker = file[at + 1];
            if (marker is >= 0xC0 and <= 0xCF and not (0xC4 or 0xC8 or 0xCC)) return (BinaryPrimitives.ReadUInt16BigEndian(file[(at + 7)..]), BinaryPrimitives.ReadUInt16BigEndian(file[(at + 5)..]));
            at += marker is 0xFF ? 1 : marker is 0x01 or (>= 0xD0 and <= 0xD9) ? 2 : 2 + BinaryPrimitives.ReadUInt16BigEndian(file[(at + 2)..]);
        }
        return default;
    }

    /// <summary>The mesh as a .glb, laid out as ComfyUI's. <paramref name="extras"/> (prompt, workflow) goes into the asset, as ComfyUI's Save 3D Model does.</summary>
    public static byte[] WriteGlb(Mesh3D mesh, IReadOnlyDictionary<string, string>? extras = null)
    {
        var binary = new MemoryStream(); JsonArray views = [], accessors = [], images = [], textures = [];
        int View(ReadOnlySpan<byte> data, int? target)
        {
            while (binary.Length % 4 != 0) binary.WriteByte(0);
            var view = new JsonObject { ["buffer"] = 0, ["byteOffset"] = binary.Length, ["byteLength"] = data.Length }; if (target is { } t) view["target"] = t;
            binary.Write(data); views.Add((JsonNode)view); return views.Count - 1;
        }
        int Add(ReadOnlySpan<byte> data, int kind, int count, string type, int target, Action<JsonObject>? more = null)
        {
            var accessor = new JsonObject { ["bufferView"] = View(data, target), ["byteOffset"] = 0, ["componentType"] = kind, ["count"] = count, ["type"] = type }; more?.Invoke(accessor);
            accessors.Add((JsonNode)accessor); return accessors.Count - 1;
        }
        int count = mesh.VertexCount; var attributes = new JsonObject(); static ReadOnlySpan<byte> Raw(float[] v) => MemoryMarshal.AsBytes(v.AsSpan());
        attributes["POSITION"] = Add(Raw(mesh.Vertices), 5126, count, "VEC3", 34962, a =>
        {
            var (low, high) = Meshes.Bounds(mesh.Vertices); a["max"] = new JsonArray(high.X, high.Y, high.Z); a["min"] = new JsonArray(low.X, low.Y, low.Z);
        });
        int indices = Add(MemoryMarshal.AsBytes(mesh.Faces.AsSpan()), 5125, mesh.Faces.Length, "SCALAR", 34963);
        if (mesh.Uvs is { } uvs) attributes["TEXCOORD_0"] = Add(Raw(uvs), 5126, count, "VEC2", 34962);
        if (mesh.Colors is { } colors) attributes["COLOR_0"] = Add(Raw(colors), 5126, count, mesh.ColorSize == 4 ? "VEC4" : "VEC3", 34962);
        if (mesh.Normals is { } normals) attributes["NORMAL"] = Add(Raw(normals), 5126, count, "VEC3", 34962);
        if (mesh.Tangents is { } tangents && mesh.NormalMap is not null && tangents.Length == count * 4) attributes["TANGENT"] = Add(Raw(tangents), 5126, count, "VEC4", 34962);
        JsonObject? Texture(MeshTexture? texture)
        {
            if (texture is null) return null;
            images.Add((JsonNode)new JsonObject { ["bufferView"] = View(texture.File, null), ["mimeType"] = texture.MimeType }); textures.Add((JsonNode)new JsonObject { ["source"] = images.Count - 1, ["sampler"] = 0 });
            return new JsonObject { ["index"] = textures.Count - 1, ["texCoord"] = 0 };
        }
        var from = mesh.Material ?? new MeshMaterial([1, 1, 1, 1], mesh.MetallicRoughness is null ? 0 : 1, 1, true);      // a metal picture is multiplied by the factor
        var pbr = new JsonObject { ["metallicFactor"] = from.Metallic, ["roughnessFactor"] = from.Roughness, ["baseColorFactor"] = new JsonArray([.. from.BaseColor.Select(v => (JsonNode)v)]) };
        if (Texture(mesh.BaseColor) is { } baseColor) pbr["baseColorTexture"] = baseColor;
        if (Texture(mesh.MetallicRoughness) is { } roughness) pbr["metallicRoughnessTexture"] = roughness;
        var material = new JsonObject { ["pbrMetallicRoughness"] = pbr, ["doubleSided"] = from.DoubleSided };
        if (mesh.OcclusionInRoughness && pbr["metallicRoughnessTexture"] is { } both) material["occlusionTexture"] = new JsonObject { ["index"] = (int)both["index"]!, ["texCoord"] = 0, ["strength"] = 1.0 };
        if (Texture(mesh.NormalMap) is { } normalMap) { normalMap["scale"] = 1.0; material["normalTexture"] = normalMap; }
        if (from.Emissive is { } emissive) material["emissiveFactor"] = new JsonArray([.. emissive.Select(v => (JsonNode)v)]);
        if (Texture(mesh.Emissive) is { } emissiveMap) { material["emissiveTexture"] = emissiveMap; if (from.Emissive is null) material["emissiveFactor"] = new JsonArray(1, 1, 1); }      // the default is black
        if (mesh.Unlit) material["extensions"] = new JsonObject { ["KHR_materials_unlit"] = new JsonObject() };
        while (binary.Length % 4 != 0) binary.WriteByte(0);
        var asset = new JsonObject { ["version"] = "2.0", ["generator"] = "SpawnGen" };
        if (extras is { Count: > 0 }) { var e = new JsonObject(); foreach (var (key, value) in extras) e[key] = value; asset["extras"] = e; }
        var gltf = new JsonObject
        {
            ["asset"] = asset, ["buffers"] = new JsonArray(new JsonObject { ["byteLength"] = binary.Length }), ["bufferViews"] = views, ["accessors"] = accessors,
            ["meshes"] = new JsonArray(new JsonObject { ["primitives"] = new JsonArray(new JsonObject { ["attributes"] = attributes, ["indices"] = indices, ["mode"] = 4, ["material"] = 0 }) }),
            ["nodes"] = new JsonArray(new JsonObject { ["mesh"] = 0 }), ["scenes"] = new JsonArray(new JsonObject { ["nodes"] = new JsonArray(0) }), ["scene"] = 0,
        };
        if (images.Count > 0) { gltf["images"] = images; gltf["samplers"] = new JsonArray(new JsonObject { ["magFilter"] = 9729, ["minFilter"] = 9729, ["wrapS"] = 33071, ["wrapT"] = 33071 }); gltf["textures"] = textures; }
        gltf["materials"] = new JsonArray(material); if (mesh.Unlit) gltf["extensionsUsed"] = new JsonArray("KHR_materials_unlit");
        var json = Encoding.UTF8.GetBytes(gltf.ToJsonString()); int padded = (json.Length + 3) / 4 * 4, body = (int)binary.Length;
        var file = new byte[28 + padded + body]; var o = file.AsSpan(); "glTF"u8.CopyTo(o); BinaryPrimitives.WriteInt32LittleEndian(o[4..], 2); BinaryPrimitives.WriteInt32LittleEndian(o[8..], file.Length);
        BinaryPrimitives.WriteInt32LittleEndian(o[12..], padded); BinaryPrimitives.WriteUInt32LittleEndian(o[16..], 0x4E4F534A); json.CopyTo(o[20..]); o.Slice(20 + json.Length, padded - json.Length).Fill((byte)' ');
        BinaryPrimitives.WriteInt32LittleEndian(o[(20 + padded)..], body); BinaryPrimitives.WriteUInt32LittleEndian(o[(24 + padded)..], 0x004E4942); binary.GetBuffer().AsSpan(0, body).CopyTo(o[(28 + padded)..]);
        return file;
    }

    // ---------------------------------------------------------------- OBJ and STL

    static Mesh3D ReadObj(byte[] file)
    {
        List<float[]> v = [], c = [], vt = [], vn = []; var seen = new Dictionary<(int, int, int), int>(); List<(int V, int T, int N)> corners = []; List<int> faces = [];
        using var reader = new StringReader(Encoding.UTF8.GetString(file)); string? pending = null;
        while (reader.ReadLine() is { } line)
        {
            line = pending + line; pending = null; if (line.EndsWith('\\')) { pending = line[..^1] + " "; continue; }
            var words = line.Split((char[])[' ', '\t'], StringSplitOptions.RemoveEmptyEntries); if (words.Length < 2) continue;
            float[] Numbers(int from, int count) => [.. words.Skip(from).Take(count).Select(w => float.Parse(w, NumberStyles.Float, CultureInfo.InvariantCulture))];
            if (words[0] == "v") { v.Add(Numbers(1, 3)); c.Add(words.Length >= 7 ? Numbers(4, 3) : []); }
            else if (words[0] == "vt") vt.Add(Numbers(1, 2));
            else if (words[0] == "vn") vn.Add(Numbers(1, 3));
            else if (words[0] == "f")
            {
                var face = words.Skip(1).Select(word =>
                {
                    var p = word.Split('/'); int Index(int k, int count) => p.Length > k && p[k].Length > 0 && int.Parse(p[k], CultureInfo.InvariantCulture) is var i ? i < 0 ? count + i : i - 1 : -1;
                    var key = (Index(0, v.Count), Index(1, vt.Count), Index(2, vn.Count));
                    if (key.Item1 < 0 || key.Item1 >= v.Count || key.Item2 >= vt.Count || key.Item3 >= vn.Count) throw new InvalidDataException($"The OBJ file has a face with a point that is not there: {line.Trim()}");
                    if (!seen.TryGetValue(key, out int number)) { seen[key] = number = corners.Count; corners.Add(key); }
                    return number;
                }).ToArray();
                for (int i = 1; i + 1 < face.Length; i++) faces.AddRange([face[0], face[i], face[i + 1]]);
            }
        }
        if (faces.Count == 0) throw new InvalidDataException("The OBJ file has no faces.");
        return new Mesh3D([.. corners.SelectMany(k => v[k.V])], [.. faces])
        {
            Uvs = corners.Any(k => k.T >= 0) ? [.. corners.SelectMany(k => k.T < 0 ? [0f, 0f] : new[] { vt[k.T][0], 1 - vt[k.T][1] })] : null,
            Normals = corners.All(k => k.N >= 0) ? [.. corners.SelectMany(k => vn[k.N])] : null,
            Colors = c.Any(k => k.Length > 0) ? [.. corners.SelectMany(k => c[k.V].Length > 0 ? c[k.V] : [1f, 1f, 1f])] : null,
        };
    }

    static Mesh3D ReadStl(byte[] file)
    {
        List<float> vertices = [], normals = [];
        // a binary file may begin with "solid" as well: its length tells
        long triangles = file.Length >= 84 ? BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(80)) : -1;
        if (triangles >= 0 && file.Length >= 84 + triangles * 50 && (file.Length == 84 + triangles * 50 || !file.AsSpan().StartsWith("solid"u8)))
            for (int t = 0; t < triangles; t++)
                for (int k = 0; k < 12; k++)
                {
                    float value = BinaryPrimitives.ReadSingleLittleEndian(file.AsSpan(84 + t * 50 + k * 4)); if (k >= 3) { vertices.Add(value); continue; }
                    normals.Add(value); if (k == 2) { normals.AddRange(normals.TakeLast(3).ToArray()); normals.AddRange(normals.TakeLast(3).ToArray()); }
                }
        else
        {
            float[] facet = [0, 0, 0];
            foreach (var line in Encoding.UTF8.GetString(file).Split('\n'))
            {
                var words = line.Split((char[])[' ', '\t', '\r'], StringSplitOptions.RemoveEmptyEntries); float[] Last() => [.. words.TakeLast(3).Select(w => float.Parse(w, NumberStyles.Float, CultureInfo.InvariantCulture))];
                if (words is ["facet", "normal", _, _, _]) facet = Last(); else if (words is ["vertex", _, _, _]) { vertices.AddRange(Last()); normals.AddRange(facet); }
            }
        }
        if (vertices.Count == 0 || vertices.Count % 9 != 0) throw new InvalidDataException("The STL file has no whole triangles.");
        return new Mesh3D([.. vertices], [.. Enumerable.Range(0, vertices.Count / 3)]) { Normals = [.. normals] };
    }

    internal static Vector3 At(float[] v, int i) => new(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]);
    internal static void Put(float[] v, int i, Vector3 p) => (v[i * 3], v[i * 3 + 1], v[i * 3 + 2]) = (p.X, p.Y, p.Z);
    internal static Vector3 Unit(Vector3 v) => v.Length() is > 1e-20f and var length ? v / length : v;
}
