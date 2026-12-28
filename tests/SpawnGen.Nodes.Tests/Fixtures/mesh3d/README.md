# ComfyUI's mesh nodes, measured (2026-12-27, ComfyUI bef11fc on the processor)

Black-box: small files made by `make.py` / `make2.py` (in `in/`), run through the nodes by `ops.py` / `ops2.py`, every tensor of the resulting MESH dumped (`out/<case>.<attribute>.bin`,
shapes in the .json). `fit.py` checks the explanations below against the numbers. ComfyUI's source was not read.

- **MESH**: vertices [1, n, 3], faces [1, m, 3] (int64), and if there: uvs, normals, vertex_colors (3 or 4 values), texture, metallic_roughness, normal_map, emissive, material (factors), unlit.
- **Get 3D Components**: the whole scene as one mesh in world coordinates. Nodes are taken from a stack: of the children (and of the scene's roots) the LAST comes first, a node before its children.
  A node that mirrors (negative determinant) turns its triangles round: (a, b, c) -> (c, b, a). Strips: every second triangle as (i+2, i+1, i); fans; lines and points are left out.
  UVs: 0 where a part has none. Colours: 1 where a part has none; 4 values stay 4. Normals: only if EVERY part has them. Material and textures: those of the first part taken. The occlusion texture is lost
  if it is a texture of its own. OBJ: one vertex per different v/vt/vn, v of the UV turned over (1 - v), polygons as a fan. STL: not welded, the facet's normal at its three points.
- **Create 3D File**: views in the order positions, indices (32 bit), UVs, normals or colours, pictures (PNG); generator "ComfyUI"; without a material: metallic 0, roughness 1, double sided. See the three .glb in `out/`.
- **Get Mesh Info**: `out/*.json`, "info".
- **Rotate Mesh**: euler X, then Y, then Z about the world axes, round the origin; normals turn along. A quaternion of length 0 is an error ("RotateMesh: quaternion has zero magnitude").
- **Merge Meshes**: vertices and faces one after another; UVs and colours filled as above (4 values if one has 4); normals and material are always lost; the base colour texture of the first that has one stays, the other maps go.
- **Weld Vertices**: grid = round((v - min) / eps), eps = epsilon_rel x the box's diagonal, or epsilon_abs if above 0; the groups in the order of (x, y, z) on the grid; position and colour are the means; UVs and normals go,
  textures and material stay. Faces that collapse stay. eps 0: nothing happens.
- **Smooth Mesh Normals**: 180 degrees: the sum of the cross products (so by area) over all faces at one place, points within 1e-5 of the diagonal counted as one place; a point without a face gets (0, 0, 0). Below 180: no such joining;
  faces at a vertex belong together if they are connected over edges that exactly TWO faces share and that bend by no more than the angle; one vertex per group, numbered as the faces' corners meet them, unused vertices go.
