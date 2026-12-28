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
  textures and material stay. Faces that collapse stay. eps 0: nothing happens. If no two points fall together, the points keep their order (`w2.py`); UVs and normals go all the same.
- **Smooth Mesh Normals**: 180 degrees: the sum of the cross products (so by area) over all faces at one place, points within 1e-5 of the diagonal counted as one place; a point without a face gets (0, 0, 0). Below 180: no such joining;
  faces at a vertex belong together if they are connected over edges that exactly TWO faces share and that bend by no more than the angle; one vertex per group, numbered as the faces' corners meet them, unused vertices go.
- **Fill Holes** (`fill.py`, `ring.py`): welds first as Weld Vertices does (weld_epsilon_rel; 0: not), so UVs and normals go. A border edge belongs to one face. The border falls into connected pieces; a piece is a hole if each of its
  points has exactly two border edges, with at most max_vertices points and a length of at most max_perimeter (0: nothing is filled). The rest stays open, also two holes that touch in a point; with fill_chains these are filled too, as one piece.
  Up to 8 points: triangles from the point with the lowest number. From 9: from a new point, the mean of the piece's points and colours. The new triangles come last, in the order of the faces' first, then second, then third edges,
  each (b, a, apex) for a face's edge a -> b.
- **Decimate Mesh** (`dec.py`): no other program can give the same triangles; measured is what comes out. A ball of 9,800 faces: exactly 1,000 and 100 (midpoint and qem), radius 0.9960 to 0.9997 and 0.9653 to 0.9914, colours follow the
  place. A bent sheet to 50: 49 faces, height error 0, area kept; to 8: 8 faces, 2 % of the area lost. A box of 24 loose vertices to 4: 4 faces. 0: nothing is welded or taken away. More than there are: 9,800 faces to 50,000 stay as they are. UVs and normals always go. Distance of the face centres from the ball, mean and worst: 0.0073 and 0.0137 (midpoint, 1,000), 0.0713 and 0.1097 (100), 0.0076 and 0.0146 (qem, 1,000). SpawnGen: 0.0076 and 0.0114, 0.0759 and 0.1202, 0.0076 and 0.0130.
- **Remesh Mesh** (`remesh.py`, grid 64, meshes inside the unit cube): the grid is the cube from -0.5 to 0.5. What lies outside is cut off without a word: a ball of radius 1 gives an empty mesh. (SpawnGen: a larger mesh is made to
  fit and gets its size back.) UVs and normals go, colours stay. Figures: ball of radius 0.4 / box of half edge 0.35 / two balls through each other / box in a box.
  - *udf*: two skins, half a band outside and inside of every surface: ball 45,192 faces, 2 pieces, radius 0.3831 to 0.4163, closed. drop_inverted_components: the outer skin alone, 24,300 faces, 0.4158 to 0.4163. Box in a box: 4 pieces,
    with drop_inverted and drop_enclosed 1 piece. band 2: 0.3652 to 0.4342. project_back 1: 0.3996 to 0.4000. A sheet becomes one closed skin.
  - *sdf*: the surface itself: ball 22,620 faces, 0.3996 to 0.4001; box 22,188, with qef exact to 0.0000, without 0.0043. Needs one closed, evenly wound surface: the two balls come out with 216 open edges, the sheet with 256.
  - *solid*: always one closed piece, half a voxel outside: ball 23,292 faces, 0.4074 to 0.4078; the two balls joined, 9,388; the box in a box filled, volume 0.5421.
- **Apply Texture to Mesh** (`tex.py`, `texfit.py`, numbers in `tex/`): base_color becomes the texture as it is. If metallic, roughness or occlusion is given, a new metal-rough picture is made: red = occlusion (1 without), green = roughness, blue = metallic
  (0 without), each from the picture's RED channel, all enlarged (bilinear) to the largest of the three; with occlusion the material points its occlusionTexture at it. Without any of them the old one stays. A normal map comes with tangents at the points
  (attribute TANGENT, w = -1 where V runs down the picture). Factors, emissive picture and everything else stay.
  Colours at the points stay in ComfyUI and are multiplied with the picture by every viewer; SpawnGen takes them off.
  Without a material the file gets metallic factor 1 if there is a metal-rough picture, else 0 (`tex5.py`).
- **Unwrap Mesh UVs** (`tex4.py`): normals go, colours stay; the base colour picture stays although its UVs are gone (ours goes).
- **Bake Normal Map from Mesh** (`tex6.py`, `tex7.py`): from each pixel's place on low_poly along its normal, up and down to cage_distance x the diagonal; the smoothed normal found there in the frame (tangent, bitangent, normal) x .5 + .5; nothing found or only
  a side that looks away: 0.5, 0.5, 1. Exact against the calculated slope of a bump, except that ComfyUI's green points DOWN the picture; the TANGENT it writes (w = -1) turns it over again. glTF 2.0 says "+Y is up": SpawnGen writes green up and w = 1.
- **Bake Ambient Occlusion** (`tex7.py`, `tex8.py`, a floor with a wall against the calculated shade): 1 - strength x the part of the rays that hit something; rays by the cosine about low_poly's normal but from the place on high_poly, max_distance x the diagonal of high_poly long, from bias x diagonal above the surface;
  hits nearer than the bias do not count. Its rays are random and differ from run to run.
- **Mesh Texture to Image**: metallic = blue, roughness = green, occlusion = red only if the picture carries it, else white in the size of the base colour; the factors are not multiplied in. A mesh without a base colour picture is refused.
- **Render UV Atlas** (`tex2.py`, `tex3.py`): ground 33, 33, 33; each connected chart in a colour of the "tab20" list (first 31, 119, 180; again from the start after 20), a later one over an earlier one; the edges with only one face as black lines over everything
  (with a gap here and there); UV x (size - 1), a pixel is filled when its middle is inside; faces outside of 0 to 1 are not drawn, lines from there are pulled to the border. Which chart has which colour follows no rule (the same order for equal and for growing sizes).
- A picture is kept as float in the mesh and cut off (not rounded) to 8 bits when a GLB is written.
- **LOAD3D_CAMERA** (`cam.py`, `render/cam_*.json`; Create Camera Info): position, target, quaternion (x, y, z, w; three.js: the camera looks along its -z), fov (vertical, degrees), cameraType, zoom; "useCustomUp": true with a roll and in quaternion mode. orbit: target + distance x
  (sin yaw cos pitch, sin pitch, cos yaw cos pitch). quaternion mode: the target lies 1 in front of the position. Compose Camera Angle Prompt gives no quaternion, distance 6, fov 35, and a prompt.
- **Render Mesh** (`rend.py`, `rend2.py`, `rendfit.py`): one ray through each pixel's middle, focal length height / 2 / tan(fov / 2) x zoom, also for a wide or tall picture; mask 1 where it hits; "orthographic" is NOT followed. solid: 0.72 x max(0.15, |cosine of ray and normal|).
  normal: the camera's x, y, z x .5 + .5, turned to the camera on a back side. depth: (farthest - distance along the ray) / (farthest - nearest) of this picture. texture and vertex colors: as they are, without light; a mode the mesh has nothing for is solid.
  Without a camera: from +z, fov 35, at (radius of the sphere around the middle of the box) / sin(fov / 2). model_3d_info: a list with position, quaternion, scale (a rotation in angles is refused: KeyError).
