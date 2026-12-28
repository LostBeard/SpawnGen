"""Makes the example model of the page: a toy castle of boxes, cylinders and cones, each face in one plain colour (points' colours, linear as glTF 2.0 wants them). No licence but SpawnGen's own.
   python tools/example-castle/make.py  ->  src/SpawnGen.Studio/wwwroot/examples/example_castle.glb"""
import json, math, os, struct
P, N, C = [], [], []
lin = lambda h: [((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in (int(h[i:i + 2], 16) for i in (0, 2, 4))]
def tri(a, b, c, col):
    u = [b[i] - a[i] for i in range(3)]; v = [c[i] - a[i] for i in range(3)]; n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; l = math.sqrt(sum(x * x for x in n)) or 1
    for p in (a, b, c): P.append(p); N.append([x / l for x in n]); C.append(lin(col))
def quad(a, b, c, d, col): tri(a, b, c, col); tri(a, c, d, col)
def box(x0, y0, z0, x1, y1, z1, col):
    quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), col); quad((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), col); quad((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), col)
    quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), col); quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), col); quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), col)
def cone(x, z, y0, r0, y1, r1, col, n=24):
    ring = lambda r, y, k: (x + r * math.sin(2 * math.pi * k / n), y, z + r * math.cos(2 * math.pi * k / n))
    for k in range(n):
        a, b, c, d = ring(r0, y0, k), ring(r0, y0, k + 1), ring(r1, y1, k + 1), ring(r1, y1, k)
        if r1 > 0: quad(a, b, c, d, col); tri((x, y1, z), d, c, col)
        else: tri(a, b, (x, y1, z), col)
        tri((x, y0, z), b, a, col)
STONE, DARK, ROOF, HILL, WOOD, FLAG = 'C9BFA8', '4A4540', 'A8432F', '6FA04A', '6B4423', 'E3B23C'
cone(0, 0, -.35, 2.6, 0, 2.15, HILL, 40)
def merlons(x0, z0, x1, z1, y, n):
    for k in range(n): t = (k + .5) / n; x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t; box(x - .06, y, z - .06, x + .06, y + .12, z + .06, STONE)
for x0, z0, x1, z1 in ((-1.1, 1.04, 1.1, 1.16), (-1.1, -1.16, 1.1, -1.04), (1.04, -1.1, 1.16, 1.1), (-1.16, -1.1, -1.04, 1.1)):
    box(x0, 0, z0, x1, .7, z1, STONE); merlons((x0 if x1 - x0 > 1 else (x0 + x1) / 2), (z0 if z1 - z0 > 1 else (z0 + z1) / 2), (x1 if x1 - x0 > 1 else (x0 + x1) / 2), (z1 if z1 - z0 > 1 else (z0 + z1) / 2), .7, 9)
for x, z in ((-1.1, 1.1), (1.1, 1.1), (1.1, -1.1), (-1.1, -1.1)): cone(x, z, 0, .3, 1.15, .28, STONE); cone(x, z, 1.15, .38, 1.75, 0, ROOF); box(x - .05, .75, z + (.27 if z > 0 else -.3), x + .05, .95, z + (.3 if z > 0 else -.27), DARK)
box(-.32, 0, 1.0, .32, .95, 1.3, STONE); merlons(-.32, 1.15, .32, 1.15, .95, 3); box(-.18, 0, 1.3, .18, .55, 1.33, WOOD)
box(-.5, 0, -.5, .5, 1.5, .5, STONE); merlons(-.5, .46, .5, .46, 1.5, 5); merlons(-.5, -.46, .5, -.46, 1.5, 5); merlons(.46, -.5, .46, .5, 1.5, 5); merlons(-.46, -.5, -.46, .5, 1.5, 5)
for x in (-.25, .25): box(x - .06, .95, .5, x + .06, 1.2, .52, DARK)
cone(0, 0, 1.5, .26, 2.1, .24, STONE); cone(0, 0, 2.1, .34, 2.75, 0, ROOF); box(-.012, 2.7, -.012, .012, 3.1, .012, DARK); box(.012, 2.92, -.006, .3, 3.08, .006, FLAG)
f = lambda rows, k: struct.pack(f'<{len(rows) * k}f', *(v for r in rows for v in r)); q = lambda rows: b''.join(bytes([min(255, max(0, round(v * 255))) for v in r] + [255]) for r in rows); nb = b''.join(struct.pack('<4b', *(max(-127, min(127, round(v * 127))) for v in r), 0) for r in N)
parts = [f(P, 3), nb, struct.pack(f'<{len(C) * 4}H', *(w for r in C for w in [*(round(v * 65535) for v in r), 65535]))]; off = [0, len(parts[0]), len(parts[0]) + len(parts[1])]; m = len(P)
j = {'asset': {'version': '2.0', 'generator': 'SpawnGen tools/example-castle/make.py'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'Toy castle'}], 'materials': [{'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': .9}}],
     'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1, 'COLOR_0': 2}, 'material': 0}]}], 'buffers': [{'byteLength': sum(map(len, parts))}], 'bufferViews': [{'buffer': 0, 'byteOffset': o, 'byteLength': len(p), **({'byteStride': 4} if k == 1 else {})} for k, (o, p) in enumerate(zip(off, parts))],
     'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': m, 'type': 'VEC3', 'min': [min(p[i] for p in P) for i in range(3)], 'max': [max(p[i] for p in P) for i in range(3)]}, {'bufferView': 1, 'componentType': 5120, 'normalized': True, 'count': m, 'type': 'VEC3'}, {'bufferView': 2, 'componentType': 5123, 'normalized': True, 'count': m, 'type': 'VEC4'}]}
t = json.dumps(j, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4); d = b''.join(parts); d += b'\0' * (-len(d) % 4); out = os.path.join(os.path.dirname(__file__), '../../src/SpawnGen.Studio/wwwroot/examples/example_castle.glb')
open(out, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(t) + len(d)) + struct.pack('<I4s', len(t), b'JSON') + t + struct.pack('<I4s', len(d), b'BIN\0') + d); print(m // 3, 'triangles,', os.path.getsize(out), 'bytes')
