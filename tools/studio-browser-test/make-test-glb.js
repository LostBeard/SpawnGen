// Builds a small textured cube as a .glb (positions, normals, UVs, 16-bit indices, a PNG base colour texture) for the 3D viewer tests.
const zlib = require('zlib');

function crc32(buf) {
  let c, crc = 0xFFFFFFFF;
  for (let n = 0; n < buf.length; n++) {
    c = (crc ^ buf[n]) & 0xFF;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
    crc = (crc >>> 8) ^ c;
  }
  return (crc ^ 0xFFFFFFFF) >>> 0;
}
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(body));
  return Buffer.concat([len, body, crc]);
}
function checkerPng(size = 64, cell = 8) {
  const raw = Buffer.alloc((size * 3 + 1) * size);
  for (let y = 0; y < size; y++) {
    raw[y * (size * 3 + 1)] = 0;
    for (let x = 0; x < size; x++) {
      const on = ((x / cell | 0) + (y / cell | 0)) % 2 === 0;
      const o = y * (size * 3 + 1) + 1 + x * 3;
      raw[o] = on ? 230 : 40; raw[o + 1] = on ? 90 : 160; raw[o + 2] = on ? 60 : 230;
    }
  }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(size, 0); ihdr.writeUInt32BE(size, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

function cubeGlb() {
  const faces = [ // normal, then the four corners
    [[0, 0, 1], [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]], [[0, 0, -1], [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]]],
    [[1, 0, 0], [[1, -1, 1], [1, -1, -1], [1, 1, -1], [1, 1, 1]]], [[-1, 0, 0], [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]]],
    [[0, 1, 0], [[-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1]]], [[0, -1, 0], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]],
  ];
  const pos = [], nrm = [], uv = [], idx = [];
  const uvs = [[0, 1], [1, 1], [1, 0], [0, 0]];
  faces.forEach(([n, corners], f) => {
    corners.forEach((c, i) => { pos.push(...c); nrm.push(...n); uv.push(...uvs[i]); });
    idx.push(f * 4, f * 4 + 1, f * 4 + 2, f * 4, f * 4 + 2, f * 4 + 3);
  });
  const png = checkerPng();
  const parts = [Buffer.from(Float32Array.from(pos).buffer), Buffer.from(Float32Array.from(nrm).buffer), Buffer.from(Float32Array.from(uv).buffer), Buffer.from(Uint16Array.from(idx).buffer), png];
  const offsets = []; let at = 0;
  const padded = parts.map(p => { offsets.push(at); const pad = (4 - p.length % 4) % 4; at += p.length + pad; return Buffer.concat([p, Buffer.alloc(pad)]); });
  const bin = Buffer.concat(padded);
  const json = {
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, rotation: [0.1, 0.2, 0, 0.97] }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, baseColorFactor: [1, 1, 1, 1] } }],
    textures: [{ source: 0 }], images: [{ bufferView: 4, mimeType: 'image/png' }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 24, type: 'VEC3', min: [-1, -1, -1], max: [1, 1, 1] },
      { bufferView: 1, componentType: 5126, count: 24, type: 'VEC3' }, { bufferView: 2, componentType: 5126, count: 24, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: 36, type: 'SCALAR' },
    ],
    bufferViews: parts.map((p, i) => ({ buffer: 0, byteOffset: offsets[i], byteLength: p.length })), buffers: [{ byteLength: bin.length }],
  };
  let jsonBuf = Buffer.from(JSON.stringify(json));
  jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc((4 - jsonBuf.length % 4) % 4, 0x20)]);
  const header = Buffer.alloc(12); header.writeUInt32LE(0x46546C67, 0); header.writeUInt32LE(2, 4); header.writeUInt32LE(12 + 8 + jsonBuf.length + 8 + bin.length, 8);
  const jh = Buffer.alloc(8); jh.writeUInt32LE(jsonBuf.length, 0); jh.writeUInt32LE(0x4E4F534A, 4);
  const bh = Buffer.alloc(8); bh.writeUInt32LE(bin.length, 0); bh.writeUInt32LE(0x004E4942, 4);
  return Buffer.concat([header, jh, jsonBuf, bh, bin]);
}
// A ball with bumps in rows, 40,000 triangles, normals of its own and an orange to blue colour at its points: something with relief for the bakes
// (white: with a white picture, so that a viewer lights it as a model with a picture)
function bumpyGlb(n = 200, white = false) {
  const half = n / 2, pos = [], col = [], idx = [], at = (x, y) => { const a = x * 2 * Math.PI / n, b = y * Math.PI / half, r = 1 + 0.05 * Math.pow(Math.sin(6 * a) * Math.sin(8 * b), 2) * Math.sin(b); return [r * Math.sin(b) * Math.cos(a), r * Math.cos(b), -r * Math.sin(b) * Math.sin(a)]; };
  for (let y = 0; y <= half; y++) for (let x = 0; x < n; x++) { const p = at(x, y); pos.push(...p); const k = p[1] / 2 + .5; col.push(.9 - .7 * k, .35, .15 + .7 * k); if (y < half) { const i = y * n + x, j = y * n + (x + 1) % n; idx.push(i, i + n, j + n, i, j + n, j); } }
  const nor = new Float64Array(pos.length); for (let i = 0; i < idx.length; i += 3) { const [a, b, c] = [idx[i] * 3, idx[i + 1] * 3, idx[i + 2] * 3], e = [0, 1, 2].map(k => pos[b + k] - pos[a + k]), g = [0, 1, 2].map(k => pos[c + k] - pos[a + k]), m = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]]; for (const v of [a, b, c]) for (let k = 0; k < 3; k++) nor[v + k] += m[k]; }
  for (let i = 0; i < nor.length; i += 3) { const l = Math.hypot(nor[i], nor[i + 1], nor[i + 2]); if (l < 1e-12) { nor[i + 1] = Math.sign(pos[i + 1]); continue; } for (let k = 0; k < 3; k++) nor[i + k] /= l; }
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC', 'base64');
  const parts = [...[Float32Array.from(pos), Float32Array.from(nor), Float32Array.from(col), Uint32Array.from(idx), new Float32Array(pos.length / 3 * 2)].map(a => Buffer.from(a.buffer)), Buffer.concat([png, Buffer.alloc((4 - png.length % 4) % 4)])], views = []; let o = 0; for (const p of parts) { views.push({ buffer: 0, byteOffset: o, byteLength: p.length }); o += p.length; }
  const count = pos.length / 3, json = { asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }], materials: [{ pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 0.7 } }], meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 }, indices: 3, material: 0 }] }], buffers: [{ byteLength: o }], bufferViews: views,
    accessors: [{ bufferView: 0, componentType: 5126, count, type: 'VEC3', min: [-1.1, -1.1, -1.1], max: [1.1, 1.1, 1.1] }, { bufferView: 1, componentType: 5126, count, type: 'VEC3' }, { bufferView: 2, componentType: 5126, count, type: 'VEC3' }, { bufferView: 3, componentType: 5125, count: idx.length, type: 'SCALAR' }, { bufferView: 4, componentType: 5126, count, type: 'VEC2' }] };
  if (white) { json.images = [{ bufferView: 5, mimeType: 'image/png' }]; json.textures = [{ source: 0 }]; json.materials[0].pbrMetallicRoughness.baseColorTexture = { index: 0 }; json.meshes[0].primitives[0].attributes.TEXCOORD_0 = 4; }
  let text = Buffer.from(JSON.stringify(json)); text = Buffer.concat([text, Buffer.alloc((4 - text.length % 4) % 4, 32)]); const head = (length, type) => { const b = Buffer.alloc(8); b.writeUInt32LE(length, 0); b.write(type, 4, 'latin1'); return b; }, top = Buffer.alloc(12); top.write('glTF', 0, 'latin1'); top.writeUInt32LE(2, 4); top.writeUInt32LE(28 + text.length + o, 8);
  return Buffer.concat([top, head(text.length, 'JSON'), text, head(o, 'BIN\0'), ...parts]);
}

module.exports = { cubeGlb, bumpyGlb };
if (require.main === module) { require('fs').writeFileSync(process.argv[2] || 'cube.glb', cubeGlb()); }
