// What a BrowserStack Mac offers a large model in Chrome: GPU, limits, storage, shared memory; then how much of its memory a page can fill and read at full speed (as ILGPU.ML's DeviceRoom: parts of 512 MB, all read after each one).
//   URL=<a cross-origin isolated page> [LOCAL_ID=<identifier of a running BrowserStackLocal>] [MOST_GB=14] node bs-mac-room.js
const bs = require('./browserstack'); const URL = process.env.URL, most = +(process.env.MOST_GB || 14);
(async () => {
  const b = await bs.connect({ name: 'mac room', build: 'ILGPU.ML Qwen4', local: !!process.env.LOCAL_ID, localIdentifier: process.env.LOCAL_ID, osVersion: process.env.BS_OS_VERSION });
  try {
    const p = await (await b.newContext()).newPage(); await p.goto(URL, { waitUntil: 'load', timeout: 120000 });
    console.log(JSON.stringify(await p.evaluate(async () => {
      const a = await navigator.gpu?.requestAdapter(), e = await navigator.storage.estimate(), g = document.createElement('canvas').getContext('webgl2'), x = g?.getExtension('WEBGL_debug_renderer_info');
      return { ua: navigator.userAgent, cores: navigator.hardwareConcurrency, ram: navigator.deviceMemory, isolated: crossOriginIsolated, gpu: a ? `${a.info.vendor} ${a.info.architecture}` : 'no webgpu', gl: x ? g.getParameter(x.UNMASKED_RENDERER_WEBGL) : '', f16: a?.features.has('shader-f16'), subgroups: a?.features.has('subgroups'),
        maxBuffer: a?.limits.maxBufferSize / 2 ** 30, maxBinding: a?.limits.maxStorageBufferBindingSize / 2 ** 30, storageBuffers: a?.limits.maxStorageBuffersPerShaderStage, quotaGB: +(e.quota / 1e9).toFixed(1), usedGB: +(e.usage / 1e9).toFixed(2) };
    }), null, 1));
    await p.evaluate(m => { window.most = m; window.slow = 0;
      window.room = (async () => {
        const a = await navigator.gpu.requestAdapter(), S = 512 << 20, U = GPUBufferUsage, d = await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: S, maxBufferSize: S } }), q = d.queue; window.lost = null; d.lost.then(i => window.lost = `${i.reason} ${i.message}`);
        const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code: '@group(0) @binding(0) var<storage, read> x: array<vec4u>; @group(0) @binding(1) var<storage, read_write> o: array<u32>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_index) i: u32) { var s = 0u; for (var k = 0u; k < 8u; k++) { let v = x[i * 8u + k]; s |= v.x | v.y | v.z | v.w; } if (s == 0xdeadbeefu) { o[0] = s; } }' }), entryPoint: 'main' } });
        const out = d.createBuffer({ size: 256, usage: U.STORAGE }), parts = []; window.rows = [];
        const read = async g => { const t = performance.now(), e = d.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, g); c.dispatchWorkgroups(65535); c.end(); q.submit([e.finish()]); await q.onSubmittedWorkDone(); return performance.now() - t; };
        for (let n = 1; n <= window.most * 2 && !window.lost; n++) {
          d.pushErrorScope('out-of-memory'); const buffer = d.createBuffer({ size: S, usage: U.STORAGE }), full = await d.popErrorScope(); if (full) { window.rows.push(`out of memory at ${n / 2} GB: ${full.message}`.slice(0, 200)); break; }
          parts.push({ buffer, g: d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }, { binding: 1, resource: { buffer: out } }] }) });
          const ms = parts.map(() => 1e9); for (let r = 0; r < 3; r++) for (let i = 0; i < parts.length && !window.lost; i++) ms[i] = Math.min(ms[i], await read(parts[i].g)); const s = [...ms].sort((x, y) => x - y);
          window.rows.push(`${n / 2} GB: a part ${s[s.length >> 1].toFixed(1)} ms, the slowest ${s[s.length - 1].toFixed(1)}`); if (s[s.length - 1] > 12 * s[0] + 20 && ++window.slow > 2) break;
        }
        for (const x of parts) x.buffer.destroy(); window.done = true;
      })().catch(e => { window.rows.push(String(e).slice(0, 200)); window.done = true; });
    }, most);
    let seen = 0;
    for (let i = 0; i < 120; i++) { await p.waitForTimeout(1500); const s = await p.evaluate(() => ({ rows: window.rows ?? [], done: window.done, lost: window.lost })); for (; seen < s.rows.length; seen++) console.log('  ' + s.rows[seen]); if (s.done || s.lost) { console.log(s.lost ? 'DEVICE LOST ' + s.lost : 'done'); break; } }
  } finally { await b.close(); }
})().catch(e => { console.error(bs.mask(e.message || e).slice(0, 400)); process.exit(1); });
