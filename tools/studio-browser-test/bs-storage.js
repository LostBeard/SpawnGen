// How much a page may really store on BrowserStack's Macs, by macOS version: parts of 128 MB into the browser's own file system until it refuses, at most MOST_GB (default 32); everything is removed again.
// ORDINARY=1: in the browser's ordinary window; without it in Playwright's own context, a private window.
//   node bs-storage.js "Golden Gate" Tahoe Sequoia Sonoma
const bs = require('./browserstack'); const most = +(process.env.MOST_GB || 32);
const one = async os => {
  let b, c; const o = { name: 'storage ' + os, build: 'ILGPU.ML Qwen4', osVersion: os }; try { if (process.env.ORDINARY) ({ browser: b, context: c } = await bs.connectOrdinary(o)); else c = await (b = await bs.connect(o)).newContext(); } catch (e) { return `${os}: ${bs.mask(e.message).slice(0, 160)}`; }
  try {
    const p = await c.newPage(); await p.goto('https://lostbeard.github.io/SpawnDev.ILGPU.ML/', { waitUntil: 'load', timeout: 120000 }); await p.waitForTimeout(12000);      // the site loads itself once more for its isolation
    const gpu = await p.evaluate(async () => { const a = await navigator.gpu?.requestAdapter(), g = document.createElement('canvas').getContext('webgl2'), x = g?.getExtension('WEBGL_debug_renderer_info'); return `${a ? a.info.vendor + ' ' + a.info.architecture : 'no webgpu'}, ${x ? g.getParameter(x.UNMASKED_RENDERER_WEBGL).replace(/ANGLE \(Apple, ANGLE Metal Renderer: |, Unspecified Version\)/g, '') : ''}, ${navigator.hardwareConcurrency} cores, ${navigator.deviceMemory} GB`; });
    await p.evaluate(most => { window.s = { gb: 0 }; (async () => { const r = await navigator.storage.getDirectory(), block = new Uint8Array(128 << 20); for (let i = 0; i < block.length; i += 4096) block[i] = i >> 12; const t = performance.now(); try { for (let n = 0; n < most * 8; n++) { const w = await (await r.getFileHandle('p' + n, { create: true })).createWritable(); await w.write(block); await w.close(); window.s.gb = (n + 1) / 8; } } catch (e) { window.s.error = `${e.name}: ${e.message}`.slice(0, 120); } window.s.seconds = +((performance.now() - t) / 1000).toFixed(0); for await (const n of r.keys()) await r.removeEntry(n, { recursive: true }).catch(() => { }); window.s.done = true; })(); }, most);
    let s; for (let i = 0; i < 260; i++) { await p.waitForTimeout(1500); s = await p.evaluate(() => window.s); if (s.done) break; } return `${os}: ${gpu}; stored ${s.gb} GB in ${s.seconds} s, ${s.error ?? 'no refusal'}`;
  } catch (e) { return `${os}: ${bs.mask(e.message).slice(0, 200)}`; } finally { await b.close().catch(() => { }); }
};
Promise.all(process.argv.slice(2).map(async os => console.log(await one(os)))).then(() => process.exit(0));
