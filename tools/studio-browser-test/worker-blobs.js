// With ?engine=worker the results' blobs are made in the engine's worker, so a drive that collects them by wrapping the page's own URL.createObjectURL
// (window.__resultBlobs) sees none. This also collects those whose addresses the worker sends: page.addInitScript(require('./worker-blobs')).
module.exports = () => {
  window.__resultBlobs ??= [];
  const Base = window.Worker, seen = new Set();
  if (!Base) return;
  const look = (v, depth = 0) => {
    if (typeof v === 'string') { if (v.includes('"spawngen_url"')) for (const m of v.matchAll(/"spawngen_url":"(blob:[^"]+)"/g)) if (!seen.has(m[1])) { seen.add(m[1]); fetch(m[1]).then(r => r.blob()).then(b => window.__resultBlobs.push(b)); } }
    else if (v && typeof v === 'object' && depth < 5 && !(v instanceof ArrayBuffer) && !ArrayBuffer.isView(v)) for (const x of Object.values(v)) look(x, depth + 1);
  };
  window.Worker = class extends Base { constructor(...a) { super(...a); this.addEventListener('message', e => { try { look(e.data); } catch (x) { console.log('worker-blobs: ' + x); } }); } };
};
