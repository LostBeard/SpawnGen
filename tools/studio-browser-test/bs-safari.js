// What the real Safari on BrowserStack offers a page with a model, on a Mac, an iPhone and an iPad: WebGPU and its limits, shared memory, the page's own file system and its room, and whether the page starts. Over WebDriver, as Playwright only drives a WebKit
// of its own. The page is a public one (no tunnel).
//   [PAGE=<address>] [ONLY=<part of a name>] node bs-safari.js
const user = process.env.BROWSERSTACK_USERNAME, key = process.env.BROWSERSTACK_ACCESS_KEY, hub = 'https://hub-cloud.browserstack.com/wd/hub', page = process.env.PAGE || 'https://lostbeard.github.io/SpawnDev.ILGPU.ML/';
const mask = t => String(t).split(key).join('***').split(user).join('***'), auth = 'Basic ' + Buffer.from(`${user}:${key}`).toString('base64');
const call = async (method, path, body) => { const r = await fetch(hub + path, { method, headers: { authorization: auth, 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(180000) }), j = await r.json().catch(() => ({})); if (j.value?.error) throw new Error(`${j.value.error}: ${j.value.message}`.slice(0, 300)); return j.value; };
const machines = [
  { name: 'Safari, Mac', caps: { browserName: 'Safari', browserVersion: 'latest', 'bstack:options': { os: 'OS X', osVersion: process.env.BS_OS_VERSION || 'Golden Gate' } } },
  { name: 'Safari, iPhone', caps: { browserName: 'safari', 'bstack:options': { deviceName: process.env.BS_IPHONE || 'iPhone 17', realMobile: 'true' } } },
  { name: 'Safari, iPad', caps: { browserName: 'safari', 'bstack:options': { deviceName: process.env.BS_IPAD || 'iPad Pro 13 2025', realMobile: 'true' } } },
].filter(m => !process.env.ONLY || m.name.includes(process.env.ONLY));
const look = `const done = arguments[arguments.length - 1]; (async () => { const o = { isolated: self.crossOriginIsolated, ua: navigator.userAgent.slice(-70) };
  try { const a = await navigator.gpu?.requestAdapter(); o.gpu = a ? { vendor: a.info?.vendor, architecture: a.info?.architecture, bindingMB: Math.round(a.limits.maxStorageBufferBindingSize / 2 ** 20), bufferMB: Math.round(a.limits.maxBufferSize / 2 ** 20), storageBuffers: a.limits.maxStorageBuffersPerShaderStage, features: [...a.features].join(' ') } : navigator.gpu ? 'no adapter' : 'no navigator.gpu'; } catch (e) { o.gpu = String(e).slice(0, 120); }
  try { const e = await navigator.storage.estimate(); o.quotaGB = +(e.quota / 1e9).toFixed(1); o.kept = await navigator.storage.persisted(); } catch (e) { o.quotaGB = String(e).slice(0, 80); }
  try { const d = await navigator.storage.getDirectory(), f = await d.getFileHandle('probe', { create: true }); o.files = 'yes'; o.writable = 'createWritable' in f; o.syncHandle = typeof FileSystemSyncAccessHandle !== 'undefined'; await d.removeEntry('probe'); } catch (e) { o.files = String(e).slice(0, 120); }
  const bar = document.getElementById('blazor-error-ui'); o.errorBar = !!bar && getComputedStyle(bar).display !== 'none'; o.links = document.querySelectorAll('nav a, .nav-link').length; done(JSON.stringify(o)); })();`;
Promise.all(machines.map(async m => {
  let id = null; try {
    m.caps['bstack:options'] = { ...m.caps['bstack:options'], sessionName: 'what ' + m.name + ' offers', buildName: 'ILGPU.ML Qwen4' }; const s = await call('POST', '/session', { capabilities: { alwaysMatch: m.caps } }); id = s.sessionId; const v = s.capabilities;
    await call('POST', `/session/${id}/timeouts`, { script: 60000, pageLoad: 120000 }); await call('POST', `/session/${id}/url`, { url: page }); let o = null; const t0 = Date.now();
    do { await new Promise(r => setTimeout(r, 5000)); o = JSON.parse(await call('POST', `/session/${id}/execute/async`, { script: look, args: [] })); } while (!o.links && !o.errorBar && Date.now() - t0 < 90000);
    console.log(`${m.name} ${v.browserVersion || ''} ${v.platformVersion || ''}: ${o.links ? `the page starts (${o.links} links)` : o.errorBar ? 'the page shows its error bar' : 'the page is not up after 90 s'}, ${((Date.now() - t0) / 1000).toFixed(0)} s\n${JSON.stringify(o, null, 1)}`);
  } catch (e) { console.log(`${m.name}: ${mask(e.message || e).slice(0, 300)}`); } finally { if (id) await call('DELETE', `/session/${id}`).catch(() => { }); }
})).then(() => process.exit(0));
