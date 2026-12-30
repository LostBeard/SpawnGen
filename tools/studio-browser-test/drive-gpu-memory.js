// How much GPU memory an example's first run takes in the page: every buffer the page makes is counted. "asked" ends when a buffer is destroyed, "held" when the work submitted until then is done too (only then the memory comes back).
//   STUDIO_URL=<page> [ONLY="Depth map|Remove the background"] [MAX=<seconds each>] node drive-gpu-memory.js      AS_IPHONE=1: the page takes Chrome for an iPhone (what the library saves there). Each example in a page of its own, so that each is a first run; the models stay in the browser's storage (PROFILE).
const { chromium } = require('playwright-core'), path = require('path'), os = require('os');
const URL = process.env.STUDIO_URL || 'https://lostbeard.github.io/SpawnGen/', only = (process.env.ONLY || 'Depth map|Remove the background').split('|'), MAX = (+process.env.MAX || 120) * 1000;
(async () => {
  const context = await chromium.launchPersistentContext(process.env.PROFILE || path.join(os.tmpdir(), 'spawngen-gpu-memory'), { executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true, ...(process.env.AS_IPHONE ? { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1' } : {}), viewport: { width: 1400, height: 800 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
  let failed = 0; await context.addInitScript(() => {
    if (!window.GPUDevice) return; const m = window.__gpu = { asked: 0, held: 0, mostAsked: 0, mostHeld: 0, made: 0, destroyed: 0, waits: 0 }, sizes = new WeakMap(), make = GPUDevice.prototype.createBuffer, gone = GPUBuffer.prototype.destroy; let queue = null, live = window.__live = new Map(); let next = 0;
    const submit = GPUQueue.prototype.submit; GPUQueue.prototype.submit = function (x) { queue = this; return submit.call(this, x); }; const done = GPUQueue.prototype.onSubmittedWorkDone;
    GPUDevice.prototype.createBuffer = function (d) { const b = make.call(this, d); sizes.set(b, d.size); b.__n = ++next; live.set(b.__n, [d.size, Math.round(performance.now()), d.label || '']); m.made++; m.asked += d.size; m.held += d.size; m.mostAsked = Math.max(m.mostAsked, m.asked); m.mostHeld = Math.max(m.mostHeld, m.held); return b; };
    GPUBuffer.prototype.destroy = function () { const n = sizes.get(this); if (n) { sizes.delete(this); live.delete(this.__n); m.destroyed++; m.asked -= n; if (queue) done.call(queue).then(() => { m.held -= n; }); else m.held -= n; } return gone.call(this); };
    GPUQueue.prototype.onSubmittedWorkDone = function () { m.waits++; return done.call(this); };
  });
  for (const name of only) {
    let pool = ''; const page = await context.newPage(), problems = []; page.on('pageerror', e => problems.push(e.message.slice(0, 200))); page.on('console', m => { if (m.type() === 'error') problems.push(m.text().slice(0, 200));  if (m.text().startsWith('[POOL]')) pool = m.text(); });
    await page.goto(URL); await page.waitForSelector('canvas', { timeout: 60000 }); await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent.includes('Examples')), null, { timeout: 60000 }); await page.waitForTimeout(2500);
    await page.click('button:has-text("Examples")'); await page.click(`.menu li:has-text("${name}")`); await page.waitForTimeout(1500);
    const runs = async () => +((await page.textContent('.toolbar')).match(/History \((\d+)\)/) || [])[1] || 0, before = await runs(), t = Date.now(); await page.click('button:has-text("Queue")'); let ran = false;
    while (!ran && Date.now() - t < MAX) { await page.waitForTimeout(200); ran = await runs() > before && !/Running|Queued/.test(await page.textContent('.status')); }
    const m = await page.evaluate(() => window.__gpu), MB = x => Math.round(x / 2 ** 20); if (!ran || problems.length) failed++;
    console.log(`${ran && !problems.length ? 'PASS' : 'FAIL'} ${name}: ${((Date.now() - t) / 1000).toFixed(1)} s, most asked ${MB(m.mostAsked)} MB, most held ${MB(m.mostHeld)} MB, at the end ${MB(m.asked)} MB; ${m.made} buffers made, ${m.destroyed} destroyed, ${m.waits} waits${problems.length ? ' | ' + problems.slice(0, 2).join(' | ') : ''}`); if (pool) { await page.waitForTimeout(1600); console.log('  ' + pool); } if (process.env.LIST) console.log('  alive at the end, MB (order made): ' + await page.evaluate(() => { const o = []; for (const [n, [size, at, label]] of window.__live) if (size >= 2 ** 20) o.push(`#${n} ${(size / 2 ** 20).toFixed(1)}${label ? ' ' + label : ''} @${at}`); return o.join(', '); })); await page.close();
  }
  await context.close(); process.exit(failed ? 1 : 0);
})().catch(e => { console.error('SCRIPT ERROR', e.message.slice(0, 500)); process.exit(2); });
