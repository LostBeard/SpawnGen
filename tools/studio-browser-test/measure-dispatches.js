// How near "Image to 3D model (TRELLIS.2)" comes to Windows' 2 s limit for one piece of GPU work (a driver reset loses the WebGPU device): the example with per-dispatch GPU times
// (?dispatchtimes=1). Prints the stages, GPU time per kernel and the slowest dispatches. STUDIO_URL, SETTINGS (JSON put over the node's settings), TIMES=0 (without the measurement).
// Uses the examples drive's profile (out/site-profile), so the models are there; not beside another drive.
const { chromium } = require('playwright-core');
const path = require('path');
const BASE = process.env.STUDIO_URL || 'http://localhost:5310/', TIMES = process.env.TIMES !== '0';
(async () => {
  const context = await chromium.launchPersistentContext(path.join(__dirname, 'out', 'site-profile'), { executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true, viewport: { width: 1600, height: 900 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-webgpu-developer-features'] });
  const page = context.pages()[0] || await context.newPage(); const t0 = Date.now(); let failed = '';
  page.on('console', m => { const t = m.text(); if (/^\[(decodets|Trellis2|gpu)\]|\[spawngen\] build|device was lost|Run failed/.test(t)) console.log(((Date.now() - t0) / 1000).toFixed(1).padStart(6), t.slice(0, 260)); if (/device was lost|Run failed/.test(t)) failed = t; });
  if (process.env.SETTINGS) await page.route('**/examples/image-to-3d.json', async route => { const r = await route.fetch(), g = await r.json(); for (const n of Object.values(g)) if (n.class_type === 'TrellisImageTo3D') Object.assign(n.inputs, JSON.parse(process.env.SETTINGS)); await route.fulfill({ response: r, json: g }); });
  await page.goto(BASE + (TIMES ? (BASE.includes('?') ? '&' : '?') + 'dispatchtimes=1' : '')); await page.waitForSelector('canvas', { timeout: 120000 });
  await page.waitForFunction(() => document.querySelector('select.engine')?.value !== undefined, null, { timeout: 60000 }).catch(() => { }); await page.waitForTimeout(3000);
  await page.click('button:has-text("Examples")'); await page.waitForSelector('.menu'); await page.locator('.menu li', { hasText: 'Image to 3D model' }).first().click(); await page.waitForTimeout(2500);
  const runs = async () => parseInt(((await page.textContent('.toolbar')).match(/History \((\d+)\)/) || [])[1] || '0', 10), before = await runs(), q = Date.now();
  await page.click('button:has-text("Queue")'); while (Date.now() - q < 1500000 && !failed) { await page.waitForTimeout(1000); if ((await runs()) > before && !/Running|Queued/.test(await page.textContent('.status'))) break; }
  await page.waitForTimeout(3000); console.log(failed ? 'FAILED ' + failed.slice(0, 200) : `RAN in ${Math.round((Date.now() - q) / 1000)} s`); await context.close(); process.exit(failed ? 1 : 0);
})();
