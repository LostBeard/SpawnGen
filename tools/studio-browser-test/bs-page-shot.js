// Opens one page on a BrowserStack session (default an Apple Silicon Mac) and screenshots it after WAIT_S seconds, with the GPU adapter and
// the console's errors: for checking another site's page on a Mac (Tuvok 2026-12-16: SpawnDev.ILGPU.ML's depth demo after the Metal fix).
// URL, CLICK (button texts, | separated), WAIT_S (default 90), SHOTS (screenshots, one per WAIT_S/SHOTS), OUT_PNG prefix, BS_NAME; credentials from the environment.
const fs = require('fs');
const path = require('path');
const bs = require('./browserstack');
const URL = process.env.URL; if (!URL) { console.error('URL='); process.exit(2); }
const WAIT = +(process.env.WAIT_S || 90), SHOTS = +(process.env.SHOTS || 3);
const OUT = process.env.OUT_PNG || path.join(__dirname, 'out', 'bs-page');
(async () => {
  const browser = await bs.connect({ os: process.env.BS_OS, osVersion: process.env.BS_OS_VERSION, name: process.env.BS_NAME || 'page shot' });
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text().slice(0, 300)); if (/depth|error|fail/i.test(m.text())) console.log('  console: ' + m.text().slice(0, 200)); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message.slice(0, 300)));
  await page.goto(URL, { waitUntil: 'load', timeout: 120000 });
  const adapter = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter(); let gl = '';
    try { const c = document.createElement('canvas').getContext('webgl2'); const e = c && c.getExtension('WEBGL_debug_renderer_info'); gl = e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : ''; } catch (x) { }
    return (a ? `${a.info.vendor} ${a.info.architecture || ''}` : 'no webgpu') + ' | ' + gl;
  });
  console.log('ADAPTER ' + adapter + ' | ' + URL);
  // CLICK='Street|...': buttons (by their text) clicked in turn after the page settles
  if (process.env.CLICK) {
    await page.waitForTimeout(8000);
    for (const t of process.env.CLICK.split('|')) { await page.locator(`button:has-text("${t}")`).first().click(); console.log('clicked ' + t); await page.waitForTimeout(1000); }
  }
  for (let i = 1; i <= SHOTS; i++) {
    await page.waitForTimeout(WAIT * 1000 / SHOTS);
    await page.screenshot({ path: `${OUT}-${i}.png`, fullPage: true });
    console.log(`shot ${i} at ${Math.round(WAIT * i / SHOTS)} s: ${OUT}-${i}.png`);
  }
  console.log(`${errors.length} console errors` + (errors.length ? ': ' + errors.join(' | ') : ''));
  await bs.markSession(page, errors.length === 0, `${errors.length} console errors`);
  await browser.close();
})().catch(e => { console.error('SCRIPT ERROR', bs.mask(e && e.stack || e)); process.exit(2); });
