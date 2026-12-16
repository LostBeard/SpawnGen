// SpawnDev.ILGPU.ML's benchmark page on a BrowserStack Mac (Tuvok 2026-12-16: TJ saw "error" for Style Transfer and Super Resolution on
// WebGL on a Mac). TESTS = labels to keep ticked (| separated), BACKENDS likewise; every console line goes to OUT.log, plus a screenshot.
const fs = require('fs');
const bs = require('./browserstack');
const URL = process.env.URL || 'https://lostbeard.github.io/SpawnDev.ILGPU.ML/benchmark';
const TESTS = (process.env.TESTS || 'MatMul GFLOPS|Image Classification|Style Transfer|Super Resolution').split('|');
const BACKENDS = (process.env.BACKENDS || 'WebGL').split('|');
const OUT = process.env.OUT || 'out/ml-bench';
(async () => {
  // LOCAL=1: this machine's Chrome instead of BrowserStack (the same run on NV1080 for comparison)
  const LOCAL = process.env.LOCAL === '1';
  const browser = LOCAL
    ? await require('playwright-core').chromium.launch({ executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] })
    : await bs.connect({ name: process.env.BS_NAME || 'ML benchmark (Mac)' });
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 } })).newPage();
  const lines = [];
  page.on('console', m => lines.push(`${new Date().toISOString().slice(11, 23)} ${m.type()}: ${m.text()}`));
  page.on('pageerror', e => lines.push('PAGEERROR ' + e.message));
  await page.goto(URL, { timeout: 120000 }); await page.waitForTimeout(10000);
  const gl = await page.evaluate(() => { try { const c = document.createElement('canvas').getContext('webgl2'); const e = c.getExtension('WEBGL_debug_renderer_info'); return c.getParameter(e.UNMASKED_VENDOR_WEBGL) + ' | ' + c.getParameter(e.UNMASKED_RENDERER_WEBGL) + ' | ' + c.getParameter(c.VERSION); } catch (x) { return 'no webgl2: ' + x.message; } });
  console.log('GL ' + gl);
  for (const label of await page.$$eval('label', ls => ls.map(l => l.innerText.trim()))) {
    const want = TESTS.some(t => label.startsWith(t)) || BACKENDS.some(b => label === b || label.startsWith(b + ' '));
    const box = page.getByLabel(label, { exact: true });
    if (await box.count() === 1) await box.setChecked(want);
  }
  console.log('ticked: ' + JSON.stringify(await page.$$eval('label', ls => ls.filter(l => (document.getElementById(l.htmlFor) || l.querySelector('input'))?.checked).map(l => l.innerText.trim()))));
  await page.getByRole('button', { name: /Run Benchmarks/ }).click();
  // done when the console says so or after MAX_S
  const max = +(process.env.MAX_S || 420) * 1000, t0 = Date.now();
  while (Date.now() - t0 < max) { await page.waitForTimeout(5000); if (lines.some(l => /\[Benchmark\].*(complete|done|finished|all)/i.test(l))) { await page.waitForTimeout(5000); break; } }
  await page.screenshot({ path: OUT + '.png', fullPage: true });
  fs.writeFileSync(OUT + '.log', `GL ${gl}\n` + lines.join('\n'));
  console.log(lines.filter(l => /\[Benchmark\]|webgl|shader|compile|ILGPU|error|fail/i.test(l)).map(l => l.slice(0, 400)).join('\n'));
  if (!LOCAL) await bs.markSession(page, true, 'captured');
  await browser.close();
})().catch(e => { console.error('SCRIPT ERROR', bs.mask(e && e.stack || e)); process.exit(2); });
