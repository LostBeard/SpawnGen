// Every Examples-menu entry run to the end on a Studio (default: the live site) in the installed Chrome on the real GPU, the way a first-time
// visitor would: open the example, Queue, wait. Per example: the outcome (ran / error with its text / timed out), the time, browser errors, and a
// screenshot out/site-ex-<n>.png to look at. Models download into a persistent profile (out/site-profile) so a second run is fast.
// MODEL_MEMORY_GB: sets Settings' "GPU memory for models" before the page starts (0 = one workflow at a time; unset = whatever the profile has)
// and prints the engine's [models] lines about kept, dropped and given-way models after each example. PASSES (default 1): run the list again in
// the same page (the page opens with ?testhooks=1 and each later run first forgets the cached node results, keeping the models), which shows
// what a second visit to each workflow still finds loaded.
// HEAP=1: list each node that brings tensors into the .NET heap (PLANS S5). STUDIO_URL (default https://lostbeard.github.io/SpawnGen/), ONLY (substrings separated by |: run only matching examples), MAX_MINUTES per example (30).
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const BASE = process.env.STUDIO_URL || 'https://lostbeard.github.io/SpawnGen/';
const QUERY = [process.env.NODETIMES === '1' ? 'nodetimes=1' : '', parseInt(process.env.PASSES || '1', 10) > 1 ? 'testhooks=1' : '', process.env.HEAP === '1' ? 'heap=1' : ''].filter(Boolean).join('&');
const URL = QUERY ? BASE + (BASE.includes('?') ? '&' : '?') + QUERY : BASE;
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const MAX = parseInt(process.env.MAX_MINUTES || '30', 10) * 60000;
const RESULTS_DIR = process.env.RESULTS_DIR || path.join(__dirname, 'out', process.env.BS === '1' ? 'site-results-bs' : 'site-results');
// the known-good set kept in the repo (references/README.md) unless REFERENCE_DIR names another (REFERENCE_DIR=none: no comparison)
const REFERENCE_DIR = process.env.REFERENCE_DIR === 'none' ? '' : (process.env.REFERENCE_DIR || path.join(__dirname, 'references'));
// REF_MAE: the largest mean absolute difference (0-255, over 64x64 RGB thumbnails) a result may have from its reference. Calibrated 2026-12-15:
// Apple Metal's broken results 29-167 from the good ones (the empty green cutout 29.1, where correlation still said 0.86); correct pose
// results 0.8-3.3; the same good results on NVIDIA (RTX 2060, D3D12) vs Apple M6 (Metal) < 0.01 (max 1 level). Limit 5.
const REF_MAE = +(process.env.REF_MAE || 5);

// BS=1: run on a BrowserStack session instead of the local Chrome (browserstack.js; BS_OS 'OS X' (default, Apple Silicon GPU) or 'Windows',
// BS_OS_VERSION, BS_NAME; BS_LOCAL_ID = a running BrowserStackLocal's --local-identifier, for a localhost STUDIO_URL). A fresh profile every session, so every model downloads again: the drive prints each example's time.
const BS = process.env.BS === '1';
let browser = null;
(async () => {
  let context;
  if (BS) {
    browser = await require('./browserstack').connect({ os: process.env.BS_OS, osVersion: process.env.BS_OS_VERSION, name: process.env.BS_NAME || 'site examples',
      local: !!process.env.BS_LOCAL_ID, localIdentifier: process.env.BS_LOCAL_ID });
    context = await browser.newContext({ viewport: { width: 1600, height: 900 } });
  } else {
    context = await chromium.launchPersistentContext(path.join(OUT, 'site-profile'), {
      executablePath: CHROME, headless: true, viewport: { width: 1600, height: 900 },
      args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-webgpu-developer-features'],
    });
  }
  const page = context.pages()[0] || await context.newPage();
  // Every result file the page turns into a blob URL is kept, so each run's pictures can be decoded: a run that "ends" with a file nobody can
  // open is a failure (2026-11-20: the live site's Save Image PNGs had a broken deflate stream and the drive still said PASS).
  await page.addInitScript(require('./worker-blobs'));
  await page.addInitScript(() => {
    window.__resultBlobs ??= [];
    const make = URL.createObjectURL;
    URL.createObjectURL = function (b) { const u = make.call(URL, b); if (b instanceof Blob) window.__resultBlobs.push(b); return u; };
  });
  if (process.env.MODEL_MEMORY_GB !== undefined) await page.addInitScript(gb => {
    try { const s = JSON.parse(localStorage.getItem('spawngen.settings') || '{}'); s.ModelMemoryGb = gb; localStorage.setItem('spawngen.settings', JSON.stringify(s)); } catch (e) { }
  }, parseFloat(process.env.MODEL_MEMORY_GB));
  // every result must decode, must not be one flat colour, and an animated one must show no latent grid in any sampled frame (result-checks.js;
  // createImageBitmap alone sees only a clip's first frame: TJ's 2026-12-13 LTX clip was garbage from frame 56 and would have passed)
  const { checkResultBlobs } = require('./result-checks');
  const GRID_STEP = +(process.env.GRID_STEP || 8), GRID_LIMIT = +(process.env.GRID_LIMIT || 0.10);
  const undecodable = async from => page.evaluate(
    `(${checkResultBlobs.toString()})({ blobs: window.__resultBlobs.slice(${from}), step: ${GRID_STEP}, limit: ${GRID_LIMIT} })`);
  let problems = [];
  // With NODETIMES=1 the page opens with ?nodetimes=1 and prints each stage a node reports: the last ones are shown after a failed example
  // (which stage a lost device or a missing file hit), with the engine's [gpu] and [models] lines.
  let trace = [];
  // HEAP=1: the page opens with ?heap=1 and prints a [heap] line for each node that brings tensors into the .NET heap (PLANS S5: none should)
  let heap = [];
  // ML's model downloader reports storage-quota evictions ([ModelDownload] ... freed M bytes ... resuming): always shown
  page.on('console', m => { if (/^\[ModelDownload\]/.test(m.text())) console.log('    ' + m.text().slice(0, 220)); });
  page.on('console', m => { const t = m.text(); if (m.type() === 'error') problems.push(t.slice(0, 300)); if (/^\[(stage|gpu|models)\]/.test(t)) trace.push(t.slice(0, 220)); if (/^\[heap\]/.test(t)) heap.push(t.slice(0, 220)); });
  page.on('pageerror', e => problems.push('PAGEERROR ' + e.message.slice(0, 300)));
  // a page that stops answering (FLUX.2 on a BrowserStack M2, once in 8 runs, 2026-12-27): when it did, for how long, and the last lines it wrote before
  const lastLines = []; page.on('console', m => { lastLines.push(`${new Date().toISOString().slice(11, 19)} ${m.text().slice(0, 160)}`); if (lastLines.length > 12) lastLines.shift(); });
  page.on('crash', () => console.log('    THE PAGE CRASHED'));
  const answers = (ms = 10000) => Promise.race([page.evaluate(() => Math.round(performance.now() / 1000)).catch(e => 'an error: ' + String(e.message).split('\n')[0].slice(0, 120)), new Promise(f => setTimeout(() => f(null), ms))]);
  await page.goto(URL); await page.waitForSelector('canvas'); await page.waitForTimeout(4000);
  // the WebGPU adapter says "apple" on a Mac; the WebGL renderer names the chip (BrowserStack hands out M4 or M6 at random, and they differ)
  const adapter = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    let gl = ''; try { const c = document.createElement('canvas').getContext('webgl2'); const e = c && c.getExtension('WEBGL_debug_renderer_info'); gl = e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : ''; } catch (x) { }
    return (a ? `${a.info.vendor} ${a.info.architecture || ''} ${a.info.description} ${a.info.backend || ''}` : 'none') + (gl ? ` | WebGL: ${gl}` : '');
  });
  console.log('ADAPTER ' + adapter + ' | ' + URL);
  await page.click('button:has-text("Examples")'); await page.waitForSelector('.menu');
  const labels = (await page.locator('.menu li').allTextContents()).map(s => s.trim()).filter(s => !/Starter/.test(s));
  await page.keyboard.press('Escape'); await page.mouse.click(800, 860);
  const read = async (sel, t = 120000) => (await page.locator(sel).first().textContent({ timeout: t }).catch(() => null)) ?? '';
  const runs = async () => parseInt(((await read('.toolbar')).match(/History \((\d+)\)/) || [])[1] || '0', 10);
  const results = [];
  const passes = parseInt(process.env.PASSES || '1', 10);
  for (let pass = 1; pass <= passes; pass++)
  for (const [i, label] of labels.entries()) {
    if (process.env.ONLY && !process.env.ONLY.split('|').some(o => label.includes(o))) continue;
    problems = []; trace = []; heap = [];
    await page.click('button:has-text("Examples")'); await page.waitForSelector('.menu');
    await page.locator('.menu li', { hasText: label }).first().click(); await page.waitForTimeout(2000);
    // a later pass: the cached node results go (the loaded models stay), so the workflow really runs again and shows what was still loaded
    if (pass > 1) await page.evaluate(() => window.spawngenForgetResults && window.spawngenForgetResults());
    const before = await runs(), t0 = Date.now(), blobsBefore = await page.evaluate(() => window.__resultBlobs.length);
    await page.click('button:has-text("Queue")');
    let outcome = 'timed out', detail = '', toasts = new Set();
    while (Date.now() - t0 < MAX) {
      await page.waitForTimeout(2000);
      const asked = Date.now(), alive = await answers();
      if (alive === null || typeof alive === 'string' || Date.now() - asked > 8000) console.log(`    [page] at ${Math.round((asked - t0) / 1000)} s: ${alive === null ? 'no answer within 10 s' : typeof alive === 'string' ? alive : `answered after ${((Date.now() - asked) / 1000).toFixed(1)} s`}`);
      const toast = await read('.toast', 300);
      if (toast) toasts.add(toast.slice(0, 200));
      const status = await read('.status', 20000);
      if (/fail|error|could not|not supported|needs|cannot/i.test(toast) && !/Running/.test(status)) { outcome = 'ERROR'; detail = toast; break; }
      // an empty status line = the page did not answer in time, not that the run is over (2026-12-30: a clip was taken for the next example's)
      if (status.trim() && (await runs()) > before && !/Running|Queued/.test(status)) { outcome = 'ran'; break; }
    }
    const secs = Math.round((Date.now() - t0) / 1000);
    if (outcome === 'timed out') console.log(`    [page] timed out; now it ${await answers() === null ? 'does NOT answer' : 'answers'}. Its last lines:\n      ` + lastLines.join('\n      '));
    const slug = label.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
    if (outcome === 'ran') {
      await page.waitForTimeout(1500);
      // as many result pictures as the known-good run had must be in the page (up to 60 s): one that comes later would be compared as the next example's
      const due = REFERENCE_DIR && fs.existsSync(REFERENCE_DIR) ? fs.readdirSync(REFERENCE_DIR).filter(f => f.replace(/-\d+\.\w+$/, '') === slug).length : 0, have = () => page.evaluate(from => window.__resultBlobs.slice(from).filter(b => /^image\//.test(b.type)).length, blobsBefore);
      const from = Date.now(); while (await have() < due && Date.now() - from < 60000) await page.waitForTimeout(500);
      if (await have() < due) problems.push(`NO RESULT: ${await have()} of ${due} result pictures are in the page`); else if (Date.now() - from > 1000) console.log(`    [page] the result came ${((Date.now() - from) / 1000).toFixed(1)} s after the run's end`);
    }
    if (outcome === 'ran') { for (const bad of await undecodable(blobsBefore)) problems.push('BAD RESULT ' + bad); }
    // Every result picture is saved as <RESULTS_DIR>/<example slug>-<n>.<ext>, and with REFERENCE_DIR each is compared with the same file
    // from a known-good run: a fixed seed gives nearly the same picture on any GPU, so the 64x64 grey thumbnails of result and reference must
    // be close: mean absolute difference of their 64x64 RGB thumbnails at most REF_MAE (correlation is printed alongside). 2026-12-15: on Apple Metal (BrowserStack) the live site made noise for nearly every example and the
    // drive still said PASS, because "decodes and is not one flat colour" lets noise through. Animated results compare their first frame.
    if (outcome === 'ran') {
      const files = await page.evaluate(async from => Promise.all(window.__resultBlobs.slice(from).filter(b => /^image\//.test(b.type)).map(async b => {
        const bytes = new Uint8Array(await b.arrayBuffer()); let s = '';
        for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
        return { type: b.type, data: btoa(s) };
      })), blobsBefore);
      fs.mkdirSync(RESULTS_DIR, { recursive: true });
      for (const [k, f] of files.entries()) {
        const name = `${slug}-${k + 1}.${f.type.split('/')[1]}`;
        fs.writeFileSync(path.join(RESULTS_DIR, name), Buffer.from(f.data, 'base64'));
        if (!REFERENCE_DIR || !fs.existsSync(path.join(REFERENCE_DIR, name))) continue;
        const ref = fs.readFileSync(path.join(REFERENCE_DIR, name)).toString('base64');
        const r = await page.evaluate(async ({ a, b, type }) => {
          const rgb = async b64 => {
            const blob = new Blob([Uint8Array.from(atob(b64), c => c.charCodeAt(0))], { type });
            const bmp = await createImageBitmap(blob); const c = new OffscreenCanvas(64, 64), g = c.getContext('2d');
            g.drawImage(bmp, 0, 0, 64, 64); bmp.close(); const d = g.getImageData(0, 0, 64, 64).data, v = new Float64Array(64 * 64 * 3);
            for (let i = 0; i < 64 * 64; i++) { v[i * 3] = d[i * 4]; v[i * 3 + 1] = d[i * 4 + 1]; v[i * 3 + 2] = d[i * 4 + 2]; }
            return v;
          };
          const x = await rgb(a), y = await rgb(b); let mx = 0, my = 0, mae = 0;
          for (let i = 0; i < x.length; i++) { mx += x[i]; my += y[i]; mae += Math.abs(x[i] - y[i]); } mx /= x.length; my /= y.length; mae /= x.length;
          let sxy = 0, sxx = 0, syy = 0;
          for (let i = 0; i < x.length; i++) { const p = x[i] - mx, q = y[i] - my; sxy += p * q; sxx += p * p; syy += q * q; }
          return { corr: sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : (sxx === syy ? 1 : 0), mae };
        }, { a: f.data, b: ref, type: f.type });
        console.log(`  reference ${name}: mean difference ${r.mae.toFixed(1)} (0-255), correlation ${r.corr.toFixed(3)}`);
        if (r.mae > REF_MAE) problems.push(`BAD RESULT ${name} does not match the reference (mean difference ${r.mae.toFixed(1)} > ${REF_MAE}, correlation ${r.corr.toFixed(3)})`);
      }
    }
    const shot = path.join(OUT, `site-ex-${i + 1}.png`);
    await page.screenshot({ path: shot }).catch(() => {});
    const errs = problems.filter(p => !/powerPreference/.test(p));
    results.push({ label, outcome, secs, detail, toasts: [...toasts].slice(0, 4), errors: errs.slice(0, 4), shot: path.basename(shot) });
    // the engine's own word on the backend it opened (printed when it opens one: the first example, and after a device loss)
    for (const l of trace.filter(t => t.startsWith('[gpu] backend'))) console.log('    ' + l);
    if (process.env.MODEL_MEMORY_GB !== undefined) for (const l of trace.filter(t => t.startsWith('[models] ') && !/^\[models\] (cache limit|no cache limit|streaming|fetch|download)/.test(t))) console.log('    ' + l);
    console.log(`${outcome === 'ran' && errs.length === 0 ? 'PASS' : 'FAIL'} ${passes > 1 ? 'pass ' + pass + ' ' : ''}${label}: ${outcome} in ${secs} s${detail ? ' | ' + detail : ''}${errs.length ? ' | browser errors: ' + errs.join(' || ') : ''} (${path.basename(shot)})`);
    for (const l of heap) console.log('    ' + l);
    results[results.length - 1].heap = heap.slice();
    if (outcome !== 'ran' || errs.length) for (const l of trace.slice(-14)) console.log('    ' + l);
    else if (process.env.TRACE === '1') for (const l of trace) console.log('    ' + l);   // every stage and node time of a good run
  }
  fs.writeFileSync(path.join(OUT, 'site-examples.json'), JSON.stringify({ url: URL, adapter, results }, null, 1));
  const allOk = results.every(r => r.outcome === 'ran' && r.errors.length === 0);
  if (BS) await require('./browserstack').markSession(page, allOk, `${results.filter(r => r.outcome === 'ran' && !r.errors.length).length} of ${results.length} examples ran clean`);
  await context.close();
  if (browser) await browser.close();
  process.exit(allOk ? 0 : 1);
})().catch(async e => {
  console.error('SCRIPT ERROR', BS ? require('./browserstack').mask(e && e.stack || e) : e);
  if (browser) await browser.close().catch(() => {});
  process.exit(2);
});
