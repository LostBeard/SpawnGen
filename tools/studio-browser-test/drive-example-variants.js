// The Examples with settings other than their defaults (TJ, 2026-12-07: "What is the point in offering options when changing from defaults
// breaks so easily? ... our testing harness is not testing non-defaults"). example-variants.json (made by ExampleVariantsTests from the node
// registry: every option of every choice widget and switch once, plus example-variants-large.json's large settings) drives it: per variant
// the Example is opened from the menu (so its pictures load as a visitor's do), the varied prompt is loaded over it, Queue, wait, and every
// result file must decode. Installed Chrome, real GPU, persistent profile PROFILE (default out/site-profile, drive-site-examples' own).
// STUDIO_URL (default http://localhost:5300/, a local publish), ONLY (substrings of the variant or example name, | separated), KEEP_TABS=1 (keep every variant's tab open), LARGE=0 (skip
// the large ones) / LARGE=only, MAX_MINUTES per variant (30). Writes out/example-variants-result.json; exit 1 when any variant failed.
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const BASE = process.env.STUDIO_URL || 'http://localhost:5300/';
// NODETIMES=1: the page opens with ?nodetimes=1 and the last stage lines are printed for a failed variant (which stage a lost device hit)
// NO_WARMUP=1: ?warmcodecs=off (no idle encoder warm-up: the control)
// EXTRA_QUERY: more switches for the page (e.g. unetprofile=1)
const QUERY = [process.env.NODETIMES === '1' ? 'nodetimes=1' : '', process.env.NO_WARMUP === '1' ? 'warmcodecs=off' : '', process.env.EXTRA_QUERY || ''].filter(Boolean).join('&');
const URL = QUERY ? BASE + (BASE.includes('?') ? '&' : '?') + QUERY : BASE;
const BS = process.env.BS === '1';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const MAX = parseInt(process.env.MAX_MINUTES || '30', 10) * 60000;
const EXAMPLES = path.join(__dirname, '..', '..', 'src', 'SpawnGen.Studio', 'wwwroot', 'examples');
const all = JSON.parse(fs.readFileSync(path.join(__dirname, 'example-variants.json'), 'utf8')).variants;
// EXAMPLE + SET (JSON: node id -> input -> value): one ad-hoc variant instead of the file (to find where a setting starts to fail)
// SET may be a JSON array of sets: each runs in turn in the same page (a second run shows what the first left warm)
if (process.env.SET) { const exName = JSON.parse(fs.readFileSync(path.join(__dirname, '..', '..', 'src', 'SpawnGen.Studio', 'wwwroot', 'examples', 'index.json'), 'utf8')).find(e => e.file === process.env.EXAMPLE).name; const sets = [].concat(JSON.parse(process.env.SET)); all.splice(0, all.length, ...sets.map(set => ({ example: process.env.EXAMPLE, example_name: exName, name: 'ad hoc ' + JSON.stringify(set), set }))); }
// QUERY_SEQUENCE='a=0|a=1|...': every variant runs once per entry, the page reloaded with that entry added to the query first (an A/B in
// ONE browser: on BrowserStack each session is another machine, M4 or M6 at random)
const SEQ = process.env.QUERY_SEQUENCE ? process.env.QUERY_SEQUENCE.split('|') : null;
const variants0 = all.filter(v => {
  const large = v.name.startsWith('large: ');
  if (process.env.LARGE === '0' && large) return false;
  if (process.env.LARGE === 'only' && !large) return false;
  return !process.env.ONLY || process.env.ONLY.split('|').some(o => v.name.includes(o) || v.example_name.includes(o));
});
const variants = SEQ ? SEQ.flatMap(q => variants0.map(v => ({ ...v, query: q, name: q + ' ' + v.name }))) : variants0;

(async () => {
  // CLEAR_GPU_CACHE=1: Chrome keeps compiled WebGPU pipelines on disk per profile (Dawn's cache, keyed by the WGSL; Geordi 2026-12-07), so a
  // 'first use' in a long-lived profile is often a cache hit: removed here for honest cold timings (the models stay)
  if (process.env.CLEAR_GPU_CACHE === '1') for (const d of ['DawnWebGPUCache', 'DawnGraphiteCache', 'GPUCache']) fs.rmSync(path.join(process.env.PROFILE || path.join(OUT, 'site-profile'), 'Default', d), { recursive: true, force: true });
  // BS=1: a BrowserStack session (browserstack.js; BS_OS, BS_OS_VERSION, BS_NAME, BS_LOCAL_ID for a localhost STUDIO_URL), as in drive-site-examples
  let browser = null, context;
  if (BS) {
    browser = await require('./browserstack').connect({ os: process.env.BS_OS, osVersion: process.env.BS_OS_VERSION, name: process.env.BS_NAME || 'example variants',
      local: !!process.env.BS_LOCAL_ID, localIdentifier: process.env.BS_LOCAL_ID });
    context = await browser.newContext({ viewport: { width: 1600, height: 900 } });
  } else {
    // the site drive's profile by default: its origins' models are already downloaded
    context = await chromium.launchPersistentContext(process.env.PROFILE || path.join(OUT, 'site-profile'), {
      executablePath: CHROME, headless: true, viewport: { width: 1600, height: 900 },
      args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-webgpu-developer-features'],
    });
  }
  const page = context.pages()[0] || await context.newPage();
  await page.addInitScript(require('./worker-blobs'));
  await page.addInitScript(() => {
    window.__resultBlobs ??= [];
    // Main-thread blocks (TJ 2026-12-10: Chrome's "Page Unresponsive" during LTX 1024x768 x 257; a headless drive never shows that dialog):
    // every long task of 1 s or more is kept and printed as '[longtask] <ms>'; the drive fails a variant above LONGTASK_FAIL_MS
    window.__longTasks = [];
    try {
      new PerformanceObserver(list => {
        for (const e of list.getEntries()) if (e.duration >= 1000) { window.__longTasks.push(Math.round(e.duration)); console.log('[longtask] ' + Math.round(e.duration) + ' ms'); }
      }).observe({ type: 'longtask', buffered: true });
    } catch (e) { console.log('[longtask] observer unavailable: ' + e.message); }
    const orig = URL.createObjectURL;
    URL.createObjectURL = function (b) { if (b instanceof Blob) window.__resultBlobs.push(b); return orig.apply(this, arguments); };
  });
  let problems = [];
  let trace = [];
  // NODETIMES=1: the engine prints one '[nodetimes] run: N ms (execution_...)' line per finished prompt, also one that ran nothing new
  let runsLogged = 0, lastRunMs = -1;
  // TRACE_UNTIL=<regex>: a console line matching it ends a TRACE recording early (keeps the trace to the part that matters)
  let traceUntilSeen = false;
  if (process.env.TRACE_UNTIL) { const until = new RegExp(process.env.TRACE_UNTIL); page.on('console', m => { if (until.test(m.text())) traceUntilSeen = true; }); }
  page.on('console', m => { if (/^\[nodetimes\] run: .*\(execution_/.test(m.text())) { runsLogged++; lastRunMs = +(m.text().match(/run: (\d+) ms/) || [])[1]; } });
  // NODETIMES=1: every console line goes to out/variants-console.log too (a failure's whole stack)
  if (process.env.NODETIMES === '1') { fs.writeFileSync(path.join(OUT, 'variants-console.log'), ''); page.on('console', m => fs.appendFileSync(path.join(OUT, 'variants-console.log'), new Date().toISOString().slice(11, 23) + ' ' + m.type() + ' ' + m.text() + String.fromCharCode(10))); }
  page.on('console', m => { const t = m.text(); if (m.type() === 'error') problems.push(t.slice(0, 300)); if (/^\[(stage|gpu|models|nodetimes)\]|LTX-Video:/.test(t)) trace.push(new Date().toISOString().slice(11, 19) + ' ' + t.slice(0, 220)); });
  page.on('pageerror', e => problems.push('PAGEERROR ' + e.message.slice(0, 300)));
  // GPU_COUNT=1: counts the page's WebGPU calls (device create*, queue writeBuffer / submit, pass setBindGroup / dispatchWorkgroups) and
  // prints the counts since the last snapshot after every '[unetwall] call' line ([gpucount] lines; Tuvok 2026-12-11: UNet call 1's 1.7 s
  // of host time)
  if (process.env.GPU_COUNT === '1') await page.addInitScript(() => {
    if (!self.GPUDevice) return;
    const counts = {}, last = {};
    const wrap = (proto, names, prefix) => { for (const n of names) { const f = proto && proto[n]; if (typeof f !== 'function') continue;
      proto[n] = function (...a) { counts[prefix + n] = (counts[prefix + n] || 0) + 1; return f.apply(this, a); }; } };
    wrap(GPUDevice.prototype, ['createBindGroup', 'createBuffer', 'createBindGroupLayout', 'createPipelineLayout', 'createComputePipeline',
      'createComputePipelineAsync', 'createShaderModule', 'createCommandEncoder'], '');
    wrap(self.GPUQueue && GPUQueue.prototype, ['writeBuffer', 'submit', 'onSubmittedWorkDone'], 'queue.');
    wrap(self.GPUComputePassEncoder && GPUComputePassEncoder.prototype, ['setBindGroup', 'setPipeline', 'dispatchWorkgroups'], 'pass.');
    wrap(self.GPUCommandEncoder && GPUCommandEncoder.prototype, ['beginComputePass', 'copyBufferToBuffer', 'clearBuffer'], 'enc.');
    wrap(self.GPUBuffer && GPUBuffer.prototype, ['mapAsync', 'destroy'], 'buffer.');
    const log = console.log;
    console.log = function (...a) {
      log.apply(console, a);
      if (typeof a[0] === 'string' && a[0].startsWith('[nodetimes] node')) Object.assign(last, counts);   // a node finished: count afresh
      if (typeof a[0] === 'string' && a[0].startsWith('[unetwall] call')) {
        const d = Object.keys(counts).sort().map(k => k + ' ' + (counts[k] - (last[k] || 0))).filter(x => !x.endsWith(' 0'));
        Object.assign(last, counts);
        log.call(console, '[gpucount] ' + a[0].slice(11, 20).trim() + ': ' + d.join(', '));
        // SpawnDev.ILGPU's bind-group cache: the last miss's key and the miss count (Data 2026-12-11: arena offsets vs buffer ids)
        const plan = self.ilgpuWebGPUPlan;
        if (plan) log.call(console, '[bgcache] ' + a[0].slice(11, 20).trim() + ': misses ' + plan.bgMisses + ', last key ' + JSON.stringify(plan.bgLastKey));
        if (plan) log.call(console, '[deferred] ' + a[0].slice(11, 20).trim() + ': pipelines ' + plan.deferredPipelines + ', batches ' + plan.deferredBatches
          + (plan.deferredPipelines && plan.deferredLabels ? ', labels ' + JSON.stringify(plan.deferredLabels) : ''));
        // Data's bind-group trace (SpawnDev.ILGPU 5.4.73): on after call 2; the miss keys of call 3, then of call 4, each printed and cleared
        const callNo = +(a[0].match(/^\[unetwall\] call (\d+)/) || [])[1];
        if (plan && callNo === 2) { plan.bgTrace = true; if (plan.bgMissKeys) plan.bgMissKeys.length = 0; }
        if (plan && (callNo === 3 || callNo === 4) && plan.bgMissKeys) {
          log.call(console, '[bgtrace] call ' + callNo + ' ' + plan.bgMissKeys.length + ' keys: ' + JSON.stringify(plan.bgMissKeys));
          plan.bgMissKeys.length = 0;
          if (callNo === 4) plan.bgTrace = false;
        }
      }
    };
  });
  const urlFor = q => q ? URL + (URL.includes('?') ? '&' : '?') + q : URL;
  let currentQuery = SEQ ? SEQ[0] : '';
  await page.goto(urlFor(currentQuery)); await page.waitForSelector('canvas'); await page.waitForTimeout(4000);
  const adapter = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    let gl = ''; try { const c = document.createElement('canvas').getContext('webgl2'); const e = c && c.getExtension('WEBGL_debug_renderer_info'); gl = e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : ''; } catch (x) { }
    return (a ? `${a.info.vendor} ${a.info.description} ${a.info.backend || ''}` : 'none') + (gl ? ` | WebGL: ${gl}` : '');
  });
  console.log(`ADAPTER ${adapter} | ${URL} | ${variants.length} of ${all.length} variants${SEQ ? ' (x' + SEQ.length + ' queries)' : ''}`);
  const read = async (sel, t = 120000) => (await page.locator(sel).first().textContent({ timeout: t }).catch(() => null)) ?? '';
  const runs = async () => parseInt(((await read('.toolbar')).match(/History \((\d+)\)/) || [])[1] || '0', 10);
  // every result picture must decode, and must not be one flat colour (a NaN or an all-zero latent decodes to a black picture that opens fine).
  // An ANIMATED result (WebP, GIF, APNG) is checked frame by frame: createImageBitmap gives only its first frame, so TJ's 2026-12-13 LTX clip
  // (good for 48 frames, then a flat latent grid) would have passed. Every GRID_STEP-th frame (default 8) and the last are decoded with
  // ImageDecoder at full size and scored: the grid score folds the frame by a latent pixel's period (32 and 64 px for LTX, before and after its
  // x2 latent upscaler) and divides the folded cell's variance by the frame's; natural frames ~0.01-0.04, TJ's grid frames ~0.9
  // (tests/SpawnGen.Nodes.Tests/VideoQuality.cs computes the same score in C#; fixtures from TJ's clip). Above GRID_LIMIT (0.10) fails.
  const GRID_STEP = +(process.env.GRID_STEP || 8), GRID_LIMIT = +(process.env.GRID_LIMIT || 0.10);
  const { checkResultBlobs } = require('./result-checks');
  // (a string expression: Playwright runs it through the debugger protocol, so the page's CSP cannot refuse it as eval)
  const undecodable = async from => page.evaluate(
    `(${checkResultBlobs.toString()})({ blobs: window.__resultBlobs.slice(${from}), step: ${GRID_STEP}, limit: ${GRID_LIMIT} })`);
  // KEEP_RESULTS=1: each variant's result pictures are also written to out/results/variant-N-i.<ext>, to look at (a change that is not
  // bit-identical, 2026-12-08); the folder is emptied at the start of the drive
  const RESULTS = path.join(OUT, 'results');
  if (process.env.KEEP_RESULTS === '1') { fs.rmSync(RESULTS, { recursive: true, force: true }); fs.mkdirSync(RESULTS, { recursive: true }); }
  const keep = async (from, n) => {
    const files = await page.evaluate(async from => Promise.all(window.__resultBlobs.slice(from).filter(b => /^image\//.test(b.type)).map(async b => {
      const bytes = new Uint8Array(await b.arrayBuffer());
      let s = ''; for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
      return { type: b.type, data: btoa(s) };
    })), from);
    files.forEach((f, i) => fs.writeFileSync(path.join(RESULTS, `variant-${n}-${i + 1}.${f.type.split('/')[1]}`), Buffer.from(f.data, 'base64')));
  };
  const results = [];
  for (const [n, v] of variants.entries()) {
    if (SEQ && v.query !== currentQuery) {
      currentQuery = v.query;
      console.log(`  reload with ${currentQuery}`);
      if (process.env.NODETIMES === '1') fs.appendFileSync(path.join(OUT, 'variants-console.log'), `=== QUERY ${currentQuery}` + String.fromCharCode(10));
      await page.goto(urlFor(currentQuery)); await page.waitForSelector('canvas'); await page.waitForTimeout(4000);
    }
    problems = []; trace = [];
    // the Example from the menu: its pictures go into the input store as a visitor's do
    await page.click('button:has-text("Examples")'); await page.waitForSelector('.menu');
    await page.locator('.menu li', { hasText: v.example_name }).first().click(); await page.waitForTimeout(1500);
    // then the varied prompt over it
    const prompt = JSON.parse(fs.readFileSync(path.join(EXAMPLES, v.example), 'utf8'));
    for (const [id, inputs] of Object.entries(v.set)) Object.assign(prompt[id].inputs, inputs);
    // a new file name each time: a file input given the same file again may fire no change, and the page then queues what it had (2026-12-07)
    const file = path.join(OUT, 'variant-prompt-' + (n + 1) + '.json');
    fs.writeFileSync(file, JSON.stringify(prompt));
    await page.setInputFiles('input[accept=".json,.png"]', file);
    await page.waitForTimeout(1500);
    const before = await runs(), t0 = Date.now(), blobsBefore = await page.evaluate(() => window.__resultBlobs.length);
    const loggedBefore = runsLogged;
    // IDLE_SECONDS: time between opening the workflow and Queue, as a person reading the page gives (the page prepares encoders meanwhile)
    if (process.env.IDLE_SECONDS) await page.waitForTimeout(parseFloat(process.env.IDLE_SECONDS) * 1000);
    if (process.env.SHOT_BEFORE === '1') await page.screenshot({ path: path.join(OUT, 'variant-before-' + (n + 1) + '.png') });
    // CPU_PROFILE=<variant number, 1-based>: that variant's run is sampled by V8's profiler through CDP (CPU_PROFILE_US sampling interval,
    // default 5000 us) and saved as out/variant-N.cpuprofile, for a main-thread block's cause (Tuvok 2026-12-10: WebGPU calls vs .NET frames)
    let cdp = null;
    if (+process.env.CPU_PROFILE === n + 1) {
      cdp = await page.context().newCDPSession(page);
      await cdp.send('Profiler.enable');
      await cdp.send('Profiler.setSamplingInterval', { interval: +(process.env.CPU_PROFILE_US || 5000) });
      await cdp.send('Profiler.start');
      console.log('  cpu profile started at ' + new Date().toISOString().slice(11, 23));
    }
    // TRACE=<variant number, 1-based>: a Chrome trace of that variant's run through CDP (every process, the GPU process included), with
    // TRACE_CATEGORIES (default gpu, dawn and the GPU process's disabled-by-default ones), saved as out/variant-N.trace.json for
    // chrome://tracing or Perfetto; TRACE_UNTIL ends it early (Tuvok 2026-12-11: what the first UNet call waits ~4 s on outside any kernel)
    let traceCdp = null;
    const stopTrace = async () => {
      if (!traceCdp) return;
      const done = new Promise(resolve => traceCdp.once('Tracing.tracingComplete', resolve));
      await traceCdp.send('Tracing.end');
      const { stream } = await done;
      const file = path.join(OUT, 'variant-' + (n + 1) + '.trace.json');
      const out = fs.openSync(file, 'w');
      for (;;) { const chunk = await traceCdp.send('IO.read', { handle: stream, size: 1 << 20 }); fs.writeSync(out, chunk.base64Encoded ? Buffer.from(chunk.data, 'base64') : chunk.data); if (chunk.eof) break; }
      fs.closeSync(out);
      await traceCdp.send('IO.close', { handle: stream });
      console.log('  trace saved: ' + file + ' (' + Math.round(fs.statSync(file).size / 1048576) + ' MB) at ' + new Date().toISOString().slice(11, 23));
      await traceCdp.detach(); traceCdp = null;
    };
    if (+process.env.TRACE === n + 1) {
      traceCdp = await page.context().newCDPSession(page);
      const categories = (process.env.TRACE_CATEGORIES || 'gpu,dawn,disabled-by-default-gpu.dawn,disabled-by-default-gpu.service,disabled-by-default-gpu.device,toplevel,v8').split(',');
      await traceCdp.send('Tracing.start', { transferMode: 'ReturnAsStream', traceConfig: { recordMode: 'recordContinuously', includedCategories: categories } });
      traceUntilSeen = false;
      console.log('  trace started at ' + new Date().toISOString().slice(11, 23) + ': ' + categories.join(','));
    }
    await page.click('button:has-text("Queue")');
    let outcome = 'timed out', detail = '', lastStatus = '';
    while (Date.now() - t0 < MAX) {
      await page.waitForTimeout(2000);
      if (traceCdp && traceUntilSeen) await stopTrace();
      const toast = await read('.toast', 300);
      const status = await read('.status');
      if (status && status !== lastStatus) { trace.push(new Date().toISOString().slice(11, 19) + ' status: ' + status.slice(0, 200)); lastStatus = status; }
      // an output left out of the run (its inputs do not validate) is a failure too, though the rest runs
      if (/Queued without the outputs/.test(toast)) { outcome = 'ERROR'; detail = toast.slice(0, 300); break; }
      if (/fail|error|could not|not supported|needs|cannot|exceeds/i.test(toast) && !/Running/.test(status)) { outcome = 'ERROR'; detail = toast.slice(0, process.env.NODETIMES === '1' ? 3000 : 300); break; }
      // finished: History grew, or (History keeps only the last 50 runs) new result files came and the status left Running
      const newResults = (await page.evaluate(() => window.__resultBlobs.length)) > blobsBefore;
      // a changed setting that makes nothing run again was not applied, or the node ignores it: a failure, not a pass
      if (runsLogged > loggedBefore && !newResults && (await runs()) <= before && lastRunMs >= 0 && lastRunMs < 20 && !/Running|Queued/.test(status)) { outcome = 'ERROR'; detail = 'the change ran nothing (all cached: ' + lastRunMs + ' ms)'; break; }
      // with NODETIMES=1 the run's own '[nodetimes] run:' line is the proof it finished: a blob alone is not (2026-12-10: LTX's progress
      // previews are blob URLs too, and a run frozen in a main-thread block was taken as done)
      const finished = process.env.NODETIMES === '1' ? runsLogged > loggedBefore : ((await runs()) > before || newResults || runsLogged > loggedBefore);
      if (finished && !/Running|Queued/.test(status)) { outcome = 'ran'; break; }
    }
    await stopTrace();
    if (cdp) {
      const { profile } = await cdp.send('Profiler.stop');
      const file = path.join(OUT, 'variant-' + (n + 1) + '.cpuprofile');
      fs.writeFileSync(file, JSON.stringify(profile));
      console.log('  cpu profile saved: ' + file + ' (' + profile.samples.length + ' samples)');
      await cdp.detach();
    }
    const secs = Math.round((Date.now() - t0) / 1000);
    if (outcome === 'ran') { await page.waitForTimeout(1500); for (const bad of await undecodable(blobsBefore)) problems.push('BAD RESULT ' + bad); }
    // the page's main thread must not be blocked longer than LONGTASK_FAIL_MS (default 5000: Chrome shows "Page Unresponsive" after a few seconds)
    const longTasks = await page.evaluate(() => window.__longTasks.splice(0));
    if (longTasks.length) {
      const worst = Math.max(...longTasks), limit = +(process.env.LONGTASK_FAIL_MS || 5000);
      console.log(`  main thread: ${longTasks.length} long tasks >= 1 s, worst ${worst} ms, total ${longTasks.reduce((a, b) => a + b, 0)} ms`);
      if (worst > limit) problems.push(`MAIN THREAD BLOCKED ${worst} ms (limit ${limit}; ${longTasks.length} long tasks >= 1 s)`);
    }
    if (outcome === 'ran' && process.env.KEEP_RESULTS === '1') await keep(blobsBefore, n + 1);
    // a flat picture that is ComfyUI's own result is not a failure (each entry says where that is recorded)
    const FLAT_IS_COMFYUI = { 'KSampler.scheduler = "ddim_uniform"': 'one ddim_uniform step starts at the lowest noise level, as in ComfyUI (SamplingSetupTests)',
      'KSampler.scheduler = "kl_optimal"': 'one kl_optimal step divides by zero (NaN, a black picture), as ComfyUI does (Schedulers.KlOptimal, measured)' };
    if (FLAT_IS_COMFYUI[v.name] && v.example.includes('sd-turbo')) problems = problems.filter(p => !/one flat colour/.test(p));
    const errs = problems.filter(p => !/powerPreference|status of 404/.test(p));
    const ok = outcome === 'ran' && errs.length === 0;
    const shot = `variant-${n + 1}.png`;
    if (!ok) await page.screenshot({ path: path.join(OUT, shot) }).catch(() => {});
    results.push({ example: v.example_name, variant: v.name, outcome, secs, detail, errors: errs.slice(0, 4), shot: ok ? null : shot });
    if (!ok) for (const l of trace.slice(-30)) console.log('    ' + l);
    console.log(`${ok ? 'PASS' : 'FAIL'} ${v.example_name} | ${v.name}: ${outcome} in ${secs} s${detail ? ' | ' + detail : ''}${errs.length ? ' | ' + errs.slice(0, 2).join(' || ') : ''}`);
    fs.writeFileSync(path.join(OUT, 'example-variants-result.json'), JSON.stringify({ url: URL, adapter, results }, null, 1));
    // each variant on its own: close the tabs it opened (2026-12-07: with every variant's tab kept open, the 51st prompt never finished,
    // while the same variant alone ran in 31 s; KEEP_TABS=1 keeps them, to reproduce that)
    if (process.env.KEEP_TABS !== '1')
      while (await page.locator('.tabs .tab').count() > 1) await page.locator('.tabs .tab button[title="Close this workflow"]').first().click();
  }
  const failed = results.filter(r => !(r.outcome === 'ran' && r.errors.length === 0));
  console.log(`${results.length - failed.length} of ${results.length} variants ran clean${failed.length ? '; FAILED: ' + failed.map(f => f.variant).join(' | ') : ''}`);
  for (const f of fs.readdirSync(OUT).filter(f => /^variant-prompt-\d+\.json$/.test(f))) fs.rmSync(path.join(OUT, f), { force: true });
  // console messages a long main-thread block held back arrive after it ends: give them time before the browser closes (2026-12-10: a 154 s
  // block at the end of a run lost every line of that run)
  await page.waitForTimeout(+(process.env.FLUSH_SECONDS || 15) * 1000);
  // AFTER_JS=<code>: evaluated in the page after every variant ran (a diagnostic step, e.g. Data's bind-group cache test 2026-12-12), its
  // time and result printed; AFTER_WAIT_S keeps the page open after it (for memory counters sampled from outside)
  if (process.env.AFTER_JS) {
    await page.waitForTimeout(+(process.env.AFTER_BEFORE_S || 10) * 1000);
    console.log('  after-js at ' + new Date().toISOString().slice(11, 23) + ': ' + process.env.AFTER_JS);
    try { console.log('  after-js result: ' + JSON.stringify(await page.evaluate(process.env.AFTER_JS))); } catch (e) { console.log('  after-js failed: ' + e.message); }
    await page.waitForTimeout(+(process.env.AFTER_WAIT_S || 20) * 1000);
    console.log('  after-js wait done at ' + new Date().toISOString().slice(11, 23));
  }
  if (BS) await require('./browserstack').markSession(page, !failed.length, `${results.length - failed.length} of ${results.length} variants ran clean`);
  await context.close();
  if (browser) await browser.close();
  process.exit(failed.length ? 1 : 0);
})().catch(e => { console.error('SCRIPT ERROR', BS ? require('./browserstack').mask(e && e.stack || e) : e); process.exit(2); });
