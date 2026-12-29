// Load Video in the real page, on the in-page engine (WebGPU): upload AV1 files ComfyUI's own SaveVideo wrote (tests/SpawnGen.Nodes.Tests/
// Fixtures/video: an MP4 with AAC sound, a WebM with Opus, a 10-bit MP4), Load Video -> Get Video Components -> Preview Image + Save Audio.
// Checks: every frame reaches the preview (24), the frames' mean matches ComfyUI's LoadVideo (from the fixture json, within 1/255: the preview
// is 8-bit), and the sound plays for as long as ComfyUI's (AAC through WebCodecs, Opus through SpawnDev.Codecs). The exact float parity is
// LoadVideoTests' job (desktop); this is the browser path end to end. SAME_PAGE=1 loads every file in one page (the later loads reuse the
// loader's kernels: Geordi's 1.1.18 fix; each load's time is printed, with Codecs' [loadvideo] stage split).
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const URL = process.env.STUDIO_URL || 'http://localhost:5307/';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FIX = path.join(__dirname, '..', '..', 'tests', 'SpawnGen.Nodes.Tests', 'Fixtures', 'video');
const REF = JSON.parse(fs.readFileSync(path.join(FIX, 'comfyui_loadvideo.json'), 'utf8')).files;
const FILES = (process.env.FILES || 'comfy_av1_mp4_aac.mp4|comfy_av1_webm_opus.webm|comfy_av1_mp4_10bit.mp4').split('|');

(async () => {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] });
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  const SAME = process.env.SAME_PAGE === '1';
  let page = null, problems = [];
  for (const file of FILES) {
    const ref = REF[file];
    const fresh = !page || !SAME;
    if (fresh) {
    if (page) await page.close();
    page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
    page.on('console', m => { if (m.type() === 'error') problems.push(m.text().slice(0, 300)); if (/^\[(loadvideo|warmup)\]/.test(m.text())) console.log('    ' + new Date().toISOString().slice(11, 19) + ' ' + m.text().slice(0, 300)); });
    page.on('pageerror', e => problems.push('PAGEERROR ' + e.message));
    await page.addInitScript(require('./worker-blobs'));
    await page.addInitScript(() => {
      window.__resultBlobs ??= [];
      const orig = URL.createObjectURL;
      URL.createObjectURL = function (b) { if (b instanceof Blob) window.__resultBlobs.push(b); return orig.apply(this, arguments); };
    });
    await page.goto(URL); await page.waitForSelector('canvas'); await page.waitForTimeout(3500);
    await page.selectOption('select.engine', { label: 'This browser (WebGPU)' });
    }
    problems = [];
    const blobsBefore = await page.evaluate(() => window.__resultBlobs.length);
    await page.setInputFiles('input[type=file][accept*=".mp4"]', path.join(FIX, file));
    await page.waitForTimeout(800);
    const wf = JSON.parse(fs.readFileSync(path.join(__dirname, 'load-video-workflow.json'), 'utf8'));
    wf.nodes[0].widgets_values = [file];
    if (!ref.audio_shape) { wf.nodes = wf.nodes.filter(x => x.id !== 4); wf.links = wf.links.filter(l => l[0] !== 3); wf.nodes[1].outputs[1].links = []; }
    const wfPath = path.join(OUT, 'load-video-workflow-run.json');
    fs.writeFileSync(wfPath, JSON.stringify(wf));
    await page.setInputFiles('input[accept=".json,.png"]', wfPath);
    await page.waitForTimeout(1200);
    const t0 = Date.now(); console.log(`  ${new Date().toISOString().slice(11, 19)} queue ${file}`);
    await page.locator('button:has-text("Queue")').click();
    for (let i = 0; i < 600; i++) { await page.waitForTimeout(500); if (i > 2 && !/Running|Queued/.test(await page.textContent('.status'))) break; }
    await page.waitForTimeout(1500);
    const secs = ((Date.now() - t0) / 1000).toFixed(0);
    // The preview's pictures and the saved sound, from the blobs the page made
    const got = await page.evaluate(async from => {
      const out = { images: [], audio: null };
      for (const b of window.__resultBlobs.slice(from)) {
        if (/^image\//.test(b.type)) {
          let bmp; try { bmp = await createImageBitmap(b); } catch (e) { (out.skipped = out.skipped || []).push(b.type + ' ' + b.size); continue; } const c = new OffscreenCanvas(bmp.width, bmp.height); const g = c.getContext('2d'); g.drawImage(bmp, 0, 0);
          const d = g.getImageData(0, 0, bmp.width, bmp.height).data; let s = 0; for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
          out.images.push({ w: bmp.width, h: bmp.height, mean: s / (bmp.width * bmp.height * 3) / 255 });
        } else if (/^audio\//.test(b.type)) {
          const ctx = new OfflineAudioContext(1, 1, 48000); const buf = await ctx.decodeAudioData(await b.arrayBuffer());
          out.audio = { seconds: buf.duration, rate: buf.sampleRate, channels: buf.numberOfChannels };
        }
      }
      return out;
    }, blobsBefore);
    if (got.skipped) console.log(`  (blobs not decodable as a still picture: ${got.skipped.join(', ')})`);
    const [n, h, w] = ref.frames_shape;
    const frames = got.images.filter(i => i.w === w && i.h === h);
    check(`${file}: loads and runs in the browser (${secs} s)`, problems.length === 0, problems.join(' | '));
    check(`${file}: every frame reaches the preview`, frames.length === n, `${frames.length} of ${n}`);
    const mean = frames.length ? frames.reduce((a, f) => a + f.mean, 0) / frames.length : -1;
    check(`${file}: the frames look like ComfyUI's (mean ${mean.toFixed(4)} vs ${ref.frames_mean.toFixed(4)})`, Math.abs(mean - ref.frames_mean) < 1 / 255);
    if (ref.audio_shape) {
      const want = ref.audio_shape[2] / ref.sample_rate;
      check(`${file}: the sound is as long as ComfyUI's (${got.audio ? got.audio.seconds.toFixed(3) : 'none'} s vs ${want.toFixed(3)} s)`, !!got.audio && Math.abs(got.audio.seconds - want) < 0.03);
    } else check(`${file}: no sound, as ComfyUI`, !got.audio);
    if (!SAME) { await page.close(); page = null; }
  }
  await browser.close();
  console.log(`${results.filter(Boolean).length} of ${results.length} checks passed`);
  process.exit(results.every(Boolean) ? 0 : 1);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
