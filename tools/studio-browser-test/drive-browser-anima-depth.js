// The Anima LLLite DEPTH template in the BROWSER on WebGPU (2026-11-29, Lore): ComfyUI's run 20 graph (tests/.../Fixtures/anima/depth/queue_run20.py:
// Load Image -> Resize "scale total pixels" 0.25 MP -> Run Depth Anything 3 (504, upper_bound_resize, mono) -> Render (depth, v2_style) -> Preview
// Image -> Get Image Size -> Apply Anima LLLite anima-lllite-depth-1, no mask, turbo off, 4 steps euler cfg 4, seed 42) on "This browser", after
// uploading compositor-a.png. Every PNG result is saved as out/browser-depth-N.png for png-psnr.py against ComfyUI's anima_run20_00001_.png
// (ComfyUI samples v2_style's bounds at random; the desktop gets 74.5 dB). STUDIO_URL (default local :5300).
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const URL = process.env.STUDIO_URL || 'http://localhost:5300/';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PROFILE = process.env.PROFILE_DIR || path.join(__dirname, 'out', 'webgpu-profile');
const OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const FIX = path.join(__dirname, '..', '..', 'tests', 'SpawnGen.Nodes.Tests', 'Fixtures', 'anima', 'lllite');

(async () => {
  const context = await chromium.launchPersistentContext(PROFILE, {
    executablePath: CHROME, headless: true, viewport: { width: 1600, height: 900 },
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
  });
  const page = context.pages()[0] || await context.newPage();
  await page.addInitScript(() => {
    window.__resultBlobs = [];
    const make = URL.createObjectURL;
    URL.createObjectURL = function (b) { const u = make.call(URL, b); if (b instanceof Blob && /png/.test(b.type)) window.__resultBlobs.push(b); return u; };
  });
  const problems = [];
  const started = Date.now();
  const t = () => `+${((Date.now() - started) / 1000).toFixed(0)}s`;
  page.on('console', m => {
    const s = m.text();
    if (m.type() === 'error') { problems.push(s); console.log(t(), 'console error:', s.slice(0, 300)); }
    else if (process.env.ALLLOG || (/\[models\]|\[gpu\]|anima|lost|exception|   at /i.test(s) && !/Downloading/.test(s))) console.log(t(), 'log:', s.slice(0, process.env.ALLLOG ? 3000 : 300));
    if (/device was lost|a run failed/i.test(s)) problems.push(s.slice(0, 300));
  });
  page.on('pageerror', e => { problems.push('PAGEERROR ' + e.message); console.log(t(), 'PAGEERROR', e.message.slice(0, 300)); });
  await page.goto(URL);
  await page.waitForSelector('canvas');
  await page.waitForTimeout(3500);
  await page.selectOption('select.engine', { label: 'This browser (WebGPU)' });
  await page.setInputFiles('.toolbar input[type=file][accept^=".png,.jpg"]', path.join(FIX, 'compositor-a.png'));
  await page.waitForTimeout(1500);
  const L = (id, slot = 0) => [id, slot];
  const prompt = {
    '91': { class_type: 'LoadImage', inputs: { image: 'compositor-a.png' } },
    '693': { class_type: 'ResizeImageMaskNode', inputs: { input: L('91'), resize_type: 'scale total pixels', 'resize_type.megapixels': 0.25, scale_method: 'lanczos' } },
    'm': { class_type: 'LoadDA3Model', inputs: { model_name: 'depth_anything_3_mono_large.safetensors', weight_dtype: 'default' } },
    '688': { class_type: 'DA3Inference', inputs: { da3_model: L('m'), image: L('693'), resolution: 504, resize_method: 'upper_bound_resize', mode: 'mono' } },
    '687': { class_type: 'DA3Render', inputs: { da3_geometry: L('688'), output: 'depth', 'output.normalization': 'v2_style', 'output.apply_sky_clip': false } },
    '92': { class_type: 'PreviewImage', inputs: { images: L('687') } },
    '76': { class_type: 'GetImageSize', inputs: { image: L('92') } },
    '78': { class_type: 'CLIPLoader', inputs: { clip_name: 'qwen_3_06b_base.safetensors', type: 'stable_diffusion', device: 'default' } },
    '79': { class_type: 'VAELoader', inputs: { vae_name: 'qwen_image_vae.safetensors' } },
    '81': { class_type: 'EmptyLatentImage', inputs: { width: L('76'), height: L('76', 1), batch_size: 1 } },
    '82': { class_type: 'CLIPTextEncode', inputs: { clip: L('78'), text: 'worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia' } },
    '84': { class_type: 'CLIPTextEncode', inputs: { clip: L('78'), text: 'a girl with red eyes, anime' } },
    '85': { class_type: 'UNETLoader', inputs: { unet_name: 'anima-base-v1.0.safetensors', weight_dtype: 'default' } },
    '86': { class_type: 'ModelPatchLoader', inputs: { name: 'anima-lllite-depth-1.safetensors' } },
    '87': { class_type: 'AnimaLLLiteApply', inputs: { model: L('85'), model_patch: L('86'), image: L('92'), strength: 1, start_percent: 0, end_percent: 1 } },
    '106': { class_type: 'KSampler', inputs: { model: L('87'), positive: L('84'), negative: L('82'), latent_image: L('81'), seed: 42, steps: 4, cfg: 4,
      sampler_name: 'euler', scheduler: 'simple', denoise: 1 } },
    '105': { class_type: 'VAEDecode', inputs: { samples: L('106'), vae: L('79') } },
    '46': { class_type: 'SaveImage', inputs: { images: L('105'), filename_prefix: 'anima_run20' } },
  };
  const promptPath = path.join(OUT, 'anima-depth-prompt.json');
  fs.writeFileSync(promptPath, JSON.stringify(prompt));
  await page.setInputFiles('input[accept=".json,.png"]', promptPath);
  await page.waitForTimeout(1500);
  await page.evaluate(() => { window.__resultBlobs = []; });
  await page.locator('button:has-text("Queue")').click();
  let last = '';
  for (let i = 0; i < 7200; i++) {
    await page.waitForTimeout(1000);
    const s = (await page.textContent('.status')).trim().split(' \u00b7 ')[0];
    if (s !== last && /Running|Queued/.test(s)) { console.log(t(), s); last = s; }
    if (i > 5 && !/Running|Queued/.test(s)) break;
  }
  await page.waitForTimeout(2000);
  await page.screenshot({ path: path.join(OUT, 'browser-depth-screen.png') });
  console.log(t(), 'status:', (await page.textContent('.status')).trim());
  const all = await page.evaluate(async () => Promise.all(window.__resultBlobs.map(async b => {
    const bytes = new Uint8Array(await b.arrayBuffer());
    let s = ''; for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(s);
  })));
  all.forEach((b, i) => fs.writeFileSync(path.join(OUT, `browser-depth-${i}.png`), Buffer.from(b, 'base64')));
  console.log(`pictures: ${all.length} (out/browser-depth-N.png)`);
  if (!all.length) problems.push('no picture came back');
  console.log('errors:', problems.length ? problems.join('\n') : 'none');
  await context.close();
  process.exit(problems.length === 0 ? 0 : 1);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
