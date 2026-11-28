// The Anima LLLite inpainting template in the BROWSER on WebGPU (2026-11-28, Lore): ComfyUI's run 11 graph (tests/.../Fixtures/anima/inpaint/
// queue_run11.py without its dump nodes: Load Image -> Painter -> Preview Mask -> Apply Anima LLLite, turbo switch OFF (TURBO=1: ON, run 13), 512 x 512, 4 steps
// euler cfg 4, seed 42, Save Image and Compare Images) on "This browser", after uploading compositor-a.png and painter-lllite-rect.png with
// the toolbar Upload. Every PNG result is saved as out/browser-inpaint-N.png for png-psnr.py against ComfyUI's anima_run11_00001_.png.
// The weights (anima-base-v1.0, the LLLite patch, Qwen3, the VAE) download on first use; PROFILE_DIR keeps them. STUDIO_URL (default :5300).
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const URL = process.env.STUDIO_URL || 'http://localhost:5300/';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PROFILE = process.env.PROFILE_DIR || path.join(__dirname, 'out', 'webgpu-profile');
const OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const TURBO = process.env.TURBO === '1';   // the template's default: the turbo LoRA, 8 steps, cfg 1 (ComfyUI's run 13)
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
    else if (/\[models\]|\[gpu\]|anima|lost/i.test(s) && !/Downloading/.test(s)) console.log(t(), 'log:', s.slice(0, 300));
    if (/device was lost|a run failed/i.test(s)) problems.push(s.slice(0, 300));
  });
  page.on('pageerror', e => { problems.push('PAGEERROR ' + e.message); console.log(t(), 'PAGEERROR', e.message.slice(0, 300)); });
  await page.goto(URL);
  await page.waitForSelector('canvas');
  await page.waitForTimeout(3500);
  await page.selectOption('select.engine', { label: 'This browser (WebGPU)' });
  for (const f of ['compositor-a.png', 'painter-lllite-rect.png']) {
    await page.setInputFiles('.toolbar input[type=file][accept^=".png,.jpg"]', path.join(FIX, f));
    await page.waitForTimeout(1500);
  }
  const L = (id, slot = 0) => [id, slot];
  const prompt = {
    '91': { class_type: 'LoadImage', inputs: { image: 'compositor-a.png' } },
    '694': { class_type: 'Painter', inputs: { mask: 'painter-lllite-rect.png [input]', width: 512, height: 512, bg_color: '#000000', image: L('91') } },
    '695': { class_type: 'MaskPreview', inputs: { mask: L('694', 1) } },
    '78': { class_type: 'CLIPLoader', inputs: { clip_name: 'qwen_3_06b_base.safetensors', type: 'stable_diffusion', device: 'default' } },
    '79': { class_type: 'VAELoader', inputs: { vae_name: 'qwen_image_vae.safetensors' } },
    '81': { class_type: 'EmptyLatentImage', inputs: { width: 512, height: 512, batch_size: 1 } },
    '82': { class_type: 'CLIPTextEncode', inputs: { clip: L('78'), text: 'worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia' } },
    '84': { class_type: 'CLIPTextEncode', inputs: { clip: L('78'), text: 'girl with red eyes' } },
    '85': { class_type: 'UNETLoader', inputs: { unet_name: 'anima-base-v1.0.safetensors', weight_dtype: 'default' } },
    '86': { class_type: 'ModelPatchLoader', inputs: { name: 'anima-lllite-inpainting-v2.safetensors' } },
    '87': { class_type: 'AnimaLLLiteApply', inputs: { model: L('85'), model_patch: L('86'), image: L('694'), mask: L('695'), strength: 1, start_percent: 0, end_percent: 1 } },
    '109': { class_type: 'LoraLoaderModelOnly', inputs: { model: L('87'), lora_name: 'anima-turbo-lora-v0.2.safetensors', strength_model: 1 } },
    '115': { class_type: 'PrimitiveBoolean', inputs: { value: TURBO } },
    '107': { class_type: 'PrimitiveInt', inputs: { value: 4 } },
    '108': { class_type: 'PrimitiveInt', inputs: { value: 8 } },
    '112': { class_type: 'PrimitiveFloat', inputs: { value: 4 } },
    '114': { class_type: 'PrimitiveFloat', inputs: { value: 1 } },
    '110': { class_type: 'ComfySwitchNode', inputs: { switch: L('115'), on_false: L('87'), on_true: L('109') } },
    '111': { class_type: 'ComfySwitchNode', inputs: { switch: L('115'), on_false: L('107'), on_true: L('108') } },
    '113': { class_type: 'ComfySwitchNode', inputs: { switch: L('115'), on_false: L('112'), on_true: L('114') } },
    '106': { class_type: 'KSampler', inputs: { model: L('110'), positive: L('84'), negative: L('82'), latent_image: L('81'), seed: 42, steps: L('111'), cfg: L('113'),
      sampler_name: 'euler', scheduler: 'simple', denoise: 1 } },
    '105': { class_type: 'VAEDecode', inputs: { samples: L('106'), vae: L('79') } },
    '46': { class_type: 'SaveImage', inputs: { images: L('105'), filename_prefix: TURBO ? 'anima_run13' : 'anima_run11' } },
    '77': { class_type: 'ImageCompare', inputs: { compare_view: {}, image_a: L('91'), image_b: L('46') } },
  };
  const promptPath = path.join(OUT, 'anima-inpaint-prompt.json');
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
  await page.screenshot({ path: path.join(OUT, 'browser-inpaint-screen.png') });
  console.log(t(), 'status:', (await page.textContent('.status')).trim());
  const all = await page.evaluate(async () => Promise.all(window.__resultBlobs.map(async b => {
    const bytes = new Uint8Array(await b.arrayBuffer());
    let s = ''; for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(s);
  })));
  all.forEach((b, i) => fs.writeFileSync(path.join(OUT, `browser-inpaint${TURBO ? '-turbo' : ''}-${i}.png`), Buffer.from(b, 'base64')));
  console.log(`pictures: ${all.length} (out/browser-inpaint-N.png)`);
  if (!all.length) problems.push('no picture came back');
  console.log('errors:', problems.length ? problems.join('\n') : 'none');
  await context.close();
  process.exit(problems.length === 0 ? 0 : 1);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
