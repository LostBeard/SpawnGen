// THE FINAL GATE of "apps joining a hive" (2026-11-30, Lore): Chrome joins the hive of the desktop app by pairing, then runs its OWN prompt on
// "This browser" and the hive's offload planner sends the sampler to the desktop. Real processes: a tracker, a hive made with `hive init`,
// SpawnGen.Server A as owner and member (it holds Anima's weights), SpawnGen.Server B (no hive) serving the second origin (same models folder,
// so both see the same content ids). Page B joins with A's invite, queues Anima (256 x 256, 4 steps) on its WebGPU engine: the sampler goes
// to A (the page logs where), the decode runs in the browser, a picture comes back, and the browser never loads the DiT.
// MODELS_ROOT (default the comfyui-ref models). Processes stopped by PID; the temp folder is removed.
const { chromium } = require('playwright-core');
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
const TRACKER_DLL = process.env.TRACKER_DLL || path.join(__dirname, '..', '..', '_scratch', 'rtc-clone', 'SpawnDev.RTC.ServerApp', 'bin', 'Release', 'net10.0', 'SpawnDev.RTC.ServerApp.dll');
const TRACKER_PORT = 5591, OWNER_PORT = 5292, PLAIN_PORT = 5293;
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-offload-'));
const MODELS = process.env.MODELS_ROOT || path.join(__dirname, '..', '..', '_scratch', 'comfyui-ref', 'models');
const env = { ...process.env, DOTNET_ROOT: path.dirname(DOTNET), DOTNET_MULTILEVEL_LOOKUP: '0' };
const children = [];

function start(args, extraEnv = {}) {
  const p = spawn(DOTNET, args, { env: { ...env, ...extraEnv }, stdio: ['pipe', 'pipe', 'pipe'] });
  p.out = '';
  p.stdout.on('data', d => { p.out += d.toString(); });
  p.stderr.on('data', d => { p.out += d.toString(); });
  children.push(p);
  return p;
}
function server(port, name, extra = []) {
  const dir = path.join(ROOT, name);
  return start([SERVER_DLL, '--urls', `http://127.0.0.1:${port}`, ...extra,
    `--SpawnGen:ModelsPath=${MODELS}`, `--SpawnGen:OutputPath=${path.join(dir, 'output')}`, `--SpawnGen:InputPath=${path.join(dir, 'input')}`,
    `--SpawnGen:TempPath=${path.join(dir, 'temp')}`, `--SpawnGen:UserPath=${path.join(dir, 'user')}`]);
}
async function until(fn, ms, what) {
  for (let t = 0; t < ms; t += 250) { if (await fn()) return true; await new Promise(r => setTimeout(r, 250)); }
  throw new Error('timed out waiting for ' + what);
}
async function addDevice(page) {
  if (await page.locator('button.hive-add').count() === 0) { await page.locator('button:has-text("Hive")').click(); await page.locator('button:has-text("Hive")').click(); }
  await page.locator('button.hive-add').click();
  await page.waitForSelector('textarea.hive-invite', { timeout: 30000 });
  return (await page.inputValue('textarea.hive-invite')).trim();
}
async function confirmOnOwner(page, code, label) {
  await page.waitForSelector('.hive-code', { timeout: 120000 });
  const shown = await page.textContent('.hive-code');
  await page.locator('button.hive-yes').click();
  await page.waitForSelector('.hive-result', { timeout: 60000 });
  return { shown, matched: shown.includes(code) && shown.includes(label), result: await page.textContent('.hive-result') };
}

(async () => {
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  let context;
  const logB = [];
  try {
    const tracker = start([TRACKER_DLL], { ASPNETCORE_URLS: `http://127.0.0.1:${TRACKER_PORT}` });
    await until(() => tracker.out.includes('Now listening'), 30000, 'the tracker');
    const owner = path.join(ROOT, 'owner'), hive = path.join(ROOT, 'server-hive'), probe = path.join(ROOT, 'probe');
    const init = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'init', '--owner', owner, '--tracker', `ws://127.0.0.1:${TRACKER_PORT}/announce`, '--folder', hive, '--label', 'desktop'], { env, encoding: 'utf8' });
    check('hive init', init.status === 0, (init.stdout + init.stderr).trim().slice(0, 120));
    const a = server(OWNER_PORT, 'a', [`--SpawnGen:HiveFolder=${hive}`, `--SpawnGen:HiveOwnerFolder=${owner}`]);
    const b = server(PLAIN_PORT, 'b');
    await until(() => a.out.includes('Now listening') && b.out.includes('Now listening'), 120000, 'the servers');

    context = await chromium.launchPersistentContext(path.join(ROOT, 'profile'), {
      executablePath: CHROME, headless: true, viewport: { width: 1400, height: 900 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
    });
    const pageA = context.pages()[0] || await context.newPage();
    const pageB = await context.newPage();
    pageB.on('console', m => { logB.push(m.type() + ': ' + m.text().slice(0, 300)); });
    pageB.on('response', r => { if (r.status() === 404) logB.push('404: ' + r.url().slice(0, 200)); });
    pageB.on('pageerror', e => { logB.push('pageerror: ' + e.message.slice(0, 300)); });
    await pageA.goto(`http://127.0.0.1:${OWNER_PORT}/`);
    await pageB.goto(`http://127.0.0.1:${PLAIN_PORT}/`);
    await pageA.waitForSelector('canvas', { timeout: 120000 });
    await pageB.waitForSelector('canvas', { timeout: 120000 });
    await pageA.locator('button:has-text("Hive")').click();
    await pageB.locator('button:has-text("Hive")').click();
    const invite = await addDevice(pageA);
    check('the owner shows an invite', /^[0-9a-f]{100,}$/.test(invite));

    await pageB.waitForSelector('textarea.hive-join-invite', { timeout: 30000 });
    await pageB.fill('textarea.hive-join-invite', invite);
    await pageB.fill('input.hive-join-label', 'chrome');
    await pageB.locator('button.hive-join').click();
    await pageB.waitForSelector('.hive-join-code b', { timeout: 120000 });
    const browserCode = (await pageB.textContent('.hive-join-code b')).trim();
    const c1 = await confirmOnOwner(pageA, browserCode, 'chrome');
    check('the owner shows the code the browser shows', c1.matched, `browser ${browserCode}; owner "${c1.shown.trim()}"`);
    console.log('  owner result: ' + c1.result.trim());
    await pageB.waitForSelector('.hive-join-result', { timeout: 120000 });
    const joined = (await pageB.textContent('.hive-join-result')).trim();
    check('the browser joined', joined.startsWith('Joined'), joined);
    // the panel re-renders when opened again
    await pageB.locator('button:has-text("Hive")').click(); await pageB.locator('button:has-text("Hive")').click();
    await pageB.waitForSelector('.hive-browser-member', { timeout: 30000 });
    const backend = await pageB.getAttribute('.hive-browser-member', 'data-backend');
    check('the browser member runs on WebGPU', /^WebGPU\//.test(backend || ''), backend);

    // the browser's own prompt: Anima on "This browser"; the planner sends the sampler to the desktop
    const ownerId = JSON.parse(await (await fetch(`http://127.0.0.1:${OWNER_PORT}/hive/status`)).text()).device;
    await pageB.selectOption('select.engine', { label: 'This browser (WebGPU)' });
    const L = (id, slot = 0) => [id, slot];
    const prompt = {
      unet: { class_type: 'UNETLoader', inputs: { unet_name: 'anima-preview3-base.safetensors', weight_dtype: 'default' } },
      clip: { class_type: 'CLIPLoader', inputs: { clip_name: 'qwen_3_06b_base.safetensors', type: 'stable_diffusion', device: 'default' } },
      vae: { class_type: 'VAELoader', inputs: { vae_name: 'qwen_image_vae.safetensors' } },
      pos: { class_type: 'CLIPTextEncode', inputs: { clip: L('clip'), text: 'masterpiece, best quality, anime, a girl with a red umbrella in the rain' } },
      neg: { class_type: 'CLIPTextEncode', inputs: { clip: L('clip'), text: 'worst quality, low quality, blurry' } },
      latent: { class_type: 'EmptyLatentImage', inputs: { width: 256, height: 256, batch_size: 1 } },
      ks: { class_type: 'KSampler', inputs: { model: L('unet'), positive: L('pos'), negative: L('neg'), latent_image: L('latent'), seed: 42, steps: 4, cfg: 4,
        sampler_name: 'euler', scheduler: 'simple', denoise: 1 } },
      dec: { class_type: 'VAEDecode', inputs: { samples: L('ks'), vae: L('vae') } },
      save: { class_type: 'PreviewImage', inputs: { images: L('dec') } },
    };
    const promptPath = path.join(ROOT, 'anima-prompt.json');
    fs.writeFileSync(promptPath, JSON.stringify(prompt));
    await pageB.setInputFiles('input[accept=".json,.png"]', promptPath);
    await pageB.waitForTimeout(1500);
    const t0 = Date.now();
    await pageB.locator('button:has-text("Queue")').click();
    for (let i = 0; i < 1800; i++) {
      await pageB.waitForTimeout(1000);
      const s = (await pageB.textContent('.status')).trim();
      if (i > 5 && !/Running|Queued/.test(s)) break;
    }
    const status = (await pageB.textContent('.status')).trim();
    const goes = logB.find(l => /\[hive\] ks goes to/.test(l)) || '';
    check('the planner sends the sampler to the desktop', ownerId && goes.includes(ownerId), `${goes.replace(/^log: /, '')}; desktop ${ownerId?.slice(0, 16)}`);
    const failed = logB.filter(l => /error|failed|lost/i.test(l) && !/powerPreference/.test(l));
    check('the prompt finished with a picture', !/fail|error/i.test(status) && failed.length === 0 && await pageB.locator('img').count() > 0,
      `${Math.round((Date.now() - t0) / 1000)} s; status "${status.slice(0, 120)}"${failed.length ? '; ' + failed.slice(0, 3).join(' | ') : ''}`);
    if (results.some(r => !r)) {
      console.log('--- page B (hive / models / errors) ---' + String.fromCharCode(10) + logB.filter(l => /hive|models|gpu|error|404|plan|fail/i.test(l)).slice(-40).join(String.fromCharCode(10)));
      console.log('--- server A (hive) ---' + String.fromCharCode(10) + a.out.split(String.fromCharCode(10)).filter(l => /hive|slice|error|fail/i.test(l)).slice(-25).join(String.fromCharCode(10)));
    }
    const ditHere = logB.filter(l => /anima-preview3/i.test(l) && /load|download|stream/i.test(l));
    check('the browser never loaded the DiT', ditHere.length === 0, ditHere.slice(0, 2).join(' | '));
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    await pageB.screenshot({ path: path.join(__dirname, 'out', 'hive-offload.png') });
  } catch (e) {
    check('drive', false, e.message);
    console.log('--- page B log (last 40) ---' + String.fromCharCode(10) + logB.slice(-60).join(String.fromCharCode(10)));
  } finally {
    if (context) await context.close();
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
  }
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})();
