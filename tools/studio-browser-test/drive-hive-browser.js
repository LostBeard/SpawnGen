// A browser joins the hive and serves a slice (2026-11-30, Lore): a real tracker, a hive made with `hive init`, SpawnGen.Server A as the
// hive's owner and member, SpawnGen.Server B (no hive) serving a second Studio origin. Chrome page A (owner) adds a device; page B pastes the
// invite and joins; the codes match; Yes. Then a second device joins with `hive join` and `hive probe` sends it a small slice that needs the
// browser's backend (WebGPU): only the browser can serve it, through its page queue; the bytes must match a local run.
// Processes stopped by PID; the temp folder is removed.
const { chromium } = require('playwright-core');
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
const TRACKER_DLL = process.env.TRACKER_DLL || path.join(__dirname, '..', 'hive-tracker', 'bin', 'Release', 'net10.0', 'HiveTracker.dll');
const TRACKER_PORT = 5591, OWNER_PORT = 5292, PLAIN_PORT = 5293;
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-browser-'));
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
    `--SpawnGen:ModelsPath=${path.join(dir, 'models')}`, `--SpawnGen:OutputPath=${path.join(dir, 'output')}`, `--SpawnGen:InputPath=${path.join(dir, 'input')}`,
    `--SpawnGen:TempPath=${path.join(dir, 'temp')}`, `--SpawnGen:UserPath=${path.join(dir, 'user')}`]);
}
async function until(fn, ms, what) {
  for (let t = 0; t < ms; t += 250) { if (await fn()) return true; await new Promise(r => setTimeout(r, 250)); }
  throw new Error('timed out waiting for ' + what);
}
async function addDevice(page) {
  if (await page.locator('button.hive-add').count() === 0) { await page.getByRole('button', { name: 'Hive', exact: true }).click(); await page.getByRole('button', { name: 'Hive', exact: true }).click(); }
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
    pageB.on('pageerror', e => { logB.push('pageerror: ' + e.message.slice(0, 300)); });
    await pageA.goto(`http://127.0.0.1:${OWNER_PORT}/`);
    await pageB.goto(`http://127.0.0.1:${PLAIN_PORT}/${process.env.ENGINE_WORKER === '1' ? '?engine=worker' : ''}`);
    await pageA.waitForSelector('canvas', { timeout: 120000 });
    await pageB.waitForSelector('canvas', { timeout: 120000 });
    await pageA.getByRole('button', { name: 'Hive', exact: true }).click();
    await pageB.getByRole('button', { name: 'Hive', exact: true }).click();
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
    await pageB.getByRole('button', { name: 'Hive', exact: true }).click(); await pageB.getByRole('button', { name: 'Hive', exact: true }).click();
    await pageB.waitForSelector('.hive-browser-member', { timeout: 30000 });
    const backend = await pageB.getAttribute('.hive-browser-member', 'data-backend');
    check('the browser member runs on WebGPU', /^WebGPU\//.test(backend || ''), backend);

    // a second device joins from the command line, then sends a slice only the browser can serve
    const invite2 = await addDevice(pageA);
    const join = start([SERVER_DLL, 'hive', 'join', '--folder', probe, '--label', 'probe', invite2]);
    await until(() => /code with the owner device: \d{6}/.test(join.out), 120000, 'the probe code');
    const c2 = await confirmOnOwner(pageA, join.out.match(/code with the owner device: (\d{6})/)[1], 'probe');
    await until(() => join.exitCode !== null, 60000, 'the probe to finish joining');
    check('the probe device joined', c2.matched && join.exitCode === 0, join.out.trim().split('\n').pop());
    const sent = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'probe', '--folder', probe, '--backend', backend, '--seconds', '90'], { env, encoding: 'utf8', timeout: 300000 });
    const said = (sent.stdout + sent.stderr).trim().split('\n').filter(l => l.startsWith('probe:')).pop() || (sent.stdout + sent.stderr).trim().slice(-300);
    const browserId = await pageB.getAttribute('.hive-browser-member', 'data-device');
    if (process.env.ENGINE_WORKER === '1') {
      const there = () => logB.some(l => l.includes('the slice runs in DedicatedWorkerGlobalScope'));
      for (let i = 0; i < 50 && !there(); i++) await new Promise(r => setTimeout(r, 100));   // spawnSync held the console's messages back
      check('the slice ran in the worker, not in the page', there());
    }
    check('the browser served the slice; bytes match', sent.status === 0 && said.includes('bytes match') && browserId && said.toLowerCase().includes(browserId.slice(0, 16)),
      `${said}; browser ${browserId?.slice(0, 16)}`);
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    await pageB.screenshot({ path: path.join(__dirname, 'out', 'hive-browser.png') });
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
