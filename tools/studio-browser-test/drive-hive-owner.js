// The Studio's "Add a device" on the desktop app (2026-11-30, Lore): a real tracker (SpawnDev.RTC.ServerApp), a hive created with
// `SpawnGen.Server hive init`, SpawnGen.Server as the hive's owner AND member serving the Studio; Chrome opens the Hive panel, clicks "Add a
// device", a new device joins with `SpawnGen.Server hive join` using the invite shown in the panel, the panel shows the same 6-digit code the
// device printed, Yes pairs it. Needs a build of SpawnGen.Server (Release) and the RTC ServerApp (TRACKER_DLL). Processes stopped by PID.
const { chromium } = require('playwright-core');
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
const TRACKER_DLL = process.env.TRACKER_DLL || path.join(__dirname, '..', '..', '_scratch', 'rtc-clone', 'SpawnDev.RTC.ServerApp', 'bin', 'Release', 'net10.0', 'SpawnDev.RTC.ServerApp.dll');
const TRACKER_PORT = 5591, SERVER_PORT = 5292;
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-owner-'));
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
async function until(fn, ms, what) {
  for (let t = 0; t < ms; t += 250) { if (await fn()) return true; await new Promise(r => setTimeout(r, 250)); }
  throw new Error('timed out waiting for ' + what);
}

(async () => {
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  let context;
  try {
    const tracker = start([TRACKER_DLL], { ASPNETCORE_URLS: `http://127.0.0.1:${TRACKER_PORT}` });
    await until(() => tracker.out.includes('Now listening'), 30000, 'the tracker');
    const owner = path.join(ROOT, 'owner'), hive = path.join(ROOT, 'server-hive'), guest = path.join(ROOT, 'guest');
    const init = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'init', '--owner', owner, '--tracker', `ws://127.0.0.1:${TRACKER_PORT}/announce`, '--folder', hive, '--label', 'desktop'], { env, encoding: 'utf8' });
    check('hive init', init.status === 0, (init.stdout + init.stderr).trim().slice(0, 200));
    const server = start([SERVER_DLL, '--urls', `http://127.0.0.1:${SERVER_PORT}`, `--SpawnGen:HiveFolder=${hive}`, `--SpawnGen:HiveOwnerFolder=${owner}`,
      `--SpawnGen:ModelsPath=${path.join(ROOT, 'models')}`, `--SpawnGen:OutputPath=${path.join(ROOT, 'output')}`, `--SpawnGen:InputPath=${path.join(ROOT, 'input')}`,
      `--SpawnGen:TempPath=${path.join(ROOT, 'temp')}`, `--SpawnGen:UserPath=${path.join(ROOT, 'user')}`]);
    await until(() => server.out.includes('Now listening'), 120000, 'the server');

    context = await chromium.launchPersistentContext(path.join(ROOT, 'profile'), {
      executablePath: CHROME, headless: true, viewport: { width: 1400, height: 900 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
    });
    const page = context.pages()[0] || await context.newPage();
    await page.goto(`http://127.0.0.1:${SERVER_PORT}/`);
    await page.waitForSelector('canvas', { timeout: 120000 });
    await page.getByRole('button', { name: 'Hive', exact: true }).click();
    await page.waitForSelector('.hive-server', { timeout: 30000 });
    check('the panel knows its server is the owner', (await page.textContent('.hive-server')).includes("hive's owner"), (await page.textContent('.hive-server')).trim());
    await page.locator('button.hive-add').click();
    await page.waitForSelector('textarea.hive-invite', { timeout: 30000 });
    const invite = (await page.inputValue('textarea.hive-invite')).trim();
    check('an invite is shown', /^[0-9a-f]{100,}$/.test(invite), invite.slice(0, 24) + '...');

    const join = start([SERVER_DLL, 'hive', 'join', '--folder', guest, '--label', 'laptop', invite]);
    await until(() => /code with the owner device: \d{6}/.test(join.out), 120000, 'the device code');
    const deviceCode = join.out.match(/code with the owner device: (\d{6})/)[1];
    await page.waitForSelector('.hive-code', { timeout: 60000 });
    const shown = await page.textContent('.hive-code');
    check('the panel shows the code the device shows', shown.includes(deviceCode) && shown.includes('laptop'), `device ${deviceCode}; panel "${shown.trim()}"`);
    await page.locator('button.hive-yes').click();
    await page.waitForSelector('.hive-result', { timeout: 60000 });
    check('Yes pairs it', (await page.textContent('.hive-result')).includes('Paired'), (await page.textContent('.hive-result')).trim());
    await until(() => join.exitCode !== null, 60000, 'the device to finish joining');
    check('the device joined', join.exitCode === 0 && fs.existsSync(path.join(guest, 'registry.bin')), join.out.trim().split('\n').pop());
    await page.screenshot({ path: path.join(__dirname, 'out', 'hive-owner.png') });
  } catch (e) {
    check('drive', false, e.message);
  } finally {
    if (context) await context.close();
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
  }
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})();
