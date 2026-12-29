// "Scan a QR code" (2026-12-01, Lore; SpawnDev.ILGPU 5.4.63 QR decoding from a <video> on the GPU, Data). A local tracker and SpawnGen.Server
// serving the Studio. Browser O creates a hive and shows an invite (text and QR); `hive qr --y4m` turns the invite into one camera frame;
// browser J is launched with Chrome's FAKE CAMERA showing that frame, clicks "Scan a QR code", reads the invite with the camera and joins:
// the codes match, O says Yes, J is a member. Nothing is pasted. Processes stopped by PID; the temp folder is removed.
const { chromium } = require('playwright-core');
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
const TRACKER_DLL = process.env.TRACKER_DLL || path.join(__dirname, '..', 'hive-tracker', 'bin', 'Release', 'net10.0', 'HiveTracker.dll');
const TRACKER_PORT = 5591, PLAIN_PORT = 5293;
const TRACKER_URL = process.env.TRACKER_URL || `ws://127.0.0.1:${TRACKER_PORT}/announce`;
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-scan-'));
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
  const contexts = [];
  const log = [];
  try {
    if (!process.env.TRACKER_URL) {
      const tracker = start([TRACKER_DLL], { ASPNETCORE_URLS: `http://127.0.0.1:${TRACKER_PORT}` });
      await until(() => tracker.out.includes('Now listening'), 30000, 'the tracker');
    }
    const dir = path.join(ROOT, 'server');
    const b = start([SERVER_DLL, '--urls', `http://127.0.0.1:${PLAIN_PORT}`, `--SpawnGen:ModelsPath=${path.join(dir, 'models')}`,
      `--SpawnGen:OutputPath=${path.join(dir, 'output')}`, `--SpawnGen:InputPath=${path.join(dir, 'input')}`,
      `--SpawnGen:TempPath=${path.join(dir, 'temp')}`, `--SpawnGen:UserPath=${path.join(dir, 'user')}`]);
    await until(() => b.out.includes('Now listening'), 120000, 'the server');
    const url = `${process.env.PAGE_URL || `http://127.0.0.1:${PLAIN_PORT}/`}?hivetracker=${encodeURIComponent(TRACKER_URL)}${process.env.ENGINE_WORKER === '1' ? '&engine=worker' : ''}`;

    const openBrowser = async (name, extraArgs = [], permissions = []) => {
      const context = await chromium.launchPersistentContext(path.join(ROOT, 'profile-' + name), {
        executablePath: CHROME, headless: true, viewport: { width: 1400, height: 1000 }, permissions,
        args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', ...extraArgs],
      });
      contexts.push(context);
      const page = context.pages()[0] || await context.newPage();
      page.on('console', m => log.push(`${name} ${m.type()}: ${m.text().slice(0, 240)}`));
      page.on('pageerror', e => log.push(`${name} pageerror: ${e.message.slice(0, 240)}`));
      await page.goto(url);
      await page.waitForSelector('canvas', { timeout: 120000 });
      await page.getByRole('button', { name: 'Hive', exact: true }).click();
      return page;
    };

    // O creates the hive and shows an invite
    const owner = await openBrowser('O');
    await owner.waitForSelector('button.hive-create', { timeout: 30000 });
    await owner.fill('input.hive-join-label', 'owner');
    await owner.locator('button.hive-create').click();
    await owner.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 120000 });
    await owner.locator('button.hive-add').click();
    await owner.waitForSelector('textarea.hive-invite', { timeout: 60000 });
    const invite = (await owner.inputValue('textarea.hive-invite')).trim();
    const qrSide = await owner.evaluate(() => document.querySelector('.hive-qr svg').viewBox.baseVal.width);
    check('the owner shows the invite as a QR code of its raw bytes', qrSide === 57 + 8, `${qrSide - 8} modules`);

    // the invite as one camera frame (the CLI's `hive qr`)
    const y4m = path.join(ROOT, 'invite.y4m');
    const qr = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'qr', invite, '--y4m', y4m], { env, encoding: 'utf8' });
    check('`hive qr` prints the invite as a QR code and writes a camera frame', qr.status === 0 && fs.existsSync(y4m) && qr.stdout.includes('\u2588'),
      `${fs.existsSync(y4m) ? fs.statSync(y4m).size : 0} bytes`);

    // J scans it with its (fake) camera and joins: nothing is pasted
    const joiner = await openBrowser('J', ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${y4m}`], ['camera']);
    await joiner.waitForSelector('button.hive-scan', { timeout: 30000 });
    await joiner.fill('input.hive-join-label', 'scanner');
    const t0 = Date.now();
    await joiner.locator('button.hive-scan').click();
    await joiner.waitForSelector('.hive-join-code b', { timeout: 60000 });
    const scannedIn = ((Date.now() - t0) / 1000).toFixed(1);
    const code = (await joiner.textContent('.hive-join-code b')).trim();
    check('J read the invite with the camera (the Join box holds exactly the owner\'s invite)', (await joiner.inputValue('textarea.hive-join-invite')).trim() === invite, `${scannedIn} s to the pairing code`);
    await owner.waitForSelector('.hive-code', { timeout: 60000 });
    const shown = await owner.textContent('.hive-code');
    await owner.locator('button.hive-yes').click();
    await joiner.waitForSelector('.hive-browser-member', { timeout: 120000 });
    check('the codes match and J joined the hive', shown.includes(code) && shown.includes('scanner'), `code ${code}`);
    check('the camera is stopped after the scan', (await joiner.locator('video.hive-scan-video').count()) === 0);
  } catch (e) {
    check('drive', false, e.message.split('\n')[0]);
    console.log(log.filter(l => /hive|error|fail|camera|scan|qr/i.test(l)).slice(-25).join('\n'));
  } finally {
    for (const c of contexts) { try { await c.close(); } catch { } }
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
  }
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})();
