// The hive across networks on BrowserStack (2026-12-16, Lore; TJ: "using it to test SpawnGen hive will be VERY helpful"). Two BrowserStack
// sessions (Apple Silicon Macs by default: real GPUs) open the LIVE Studio with a public tracker; browser 1 creates the hive, browser 2 joins
// with the invite (the codes match, Yes). Then this machine's desktop app joins the same hive (`hive join`) and `hive probe` sends a slice
// only a browser's WebGPU can serve: the work crosses from a BrowserStack data centre to this machine and the bytes must match a local run.
// A reload keeps the owner. Hive 0.3.8 / Swarm 0.3.14 / RTC 2.5.18 brought TURN for peers that cannot reach each other directly.
// STUDIO_URL (default the live Pages site), TRACKER_URL (default the public hub), BS_OS / BS_OS_VERSION for browser 1, BS_OS2 /
// BS_OS2_VERSION for browser 2 (default the same as browser 1). Needs a Release build of SpawnGen.Server (SERVER_DLL). Processes stopped by
// PID; the temp folder is removed; the sessions are marked passed or failed on BrowserStack.
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const bs = require('./browserstack');
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
const STUDIO = process.env.STUDIO_URL || 'https://lostbeard.github.io/SpawnGen/';
const TRACKER_URL = process.env.TRACKER_URL || 'wss://hub.spawndev.com:44365/announce';
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-bs-'));
const env = { ...process.env, DOTNET_ROOT: path.dirname(DOTNET), DOTNET_MULTILEVEL_LOOKUP: '0' };
const children = [];

function start(args) {
  const p = spawn(DOTNET, args, { env, stdio: ['pipe', 'pipe', 'pipe'] });
  p.out = '';
  p.stdout.on('data', d => { p.out += d.toString(); });
  p.stderr.on('data', d => { p.out += d.toString(); });
  children.push(p);
  return p;
}
async function until(fn, ms, what) {
  for (let t = 0; t < ms; t += 500) { if (await fn()) return true; await new Promise(r => setTimeout(r, 500)); }
  throw new Error('timed out waiting for ' + what);
}

(async () => {
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  const sessions = [];
  const log = [];
  const url = STUDIO + (STUDIO.includes('?') ? '&' : '?') + 'hivetracker=' + encodeURIComponent(TRACKER_URL);
  try {
    if (!fs.existsSync(SERVER_DLL)) throw new Error('no SpawnGen.Server build at ' + SERVER_DLL);
    const openBrowser = async (name, osName, osVersion) => {
      const browser = await bs.connect({ os: osName, osVersion, name: `hive ${name}` });
      const page = await (await browser.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
      sessions.push({ browser, page });
      page.on('console', m => log.push(`${name} ${m.type()}: ${m.text().slice(0, 240)}`));
      page.on('pageerror', e => log.push(`${name} pageerror: ${e.message.slice(0, 240)}`));
      await page.goto(url, { timeout: 120000 });
      await page.waitForSelector('canvas', { timeout: 180000 });
      const gpu = await page.evaluate(() => { try { const c = document.createElement('canvas').getContext('webgl2'); const e = c.getExtension('WEBGL_debug_renderer_info'); return c.getParameter(e.UNMASKED_RENDERER_WEBGL); } catch (x) { return '?'; } });
      console.log(`  ${name}: ${gpu}`);
      await page.getByRole('button', { name: 'Hive', exact: true }).click();
      return page;
    };

    // 1. browser 1 (a BrowserStack machine) creates the hive
    const owner = await openBrowser('owner', process.env.BS_OS, process.env.BS_OS_VERSION);
    await owner.waitForSelector('button.hive-create', { timeout: 60000 });
    await owner.fill('input.hive-join-label', 'bs-owner');
    await owner.locator('button.hive-create').click();
    await owner.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 180000 });
    const ownerId = await owner.getAttribute('.hive-browser-member', 'data-device');
    check('a BrowserStack browser creates the hive: owner and first member', !!ownerId, ownerId?.slice(0, 16));

    const addDevice = async () => {
      await owner.locator('button.hive-add').click();
      await owner.waitForSelector('textarea.hive-invite', { timeout: 60000 });
      return (await owner.inputValue('textarea.hive-invite')).trim();
    };
    const confirmOnOwner = async (code, label) => {
      await owner.waitForSelector('.hive-code', { timeout: 180000 });
      const shown = await owner.textContent('.hive-code');
      await owner.locator('button.hive-yes').click();
      await owner.waitForSelector('.hive-result', { timeout: 120000 });
      return { matched: shown.includes(code) && shown.includes(label), shown, result: (await owner.textContent('.hive-result')).trim() };
    };

    // 2. browser 2 (another BrowserStack machine) joins
    const invite1 = await addDevice();
    check('the owner shows an invite', /^[0-9a-f]{100,}$/.test(invite1));
    const second = await openBrowser('second', process.env.BS_OS2 || process.env.BS_OS, process.env.BS_OS2_VERSION || process.env.BS_OS_VERSION);
    await second.waitForSelector('textarea.hive-join-invite', { timeout: 60000 });
    await second.fill('textarea.hive-join-invite', invite1);
    await second.fill('input.hive-join-label', 'bs-second');
    const tJoin = Date.now();
    await second.locator('button.hive-join').click();
    await second.waitForSelector('.hive-join-code b', { timeout: 180000 });
    const code2 = (await second.textContent('.hive-join-code b')).trim();
    const c2 = await confirmOnOwner(code2, 'bs-second');
    check('the owner shows the code the second browser shows', c2.matched, `second ${code2}; owner "${c2.shown.trim()}"`);
    await second.waitForSelector('.hive-browser-member', { timeout: 180000 });
    const secondId = await second.getAttribute('.hive-browser-member', 'data-device');
    check('the second BrowserStack browser joined (a member, not the owner)', c2.result.startsWith('Paired') && secondId && secondId !== ownerId
      && (await second.getAttribute('.hive-browser-member', 'data-owner')) === 'false', `${c2.result}; ${secondId?.slice(0, 16)}; ${((Date.now() - tJoin) / 1000).toFixed(1)} s`);

    // 3. this machine's desktop app joins across networks and sends a slice only a browser can serve
    await owner.waitForSelector('button.hive-add', { timeout: 60000 });
    const invite2 = await addDevice();
    const probe = path.join(ROOT, 'probe');
    const join = start([SERVER_DLL, 'hive', 'join', '--folder', probe, '--label', 'nv-desktop', invite2]);
    await until(() => /code with the owner device: \d{6}/.test(join.out) || join.exitCode !== null, 180000, 'the desktop code');
    if (join.exitCode !== null && !/code with the owner device/.test(join.out)) throw new Error('hive join: ' + join.out.trim().slice(-300));
    const c3 = await confirmOnOwner(join.out.match(/code with the owner device: (\d{6})/)[1], 'nv-desktop');
    await until(() => join.exitCode !== null, 120000, 'the desktop to finish joining');
    check('the desktop app here joins the BrowserStack-owned hive', c3.matched && join.exitCode === 0, join.out.trim().split('\n').pop());
    const backend = await owner.getAttribute('.hive-browser-member', 'data-backend');
    const tProbe = Date.now();
    const sent = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'probe', '--folder', probe, '--backend', backend, '--seconds', '180'], { env, encoding: 'utf8', timeout: 400000 });
    const said = (sent.stdout + sent.stderr).trim().split('\n').filter(l => l.startsWith('probe:')).pop() || (sent.stdout + sent.stderr).trim().slice(-300);
    const servedBy = (said.match(/served by ([0-9a-f]{64})/) || [])[1];
    check(`a BrowserStack browser serves this machine's ${backend} slice across networks; bytes match`, sent.status === 0 && said.includes('bytes match') && [ownerId, secondId].includes(servedBy),
      `${said.slice(0, 140)}; ${servedBy === ownerId ? 'the owner' : servedBy === secondId ? 'the second browser' : '?'}; ${((Date.now() - tProbe) / 1000).toFixed(1)} s`);

    // 4. a reload keeps the owner
    await owner.reload({ timeout: 120000 });
    await owner.waitForSelector('canvas', { timeout: 180000 });
    await owner.getByRole('button', { name: 'Hive', exact: true }).click();
    await owner.waitForSelector('.hive-browser-member', { timeout: 180000 });
    check('after a reload the owner is still owner and member, the same device',
      (await owner.getAttribute('.hive-browser-member', 'data-owner')) === 'true' && (await owner.getAttribute('.hive-browser-member', 'data-device')) === ownerId);
  } catch (e) {
    check('drive', false, bs.mask(e.message.split('\n')[0]));
    const join = children.find(c => c.spawnargs.includes('join'));
    if (join) console.log('hive join output: ' + join.out.trim().slice(-600));
  } finally {
    const failed = results.filter(r => !r).length;
    console.log(log.filter(l => /hive|swarm|rtc|ice|turn|error|fail/i.test(l)).slice(-40).join('\n'));
    for (const s of sessions) {
      try { await bs.markSession(s.page, !failed, failed ? `${failed} checks failed` : 'hive across networks passed'); } catch { }
      try { await s.browser.close(); } catch { }
    }
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
    console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
    process.exit(failed ? 1 : 0);
  }
})();
