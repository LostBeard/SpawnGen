// The browser's hive membership survives (2026-11-30, Lore; Swarm 0.2.10 SwarmKey.LoadOrCreateAsync over SpawnJS.Cryptography 2.2.0): a real
// tracker, SpawnGen.Server A as owner and member, SpawnGen.Server B (no hive) serving the second origin. Page B joins with A's invite; after a
// RELOAD it is a member again with the same device id (the non-extractable key from IndexedDB, the membership from localStorage) and A sees
// it; a second tab C of that origin clicks "Make this the hive tab" and becomes the member, the same device, while B stops; "Leave the hive"
// in C forgets it, and after a reload C is not a member. Processes stopped by PID; the temp folder is removed.
const { chromium } = require('playwright-core');
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
const TRACKER_DLL = process.env.TRACKER_DLL || path.join(__dirname, '..', 'hive-tracker', 'bin', 'Release', 'net10.0', 'HiveTracker.dll');
const TRACKER_URL = process.env.TRACKER_URL || '';
const TRACKER_PORT = 5591, OWNER_PORT = 5292, PLAIN_PORT = 5293;
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-persist-'));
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
    // TRACKER_URL (e.g. wss://hub.spawndev.com:44365/announce): meet through that tracker instead of one started here
    if (!TRACKER_URL) {
      const tracker = start([TRACKER_DLL], { ASPNETCORE_URLS: `http://127.0.0.1:${TRACKER_PORT}` });
      await until(() => tracker.out.includes('Now listening'), 30000, 'the tracker');
    }
    const owner = path.join(ROOT, 'owner'), hive = path.join(ROOT, 'server-hive'), probe = path.join(ROOT, 'probe');
    const init = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'init', '--owner', owner, '--tracker', TRACKER_URL || `ws://127.0.0.1:${TRACKER_PORT}/announce`, '--folder', hive, '--label', 'desktop'], { env, encoding: 'utf8' });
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

    const deviceB = await pageB.getAttribute('.hive-browser-member', 'data-device');
    const ownerSessions = async () => JSON.parse(await (await fetch(`http://127.0.0.1:${OWNER_PORT}/hive/status`)).text()).sessions;
    await until(async () => (await ownerSessions()) >= 1, 60000, 'the owner to meet the browser');
    const openPanel = async (page) => { await page.waitForSelector('canvas', { timeout: 120000 }); await page.getByRole('button', { name: 'Hive', exact: true }).click(); };

    // 1. a reload: the same device resumes by itself
    await pageB.reload();
    await openPanel(pageB);
    await pageB.waitForSelector('.hive-browser-member', { timeout: 120000 });
    const deviceAfter = await pageB.getAttribute('.hive-browser-member', 'data-device');
    check('after a reload the browser is a member again, the same device', deviceAfter === deviceB, `${deviceB?.slice(0, 16)} -> ${deviceAfter?.slice(0, 16)}`);
    await until(async () => (await ownerSessions()) >= 1, 90000, 'the owner to meet the reloaded browser');
    check('the owner meets it again', (await ownerSessions()) >= 1);

    // 2. a second tab takes over: the same device; the first tab stops
    const pageC = await context.newPage();
    await pageC.goto(`http://127.0.0.1:${PLAIN_PORT}/${process.env.ENGINE_WORKER === '1' ? '?engine=worker' : ''}`);
    await openPanel(pageC);
    await pageC.waitForSelector('button.hive-take', { timeout: 30000 });
    check('a second tab is not the hive tab', (await pageC.getAttribute('.hive-role', 'data-leader')) === 'false');
    await pageC.locator('button.hive-take').click();
    await pageC.waitForSelector('.hive-browser-member', { timeout: 120000 });
    const deviceC = await pageC.getAttribute('.hive-browser-member', 'data-device');
    await pageB.waitForSelector('.hive-role[data-leader="false"]', { timeout: 30000 });
    check('"Make this the hive tab" moves the membership, the same device', deviceC === deviceB && await pageB.locator('.hive-browser-member').count() === 0,
      `tab C ${deviceC?.slice(0, 16)}; tab B member shown: ${await pageB.locator('.hive-browser-member').count()}`);

    // 3. leave: forgotten, also after a reload
    await pageC.locator('button.hive-leave').click();
    await pageC.waitForSelector('textarea.hive-join-invite', { timeout: 30000 });
    await pageC.reload();
    await openPanel(pageC);
    await pageC.waitForTimeout(8000);
    // after C's reload tab B (already waiting) may lead: whichever leads offers Join, and neither is a member
    const leader = (await pageC.getAttribute('.hive-role', 'data-leader')) === 'true' ? pageC : pageB;
    if (leader === pageB) { await pageB.getByRole('button', { name: 'Hive', exact: true }).click(); await pageB.getByRole('button', { name: 'Hive', exact: true }).click(); }
    const members = await pageB.locator('.hive-browser-member').count() + await pageC.locator('.hive-browser-member').count();
    check('"Leave the hive" forgets it (after a reload, no tab is a member; the hive tab offers Join)', members === 0 && await leader.locator('textarea.hive-join-invite').count() === 1,
      `leader ${leader === pageC ? 'C' : 'B'}; members shown ${members}`);
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    await pageB.screenshot({ path: path.join(__dirname, 'out', 'hive-persist.png') });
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
