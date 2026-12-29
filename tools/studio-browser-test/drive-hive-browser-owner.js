// A hive made of browsers, no desktop owner (2026-12-01, Lore; TJ: "the Hive window does not allow creating a Hive"). A tracker (a local
// SpawnDev.RTC.ServerApp, or TRACKER_URL such as wss://hub.spawndev.com:44365/announce) and SpawnGen.Server B serving the Studio (no hive).
// Browser 1 (its own profile) clicks "Create a hive": it is the owner and the first member. "Add a device": browser 2 (another profile, so
// another device) joins with the invite, the codes match, Yes. The owner adds the desktop app too (`hive join`), whose `hive probe` sends a
// slice that needs WebGPU: one of the browsers serves it, the bytes match a local run. After a reload the owner is still owner and member.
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
const TRACKER_PORT = 5591, PLAIN_PORT = 5293;
const TRACKER_URL = process.env.TRACKER_URL || `ws://127.0.0.1:${TRACKER_PORT}/announce`;
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-bowner-'));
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
    const dir = path.join(ROOT, 'b');
    const b = start([SERVER_DLL, '--urls', `http://127.0.0.1:${PLAIN_PORT}`, `--SpawnGen:ModelsPath=${path.join(dir, 'models')}`,
      `--SpawnGen:OutputPath=${path.join(dir, 'output')}`, `--SpawnGen:InputPath=${path.join(dir, 'input')}`,
      `--SpawnGen:TempPath=${path.join(dir, 'temp')}`, `--SpawnGen:UserPath=${path.join(dir, 'user')}`]);
    await until(() => b.out.includes('Now listening'), 120000, 'the server');
    const url = `${process.env.PAGE_URL || `http://127.0.0.1:${PLAIN_PORT}/`}?hivetracker=${encodeURIComponent(TRACKER_URL)}${process.env.ENGINE_WORKER === '1' ? '&engine=worker' : ''}`;

    const openBrowser = async (name) => {
      const context = await chromium.launchPersistentContext(path.join(ROOT, 'profile-' + name), {
        executablePath: CHROME, headless: true, viewport: { width: 1400, height: 900 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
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
    const reopenPanel = async (page) => { const hive = page.getByRole('button', { name: 'Hive', exact: true }); await hive.click(); await hive.click(); };

    // 1. browser 1 creates the hive
    const owner = await openBrowser('owner');
    await owner.waitForSelector('button.hive-create', { timeout: 30000 });
    await owner.fill('input.hive-join-label', 'owner-browser');
    await owner.locator('button.hive-create').click();
    await owner.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 120000 });
    const ownerId = await owner.getAttribute('.hive-browser-member', 'data-device');
    check('"Create a hive": the browser is the owner and its first member', !!ownerId, ownerId?.slice(0, 16));

    const addDevice = async () => {
      await owner.locator('button.hive-add').click();
      await owner.waitForSelector('textarea.hive-invite', { timeout: 60000 });
      return (await owner.inputValue('textarea.hive-invite')).trim();
    };
    const confirmOnOwner = async (code, label) => {
      await owner.waitForSelector('.hive-code', { timeout: 120000 });
      const shown = await owner.textContent('.hive-code');
      await owner.locator('button.hive-yes').click();
      await owner.waitForSelector('.hive-result', { timeout: 60000 });
      return { matched: shown.includes(code) && shown.includes(label), shown, result: (await owner.textContent('.hive-result')).trim() };
    };

    // 2. browser 2 joins the browser-owned hive
    const invite1 = await addDevice();
    check('the owner browser shows an invite', /^[0-9a-f]{100,}$/.test(invite1));
    const qrPaths = await owner.locator('.hive-qr svg path').count();
    const qrBox = await owner.locator('.hive-qr svg').boundingBox();
    check('the invite is also shown as a QR code', qrPaths === 1 && qrBox && qrBox.width >= 150, `${qrBox ? Math.round(qrBox.width) : 0} px`);
    // a short window: the panel stays inside it and scrolls, so the whole QR code can be reached (TJ: on the Space it ran off the bottom)
    await owner.setViewportSize({ width: 1280, height: 600 });
    await owner.waitForTimeout(300);
    const panel = await owner.evaluate(() => { const p = document.querySelector('.hive-panel'); const r = p.getBoundingClientRect(); return { bottom: r.bottom, h: innerHeight, scrolls: p.scrollHeight > p.clientHeight }; });
    await owner.locator('.hive-qr svg').scrollIntoViewIfNeeded();
    const qrSeen = await owner.evaluate(() => { const r = document.querySelector('.hive-qr svg').getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight; });
    const closeSeen = await owner.evaluate(() => { const r = document.querySelector('.hive-panel .set-head').getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight; });
    check('in a short window the panel stays inside it, the QR code scrolls into view, the header stays put',
      panel.bottom <= panel.h && panel.scrolls && qrSeen && closeSeen, `panel bottom ${Math.round(panel.bottom)} of ${panel.h}; scrolls ${panel.scrolls}; QR seen ${qrSeen}; header seen ${closeSeen}`);
    await owner.setViewportSize({ width: 1400, height: 900 });
    const second = await openBrowser('second');
    await second.waitForSelector('textarea.hive-join-invite', { timeout: 30000 });
    await second.fill('textarea.hive-join-invite', invite1);
    await second.fill('input.hive-join-label', 'second-browser');
    await second.locator('button.hive-join').click();
    await second.waitForSelector('.hive-join-code b', { timeout: 120000 });
    const code2 = (await second.textContent('.hive-join-code b')).trim();
    const c2 = await confirmOnOwner(code2, 'second-browser');
    check('the owner browser shows the code the second browser shows', c2.matched, `second ${code2}; owner "${c2.shown.trim()}"`);
    await second.waitForSelector('.hive-browser-member', { timeout: 120000 });
    const secondId = await second.getAttribute('.hive-browser-member', 'data-device');
    check('the second browser joined (a member, not the owner)', c2.result.startsWith('Paired') && secondId && secondId !== ownerId
      && (await second.getAttribute('.hive-browser-member', 'data-owner')) === 'false', `${c2.result}; ${secondId?.slice(0, 16)}`);

    // 3. the desktop app joins the browser-owned hive and sends a slice only a browser can serve
    await owner.waitForSelector('button.hive-add', { timeout: 30000 });
    const invite2 = await addDevice();
    const probe = path.join(ROOT, 'probe');
    const join = start([SERVER_DLL, 'hive', 'join', '--folder', probe, '--label', 'desktop', invite2]);
    await until(() => /code with the owner device: \d{6}/.test(join.out), 120000, 'the desktop code');
    const c3 = await confirmOnOwner(join.out.match(/code with the owner device: (\d{6})/)[1], 'desktop');
    await until(() => join.exitCode !== null, 60000, 'the desktop to finish joining');
    check('the desktop app joins the browser-owned hive', c3.matched && join.exitCode === 0, join.out.trim().split('\n').pop());
    const backend = await owner.getAttribute('.hive-browser-member', 'data-backend');
    const sent = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'probe', '--folder', probe, '--backend', backend, '--seconds', '90'], { env, encoding: 'utf8', timeout: 300000 });
    const said = (sent.stdout + sent.stderr).trim().split('\n').filter(l => l.startsWith('probe:')).pop() || (sent.stdout + sent.stderr).trim().slice(-300);
    const servedBy = (said.match(/served by ([0-9a-f]{64})/) || [])[1];
    if (process.env.ENGINE_WORKER === '1') {
      const there = () => log.some(l => l.includes('the slice runs in DedicatedWorkerGlobalScope'));
      for (let i = 0; i < 50 && !there(); i++) await new Promise(r => setTimeout(r, 100));   // spawnSync held the console's messages back
      check('the slice ran in the worker, not in the page', there());
    }
    check('a browser serves the desktop\'s WebGPU slice; bytes match', sent.status === 0 && said.includes('bytes match') && [ownerId, secondId].includes(servedBy),
      `${said.slice(0, 120)}; ${servedBy === ownerId ? 'the owner' : servedBy === secondId ? 'the second browser' : '?'}`);

    // 5 (after the reload check below runs first): see the end
    // 4. a reload keeps the owner
    await owner.reload();
    await owner.waitForSelector('canvas', { timeout: 120000 });
    await owner.getByRole('button', { name: 'Hive', exact: true }).click();
    await owner.waitForSelector('.hive-browser-member', { timeout: 120000 });
    check('after a reload the owner browser is still owner and member, the same device',
      (await owner.getAttribute('.hive-browser-member', 'data-owner')) === 'true' && (await owner.getAttribute('.hive-browser-member', 'data-device')) === ownerId);
    // 5. the owner leaves (TJ: an owner could neither leave nor join another hive): the second browser drops it, Create / Join come back,
    // and a new hive is a NEW hive (the old owner key is deleted)
    const hiveBefore = await owner.evaluate(() => document.querySelector('.hive-browser-member').dataset.device);
    await owner.locator('button.hive-owner-leave').click();
    const warning = (await owner.textContent('.hive-owner-leave-confirm')).trim();
    check('the owner is warned before leaving (no other owner: nobody could manage the hive)', /nobody will be able to add or remove devices/.test(warning), warning.slice(0, 90));
    await owner.locator('button.hive-owner-leave-yes').click();
    await owner.waitForSelector('button.hive-create', { timeout: 30000 });
    check('after leaving, Create a hive and Join are offered again', (await owner.locator('button.hive-join').count()) === 1 && (await owner.locator('.hive-browser-member').count()) === 0);
    const reopen = async (page) => { const h = page.getByRole('button', { name: 'Hive', exact: true }); await h.click(); await h.click(); };
    // the other devices drop the owner that left (Swarm 0.3.6: a device removing itself pushes the registry before it closes its sessions)
    const tDrop = Date.now();
    await until(async () => { await reopen(second); return (await second.locator(`.hive-devices li[data-key="${ownerId}"]`).count()) === 0; }, 30000, 'the second browser to drop the owner');
    check('the other devices drop the owner that left', true, `${((Date.now() - tDrop) / 1000).toFixed(1)} s`);
    await owner.fill('input.hive-join-label', 'owner-browser');
    await owner.locator('button.hive-create').click();
    await owner.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 120000 });
    const devicesNow = await owner.locator('.hive-devices li').count();
    check('creating again makes a new hive (only this browser in it)', devicesNow === 1, `${devicesNow} device(s)`);
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    await owner.screenshot({ path: path.join(__dirname, 'out', 'hive-browser-owner.png') });
  } catch (e) {
    check('drive', false, e.message.split('\n')[0]);
    console.log(log.filter(l => /hive|error|fail/i.test(l)).slice(-30).join('\n'));
  } finally {
    for (const c of contexts) { try { await c.close(); } catch { } }
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
  }
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})();
