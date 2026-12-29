// Owner recovery by co-owners (2026-12-01, Lore; Swarm / Hive 0.3.0 owner takeover, designed with Seven and Data). A tracker (local, or
// TRACKER_URL) and SpawnGen.Server B serving the Studio (no hive). Browser A creates the hive and adds browser B "also as an owner", then the
// desktop app (hive join) as a plain member. A is LOST: its profile is closed and deleted. B takes over as owner, adds a new browser C (which
// pins the new root), and removes A. The desktop, offline during the takeover, starts again from its folder (`hive probe`): it catches up
// and its WebGPU slice is served by a browser, bytes matching. Processes stopped by PID; the temp folder is removed.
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
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-coowner-'));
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
  const contexts = {};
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

    const openBrowser = async (name) => {
      const context = await chromium.launchPersistentContext(path.join(ROOT, 'profile-' + name), {
        executablePath: CHROME, headless: true, viewport: { width: 1400, height: 1000 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
      });
      contexts[name] = context;
      const page = context.pages()[0] || await context.newPage();
      page.on('console', m => log.push(`${name} ${m.type()}: ${m.text().slice(0, 240)}`));
      page.on('pageerror', e => log.push(`${name} pageerror: ${e.message.slice(0, 240)}`));
      await page.goto(url);
      await page.waitForSelector('canvas', { timeout: 120000 });
      await page.getByRole('button', { name: 'Hive', exact: true }).click();
      return page;
    };
    const addDevice = async (owner, asOwner) => {
      await owner.waitForSelector('button.hive-add', { timeout: 60000 });
      const box = owner.locator('label.hive-make-owner input');
      if ((await box.isChecked()) !== asOwner) await box.click();
      await owner.locator('button.hive-add').click();
      await owner.waitForSelector('textarea.hive-invite', { timeout: 60000 });
      return (await owner.inputValue('textarea.hive-invite')).trim();
    };
    const confirmOn = async (owner, code, label) => {
      await owner.waitForSelector('.hive-code', { timeout: 120000 });
      const shown = await owner.textContent('.hive-code');
      await owner.locator('button.hive-yes').click();
      await owner.waitForSelector('.hive-result', { timeout: 60000 });
      return shown.includes(code) && shown.includes(label) && (await owner.textContent('.hive-result')).includes('Paired');
    };
    const joinBrowser = async (owner, name, asOwner) => {
      const invite = await addDevice(owner, asOwner);
      const page = await openBrowser(name);
      await page.waitForSelector('textarea.hive-join-invite', { timeout: 30000 });
      await page.fill('textarea.hive-join-invite', invite);
      await page.fill('input.hive-join-label', name);
      await page.locator('button.hive-join').click();
      await page.waitForSelector('.hive-join-code b', { timeout: 120000 });
      const ok = await confirmOn(owner, (await page.textContent('.hive-join-code b')).trim(), name);
      await page.waitForSelector('.hive-browser-member', { timeout: 120000 });
      return { page, ok, id: await page.getAttribute('.hive-browser-member', 'data-device') };
    };
    const reopen = async (page) => { const h = page.getByRole('button', { name: 'Hive', exact: true }); await h.click(); await h.click(); };

    // 1. A creates the hive; B joins as a co-owner; the desktop joins as a plain member
    const a = await openBrowser('A');
    await a.waitForSelector('button.hive-create', { timeout: 30000 });
    await a.fill('input.hive-join-label', 'A');
    await a.locator('button.hive-create').click();
    await a.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 120000 });
    const aId = await a.getAttribute('.hive-browser-member', 'data-device');
    check('A created the hive and nudges for a second owner', (await a.locator('.hive-nudge').count()) === 1);
    const bJoin = await joinBrowser(a, 'B', true);
    const b2 = bJoin.page;
    await until(async () => { await reopen(b2); return (await b2.locator('.hive-coowner').count()) === 1; }, 60000, 'B to see it is a co-owner');
    await reopen(a);
    check('B joined as a co-owner (A lists it as an owner; the nudge is gone)', bJoin.ok
      && (await a.getAttribute(`.hive-devices li[data-key="${bJoin.id}"]`, 'data-owner')) === 'true' && (await a.locator('.hive-nudge').count()) === 0);
    const inviteDesk = await addDevice(a, false);
    const desk = path.join(ROOT, 'desktop');
    const join = start([SERVER_DLL, 'hive', 'join', '--folder', desk, '--label', 'desktop', inviteDesk]);
    await until(() => /code with the owner device: \d{6}/.test(join.out), 120000, 'the desktop code');
    const deskOk = await confirmOn(a, join.out.match(/code with the owner device: (\d{6})/)[1], 'desktop');
    await until(() => join.exitCode !== null, 60000, 'the desktop to finish joining');
    check('the desktop joined as a plain member', deskOk && join.exitCode === 0);
    // the desktop stays offline from here until step 4

    // the desktop comes online once (as a new device does): its handshakes carry the registry with it to B. Swarm does not yet push a newer
    // registry over open sessions (asked of Seven), so without this B would take over from a registry without the desktop.
    const backend0 = await a.getAttribute('.hive-browser-member', 'data-backend');
    const first = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'probe', '--folder', desk, '--backend', backend0, '--seconds', '90'], { env, encoding: 'utf8', timeout: 300000 });
    check('the desktop comes online once; a browser serves its slice', first.status === 0 && first.stdout.includes('bytes match'), first.stdout.trim().split(String.fromCharCode(10)).pop());
    // the co-owner must have the latest registry (the desktop in it) before A is lost: a takeover signs from the co-owner's registry
    const bDevices = async () => { await reopen(b2); return (await b2.locator('.hive-devices li').allTextContents()).join(' | '); };
    await until(async () => (await bDevices()).includes('desktop'), 60000, 'B to learn the registry with the desktop');
        // 2. A is lost: its browser data is gone
    await contexts.A.close(); delete contexts.A;
    fs.rmSync(path.join(ROOT, 'profile-A'), { recursive: true, force: true });

    // 3. B takes over, adds C, removes A
    await reopen(b2);
    await b2.locator('button.hive-takeover').click();
    await b2.locator('button.hive-takeover-yes').click();
    await b2.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 60000 });
    const bNotice = (await b2.locator('.hive-notices li').first().textContent()) || '';
    check('B took over as owner (and shows the notice with its code)', /took over as owner \(code [A-Z2-7]{4}-[A-Z2-7]{4}-[A-Z2-7]{4}-[A-Z2-7]{4}\)/.test(bNotice), bNotice.trim());
    const cJoin = await joinBrowser(b2, 'C', false);
    check('after the takeover, B adds a new browser C (C pins the new root)', cJoin.ok && !!cJoin.id, cJoin.id?.slice(0, 16));
    await reopen(b2);
    await b2.locator(`.hive-devices li[data-key="${aId}"] button.hive-remove`).click();
    await until(async () => (await b2.locator(`.hive-devices li[data-key="${aId}"]`).count()) === 0, 30000, 'A to be removed');
    check('B removed the lost browser A', true);

    // the owner removes a CONNECTED device: C is told and stops within seconds (Swarm 0.3.2 pushes the registry over open sessions)
    const t0 = Date.now();
    await b2.locator(`.hive-devices li[data-key="${cJoin.id}"] button.hive-remove`).click();
    await until(async () => { await reopen(cJoin.page); return (await cJoin.page.locator('.hive-removed').count()) === 1; }, 30000, 'C to learn it was removed');
    check('a connected device the owner removes is told within seconds and stops', (await cJoin.page.locator('.hive-browser-member').count()) === 0,
      `${((Date.now() - t0) / 1000).toFixed(1)} s`);

    // 4. the desktop, offline during all of that, starts from its folder, catches up, and its slice is served
    const backend = await b2.getAttribute('.hive-browser-member', 'data-backend');
    const sent = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'probe', '--folder', desk, '--backend', backend, '--seconds', '90'], { env, encoding: 'utf8', timeout: 300000 });
    const said = (sent.stdout + sent.stderr).trim().split('\n').filter(l => l.startsWith('probe:')).pop() || (sent.stdout + sent.stderr).trim().slice(-300);
    const servedBy = (said.match(/served by ([0-9a-f]{64})/) || [])[1];
    if (process.env.ENGINE_WORKER === '1') {
      const there = () => log.some(l => l.includes('the slice runs in DedicatedWorkerGlobalScope'));
      for (let i = 0; i < 50 && !there(); i++) await new Promise(r => setTimeout(r, 100));   // spawnSync held the console's messages back
      check('the slice ran in the worker, not in the page', there());
    }
    check('the desktop (offline during the takeover) catches up; a browser serves its slice; bytes match',
      sent.status === 0 && said.includes('bytes match') && [bJoin.id, cJoin.id].includes(servedBy), said.slice(0, 140));
    check('the desktop keeps its trust state for its next start', fs.existsSync(path.join(desk, 'trust.bin')));
    if (!(sent.status === 0 && said.includes('bytes match'))) {
      console.log('--- probe output ---' + String.fromCharCode(10) + (sent.stdout + sent.stderr).split(String.fromCharCode(10)).filter(l => !/^\s*$/.test(l)).slice(-40).join(String.fromCharCode(10)));
      console.log('--- browsers (hive) ---' + String.fromCharCode(10) + log.filter(l => /hive|swarm|refus|reject|version|handshake|registry|rotation/i.test(l)).slice(-25).join(String.fromCharCode(10)));
    }
  } catch (e) {
    check('drive', false, e.message.split('\n')[0]);
    console.log(log.filter(l => /hive|error|fail|refused|conflict/i.test(l)).slice(-30).join('\n'));
  } finally {
    for (const c of Object.values(contexts)) { try { await c.close(); } catch { } }
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
  }
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})();
