// Two devices on a deployed site (TJ 2026-12-07: on the HF Space, with two devices, one said "connected to 0 device(s)" while the other
// said 1). Two Chrome profiles (two devices) open SITE_URL with the default tracker (hub.spawndev.com) unless TRACKER_URL is given; the
// first creates a hive, the second joins by invite, the codes are compared and confirmed. Then both panels' "connected to N device(s)" are
// read every 2 s for WATCH_SECONDS (REOPEN=0: as the open panel shows it, no reopen between readings), with the console's hive lines, and both must say 1 (each sees the other) for the last 20 s.
// Usage: SITE_URL=https://lostbeard-spawngen.static.hf.space/ node drive-hive-live-sessions.js
const { chromium } = require('playwright-core');
const fs = require('fs');
const os = require('os');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const SITE_URL = process.env.SITE_URL || 'https://lostbeard-spawngen.static.hf.space/';
const WATCH_SECONDS = +(process.env.WATCH_SECONDS || 90);
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-live-'));
const url = SITE_URL + (process.env.TRACKER_URL ? (SITE_URL.includes('?') ? '&' : '?') + 'hivetracker=' + encodeURIComponent(process.env.TRACKER_URL) : '');

(async () => {
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  const contexts = [];
  const log = [];
  const t0 = Date.now();
  const stamp = () => ((Date.now() - t0) / 1000).toFixed(1).padStart(6);
  try {
    const openBrowser = async (name) => {
      const context = await chromium.launchPersistentContext(path.join(ROOT, 'profile-' + name), {
        executablePath: CHROME, headless: true, viewport: { width: 1400, height: 900 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
      });
      contexts.push(context);
      const page = context.pages()[0] || await context.newPage();
      page.on('console', m => log.push(`${stamp()} ${name} ${m.type()}: ${m.text().slice(0, 300)}`));
      page.on('pageerror', e => log.push(`${stamp()} ${name} pageerror: ${e.message.slice(0, 300)}`));
      await page.goto(url);
      await page.waitForSelector('canvas', { timeout: 180000 });
      await page.getByRole('button', { name: 'Hive', exact: true }).click();
      return page;
    };
    const status = async (page) => page.evaluate(() => {
      const p = [...document.querySelectorAll('.hive-panel p')].map(e => e.textContent.trim()).find(t => /connected to \d+ device/.test(t)) || '';
      const m = p.match(/connected to (\d+) device/);
      const devices = document.querySelectorAll('.hive-devices li').length;
      return { sessions: m ? +m[1] : -1, devices };
    });

    const owner = await openBrowser('owner');
    await owner.waitForSelector('button.hive-create', { timeout: 60000 });
    await owner.fill('input.hive-join-label', 'live-owner');
    await owner.locator('button.hive-create').click();
    await owner.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 120000 });
    check('the first browser created a hive', true);

    await owner.locator('button.hive-add').click();
    await owner.waitForSelector('textarea.hive-invite', { timeout: 60000 });
    const invite = (await owner.inputValue('textarea.hive-invite')).trim();
    const second = await openBrowser('second');
    await second.waitForSelector('textarea.hive-join-invite', { timeout: 60000 });
    await second.fill('textarea.hive-join-invite', invite);
    await second.fill('input.hive-join-label', 'live-second');
    await second.locator('button.hive-join').click();
    await second.waitForSelector('.hive-join-code b', { timeout: 120000 });
    const code = (await second.textContent('.hive-join-code b')).trim();
    await owner.waitForSelector('.hive-code', { timeout: 120000 });
    const shown = await owner.textContent('.hive-code');
    await owner.locator('button.hive-yes').click();
    await owner.waitForSelector('.hive-result', { timeout: 60000 });
    const result = (await owner.textContent('.hive-result')).trim();
    check('the second browser paired', shown.includes(code) && result.startsWith('Paired'), `${code}; ${result}`);
    await second.waitForSelector('.hive-browser-member', { timeout: 120000 });

    const samples = [];
    const reopen = async (page) => { const h = page.getByRole('button', { name: 'Hive', exact: true }); await h.click(); await h.click(); };
    for (let t = 0; t < WATCH_SECONDS; t += 2) {
      if (process.env.REOPEN !== '0') { await reopen(owner); await reopen(second); }
      const a = await status(owner), b = await status(second);
      samples.push({ t, a, b });
      console.log(`${stamp()} owner: ${a.sessions} session(s), ${a.devices} device(s) listed | second: ${b.sessions} session(s), ${b.devices} listed`);
      await new Promise(r => setTimeout(r, 2000));
    }
    const tail = samples.filter(s => s.t >= WATCH_SECONDS - 20);
    check('both devices say they are connected to 1 device (the last 20 s)', tail.every(s => s.a.sessions === 1 && s.b.sessions === 1),
      tail.map(s => `${s.a.sessions}/${s.b.sessions}`).join(' '));
    check('both list 2 devices', tail.every(s => s.a.devices === 2 && s.b.devices === 2));
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    await owner.screenshot({ path: path.join(__dirname, 'out', 'hive-live-owner.png') });
    await second.screenshot({ path: path.join(__dirname, 'out', 'hive-live-second.png') });
  } catch (e) {
    check('drive', false, e.message.split('\n')[0]);
  } finally {
    const hiveLines = log.filter(l => /hive|swarm|rtc|session|tracker|error|fail/i.test(l));
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    fs.writeFileSync(path.join(__dirname, 'out', 'hive-live-console.log'), log.join('\n'));
    console.log(`console: ${log.length} lines (out/hive-live-console.log); hive-related tail:\n` + hiveLines.slice(-40).join('\n'));
    for (const c of contexts) { try { await c.close(); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
  }
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})();
