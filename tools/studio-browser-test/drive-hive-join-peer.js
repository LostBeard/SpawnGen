// Joins a hive another machine created (a teammate's PC), for the real two-machine check: INVITE (the owner's invite text), SITE_URL
// (default the HF Space). Writes out/join-peer-code.txt with the 6-digit code to compare with the owner, waits (WAIT_MINUTES, 10) until the
// owner confirms, then every 5 s logs the panel's "connected to N device(s)"; after 30 s queues EXAMPLE on "This browser", waits for it,
// and saves the canvas (out/join-peer-canvas.png) and the Hive panel's activity (out/join-peer-activity.txt). Keeps the page open for
// STAY_MINUTES (5) after that so the owner can run its side, then closes. Profile out/join-peer-profile (removed at the end).
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const SITE_URL = process.env.SITE_URL || 'https://lostbeard-spawngen.static.hf.space/';
const INVITE = (process.env.INVITE || '').trim();
const EXAMPLE = process.env.EXAMPLE || 'Text to image (SD-Turbo, 1 step)';
const OUT = path.join(__dirname, 'out');
const PROFILE = path.join(OUT, 'join-peer-profile');
const log = m => { const line = `${new Date().toISOString().slice(11, 19)} ${m}`; console.log(line); fs.appendFileSync(path.join(OUT, 'join-peer.log'), line + '\n'); };

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  fs.rmSync(path.join(OUT, 'join-peer.log'), { force: true });
  const context = await chromium.launchPersistentContext(PROFILE, {
    executablePath: CHROME, headless: true, viewport: { width: 1600, height: 900 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
  });
  const page = context.pages()[0] || await context.newPage();
  page.on('console', m => { const t = m.text(); if (/hive|swarm|rtc|ice|turn|tracker|pair|error|fail/i.test(t)) log('console ' + m.type() + ' ' + t.slice(0, 300)); });
  page.on('pageerror', e => log('pageerror ' + e.message.slice(0, 300)));
  try {
    await page.goto(SITE_URL);
    await page.waitForSelector('canvas', { timeout: 180000 });
    const hive = page.getByRole('button', { name: 'Hive', exact: true });
    await hive.click();
    await page.waitForSelector('textarea.hive-join-invite', { timeout: 60000 });
    await page.fill('textarea.hive-join-invite', INVITE);
    await page.fill('input.hive-join-label', 'lore-nv1080-rtx2060');
    await page.locator('button.hive-join').click();
    await page.waitForSelector('.hive-join-code b', { timeout: parseInt(process.env.CODE_MINUTES || '5', 10) * 60000 });
    const code = (await page.textContent('.hive-join-code b')).trim();
    fs.writeFileSync(path.join(OUT, 'join-peer-code.txt'), code);
    log('CODE ' + code);
    await page.waitForSelector('.hive-browser-member', { timeout: parseInt(process.env.WAIT_MINUTES || '10', 10) * 60000 });
    log('JOINED ' + ((await page.locator('.hive-join-result').first().textContent().catch(() => '')) || '').trim());
    const count = async () => ((await page.textContent('.hive-browser-member').catch(() => '')) || '').match(/connected to (\d+) device/)?.[1] ?? '?';
    for (let t = 0; t < 30; t += 5) { log(`connected to ${await count()} device(s); ${await page.locator('.hive-devices li').count()} listed`); await page.waitForTimeout(5000); }
    await page.click('button:has-text("Examples")'); await page.waitForSelector('.menu');
    await page.locator('.menu li', { hasText: EXAMPLE }).first().click(); await page.waitForTimeout(2000);
    await page.selectOption('select.engine', { label: 'This browser (WebGPU)' }).catch(() => {});
    const runs = async () => parseInt((((await page.textContent('.toolbar')) || '').match(/History \((\d+)\)/) || [])[1] || '0', 10);
    const before = await runs(), t0 = Date.now();
    await page.locator('button:has-text("Queue")').click();
    while (Date.now() - t0 < 600000) {
      await page.waitForTimeout(2000);
      const status = ((await page.textContent('.status').catch(() => '')) || '');
      if ((await runs()) > before && !/Running|Queued/.test(status)) break;
    }
    log(`prompt done in ${Math.round((Date.now() - t0) / 1000)} s; connected to ${await count()} device(s)`);
    if (!(await page.locator('.hive-panel').count())) await hive.click();
    const activity = ((await page.locator('.hive-activity').first().textContent().catch(() => '')) || '').replace(/\s+/g, ' ').trim();
    fs.writeFileSync(path.join(OUT, 'join-peer-activity.txt'), activity);
    log('ACTIVITY ' + activity.slice(0, 600));
    await page.screenshot({ path: path.join(OUT, 'join-peer-canvas.png') });
    const stay = parseInt(process.env.STAY_MINUTES || '5', 10) * 60000;
    for (let t = 0; t < stay; t += 30000) { log(`connected to ${await count()} device(s)`); await page.waitForTimeout(30000); }
  } catch (e) {
    log('ERROR ' + e.message.split('\n')[0]);
    await page.screenshot({ path: path.join(OUT, 'join-peer-error.png') }).catch(() => {});
  } finally {
    await context.close();
    fs.rmSync(PROFILE, { recursive: true, force: true });
    log('DONE');
  }
})();
