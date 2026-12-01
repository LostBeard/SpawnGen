// The Studio's hive leader election (2026-11-30, Lore): ONE tab per origin holds the browser's hive membership (Web Lock "spawngen-hive",
// SpawnGen.Studio.Run.HiveLeadership). Two tabs of the same origin: exactly one is the leader (the Hive panel says so); close it and the other
// takes over. No GPU work. STUDIO_URL (default local :5300).
const { chromium } = require('playwright-core');
const path = require('path');
const fs = require('fs');
const URL = process.env.STUDIO_URL || 'http://localhost:5300/';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PROFILE = path.join(__dirname, 'out', 'hive-leader-profile');

(async () => {
  fs.rmSync(PROFILE, { recursive: true, force: true });
  const context = await chromium.launchPersistentContext(PROFILE, {
    executablePath: CHROME, headless: true, viewport: { width: 1400, height: 900 },
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
  });
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  const problems = [];
  async function open() {
    const page = await context.newPage();
    page.on('pageerror', e => problems.push('PAGEERROR ' + e.message));
    await page.goto(URL);
    await page.waitForSelector('canvas', { timeout: 120000 });
    await page.getByRole('button', { name: 'Hive', exact: true }).click();
    await page.waitForSelector('.hive-role');
    return page;
  }
  const role = async page => (await page.getAttribute('.hive-role', 'data-leader')) === 'true';
  async function waitRole(page, want, ms) {
    for (let i = 0; i < ms / 200; i++) { if (await role(page) === want) return true; await page.waitForTimeout(200); }
    return await role(page) === want;
  }

  const first = await open();
  check('the first tab becomes the leader', await waitRole(first, true, 10000));
  const second = await open();
  await second.waitForTimeout(1500);
  check('the second tab is not', !(await role(second)) && await role(first), `first ${await role(first)}, second ${await role(second)}`);
  check('the panel says which', (await second.textContent('.hive-role')).includes('Another tab'));
  await first.close();
  check('closing the leader hands the membership to the other tab', await waitRole(second, true, 15000));
  check('no page errors', problems.length === 0, problems.join(' | ').slice(0, 300));
  await context.close();
  fs.rmSync(PROFILE, { recursive: true, force: true });
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
