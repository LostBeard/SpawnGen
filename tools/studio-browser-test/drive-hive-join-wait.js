// A join whose owner never answers (2026-12-07: joining across two machines showed nothing for minutes, with no way out). A local tracker and
// SpawnGen.Server serving the Studio; browser 1 creates a hive, shows an invite, and closes. Browser 2 joins with that invite: the panel must
// say it is connecting and count the seconds, add what to check after 45 s, and Cancel must end the attempt with "Not joined: cancelled."
// and give Join back. Processes stopped by PID; the temp folder is removed.
const { chromium } = require('playwright-core');
const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
const TRACKER_DLL = process.env.TRACKER_DLL || path.join(__dirname, '..', 'hive-tracker', 'bin', 'Release', 'net10.0', 'HiveTracker.dll');
const TRACKER_PORT = 5591, PLAIN_PORT = 5293;
const TRACKER_URL = `ws://127.0.0.1:${TRACKER_PORT}/announce`;
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-wait-'));
const env = { ...process.env, DOTNET_ROOT: path.dirname(DOTNET), DOTNET_MULTILEVEL_LOOKUP: '0' };
const children = [];
function start(args, extraEnv = {}) {
  const p = spawn(DOTNET, args, { env: { ...env, ...extraEnv }, stdio: ['pipe', 'pipe', 'pipe'] });
  p.out = ''; p.stdout.on('data', d => { p.out += d; }); p.stderr.on('data', d => { p.out += d; });
  children.push(p); return p;
}
async function until(fn, ms, what) {
  for (let t = 0; t < ms; t += 250) { if (await fn()) return true; await new Promise(r => setTimeout(r, 250)); }
  throw new Error('timed out waiting for ' + what);
}

(async () => {
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  const contexts = [];
  try {
    const tracker = start([TRACKER_DLL], { ASPNETCORE_URLS: `http://127.0.0.1:${TRACKER_PORT}` });
    await until(() => tracker.out.includes('Now listening'), 30000, 'the tracker');
    const dir = path.join(ROOT, 'b');
    const b = start([SERVER_DLL, '--urls', `http://127.0.0.1:${PLAIN_PORT}`, `--SpawnGen:ModelsPath=${path.join(dir, 'models')}`,
      `--SpawnGen:OutputPath=${path.join(dir, 'output')}`, `--SpawnGen:InputPath=${path.join(dir, 'input')}`,
      `--SpawnGen:TempPath=${path.join(dir, 'temp')}`, `--SpawnGen:UserPath=${path.join(dir, 'user')}`]);
    await until(() => b.out.includes('Now listening'), 120000, 'the server');
    const url = `${process.env.PAGE_URL || `http://127.0.0.1:${PLAIN_PORT}/`}?hivetracker=${encodeURIComponent(TRACKER_URL)}${process.env.ENGINE_WORKER === '1' ? '&engine=worker' : ''}`;
    const open = async (name) => {
      const context = await chromium.launchPersistentContext(path.join(ROOT, 'profile-' + name), {
        executablePath: CHROME, headless: true, viewport: { width: 1400, height: 900 }, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
      });
      contexts.push(context);
      const page = context.pages()[0] || await context.newPage();
      await page.goto(url); await page.waitForSelector('canvas', { timeout: 120000 });
      await page.getByRole('button', { name: 'Hive', exact: true }).click();
      return { context, page };
    };
    const owner = await open('owner');
    await owner.page.waitForSelector('button.hive-create', { timeout: 30000 });
    await owner.page.locator('button.hive-create').click();
    await owner.page.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 120000 });
    await owner.page.locator('button.hive-add').click();
    await owner.page.waitForSelector('textarea.hive-invite', { timeout: 60000 });
    const invite = (await owner.page.inputValue('textarea.hive-invite')).trim();
    await owner.context.close();   // nobody will answer the invite now
    check('the owner made an invite and went away', /^[0-9a-f]{100,}$/.test(invite));

    const { page } = await open('joiner');
    await page.waitForSelector('textarea.hive-join-invite', { timeout: 30000 });
    await page.fill('textarea.hive-join-invite', invite);
    await page.locator('button.hive-join').click();
    await page.waitForSelector('.hive-join-waiting', { timeout: 10000 });
    const first = (await page.textContent('.hive-join-waiting')).trim();
    await page.waitForTimeout(3000);
    const later = (await page.textContent('.hive-join-waiting')).trim();
    const secs = s => parseInt((s.match(/(\d+) s/) || [])[1] || '-1', 10);
    check('the panel says it is connecting and counts the seconds', /Connecting to the owner device/.test(first) && secs(later) > secs(first), `${first} -> ${later}`);
    check('no hint before 45 s', (await page.locator('.hive-join-slow').count()) === 0);
    await page.waitForSelector('.hive-join-slow', { timeout: 60000 });
    check('after 45 s it says what to check', /Still connecting/.test(await page.textContent('.hive-join-slow')), (await page.textContent('.hive-join-waiting')).trim());
    await page.locator('button.hive-join-cancel').click();
    await page.waitForSelector('.hive-join-result', { timeout: 30000 });
    const result = (await page.textContent('.hive-join-result')).trim();
    fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
    await page.screenshot({ path: path.join(__dirname, 'out', 'hive-join-wait.png') });
    const joinButtons = await page.locator('button.hive-join').count();
    check('Cancel ends it and gives Join back', /cancelled/.test(result) && joinButtons === 1 && !(await page.locator('button.hive-join').isDisabled({ timeout: 2000 })),
      `${result}; Join buttons ${joinButtons}`);
  } catch (e) {
    check('drive', false, e.message.split('\n')[0]);
  } finally {
    for (const c of contexts) { try { await c.close(); } catch { } }
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
  }
  const failed = results.filter(r => !r).length;
  console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
  process.exit(failed ? 1 : 0);
})();
