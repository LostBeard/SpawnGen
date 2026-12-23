// What grows while zooming in a large workflow (written when a test's time limit had killed Chrome and Playwright called it "Target crashed"; the page was only slow): JS heap, wasm memory and the renderer process while zooming, one line a second. NODES, STUDIO_URL as in drive-perf.js (which writes the workflow).
const { chromium } = require('playwright-core'); const { execSync } = require('child_process'); const path = require('path');
const URL = process.env.STUDIO_URL || 'http://localhost:5280/', CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe', mode = process.argv[2] || 'wheel';
(async () => {
  const server = await chromium.launchServer({ executablePath: CHROME, headless: true }), pid = server.process().pid, browser = await chromium.connect(server.wsEndpoint()), page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
  const cdp = await page.context().newCDPSession(page); let dead = false; page.on('crash', () => { dead = true; console.log('CRASHED'); }); page.on('pageerror', e => console.log('PAGEERROR', e.message.slice(0, 200)));
  await page.goto(URL); await page.waitForSelector('canvas'); await page.waitForTimeout(3500); await page.setInputFiles('input[accept=".json,.png"]', path.join(__dirname, 'out', 'perf-workflow.json')); await page.waitForTimeout(2500); await page.keyboard.press('f'); await page.waitForTimeout(1500); console.log((await page.textContent('.status')).trim());
  await cdp.send('Performance.enable'); await page.evaluate(() => { window.__n = 0; const f = () => { window.__n++; requestAnimationFrame(f); }; f(); });
  const line = async when => { const m = Object.fromEntries((await cdp.send('Performance.getMetrics')).metrics.map(x => [x.name, x.value])), n = await page.evaluate(() => { const k = window.__n; window.__n = 0; return k; });
    const mb = execSync(`powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \\"ParentProcessId=${pid}\\" | ForEach-Object { $t=if($_.CommandLine -match '--type=([a-z-]+)'){$matches[1]}else{'?'}; '{0}:{1:N0}' -f $t,((Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue).PrivateMemorySize64/1MB) }"`).toString().trim().split(/\s+/).filter(x => /renderer|gpu/.test(x)).join(' '); console.log(`${when}: heap ${(m.JSHeapUsedSize / 2 ** 20).toFixed(0)} MB, frames ${n}, processes ${mb} MB`); };
  await line('before'); await page.mouse.move(800, 450);
  for (let s = 0; s < 14 && !dead; s++) {
    const t = Date.now(); let i = 0; try { while (Date.now() - t < 1000 && !dead) { if (mode === 'wheel') await page.mouse.wheel(0, i++ % 2 ? 120 : -120); else await page.keyboard.press('f'); await page.waitForTimeout(30); } await line(`${s + 1} s of ${mode}`); } catch (e) { console.log('stopped:', e.message.split('\n')[0].slice(0, 120)); break; }
  }
  await browser.close().catch(() => {}); await server.kill();
})().catch(e => { console.log('FAILED', e.message.slice(0, 200)); process.exit(1); });
