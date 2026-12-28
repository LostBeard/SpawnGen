// Remesh Mesh and Decimate Mesh in the real page, on the page's GPU: remesh.json, a cube of edge 2 (larger than the remesher's grid) becomes a solid body and then 500 triangles. Look at out/remesh-*.png. STUDIO_URL: a server's page, or a published Studio (the browser's own engine).
const { chromium } = require('playwright-core'), fs = require('fs'), path = require('path'); const { cubeGlb } = require('./make-test-glb');
const OUT = path.join(__dirname, 'out'); fs.mkdirSync(OUT, { recursive: true }); const URL = process.env.STUDIO_URL || 'http://localhost:5280/', CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
(async () => {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-webgpu-developer-features'] }), page = await browser.newPage({ viewport: { width: 1400, height: 800 } });
  const problems = [], results = []; page.on('console', m => { if (m.type() === 'error') problems.push(m.text().slice(0, 300)); }); page.on('pageerror', e => problems.push('PAGEERROR ' + e.message.slice(0, 300)));
  const check = (name, ok, detail) => { results.push(!!ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + String(detail).slice(0, 300) + ']' : '')); }, toast = async () => (await page.locator('.toast').count()) ? (await page.textContent('.toast')).trim() : '';
  const cube = path.join(OUT, 'remesh-cube.glb'); fs.writeFileSync(cube, cubeGlb());
  await page.goto(URL); await page.waitForSelector('canvas'); await page.waitForTimeout(3500);
  await page.setInputFiles('.toolbar label:has-text("Open") input[type=file]', path.join(__dirname, 'remesh.json')); await page.waitForTimeout(1500);
  check('the workflow opens with its 5 nodes, and none is missing', /5 nodes/.test(await page.textContent('.status')) && !/missing|not known|unknown/i.test(await toast()), await toast());
  await page.mouse.move(700, 700); await page.keyboard.press('Control+a'); await page.waitForTimeout(300);
  await page.setInputFiles('.toolbar label:has-text("Upload") input[type=file]', cube); await page.waitForTimeout(2500); check('the upload is chosen in Load 3D', /chose it in Load 3D/.test(await toast()), await toast()); await page.screenshot({ path: path.join(OUT, 'remesh-graph.png') });
  const runs = async () => parseInt(((await page.textContent('.toolbar')).match(/History \((\d+)\)/) || [])[1] || '0', 10), before = await runs(); await page.click('button.primary'); const t = Date.now();
  while (Date.now() - t < 60000 && ((await runs()) === before || /Running|Queued/.test(await page.textContent('.status')))) await page.waitForTimeout(300); check('it runs', (await runs()) > before, `${Date.now() - t} ms ${await toast()}`);
  await page.click('button:has-text("History")'); await page.waitForSelector('.hist-entry'); await page.click('.hist-entry button:has-text("View 3D model")'); await page.waitForSelector('.glbviewer[data-ready="1"]', { timeout: 20000 }); await page.waitForTimeout(800);
  const tris = await page.evaluate(() => document.querySelector('.glbviewer').dataset.triangles); check('the viewer shows 500 triangles, or one less', tris === '500' || tris === '499', tris); await page.screenshot({ path: path.join(OUT, 'remesh-viewer.png') }); await page.keyboard.press('Escape'); await page.waitForTimeout(300);
  check('no browser errors', problems.length === 0, problems.join(' | ')); await browser.close(); process.exit(results.every(Boolean) ? 0 : 1);
})().catch(e => { console.error('SCRIPT ERROR', e.message.slice(0, 600)); process.exit(2); });
