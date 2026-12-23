// The minimap in the real page: an overview in the bottom right corner; clicking it moves the view (the canvas picture changes), the Map button
// hides it. Look at out/minimap-1.png (overview with the view rectangle) and out/minimap-2.png (after a click near its top left).
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const URL = process.env.STUDIO_URL || 'http://localhost:5280/';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';

(async () => {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
  const problems = [];
  page.on('console', m => { if (m.type() === 'error') problems.push(m.text()); });
  page.on('pageerror', e => problems.push('PAGEERROR ' + e.message));
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  // Pictures are compared by eye's measure, not bit by bit: the real GPU draws a pixel or two one level off now and then. The pixels that differ by more than 8 levels:
  const shot = async () => (await page.locator('canvas').screenshot()).toString('base64');
  const apart = (a, b) => page.evaluate(async ([a, b]) => { const px = async s => { const i = await createImageBitmap(await (await fetch('data:image/png;base64,' + s)).blob()), c = new OffscreenCanvas(i.width, i.height), g = c.getContext('2d'); g.drawImage(i, 0, 0); return g.getImageData(0, 0, i.width, i.height).data; }; const [x, y] = [await px(a), await px(b)]; let n = 0; for (let i = 0; i < x.length; i += 4) if (Math.max(Math.abs(x[i] - y[i]), Math.abs(x[i + 1] - y[i + 1]), Math.abs(x[i + 2] - y[i + 2])) > 8) n++; return n; }, [a, b]);
  const canvasBox = async () => await page.locator('canvas').boundingBox();

  await page.goto(URL);
  await page.waitForSelector('canvas');
  await page.waitForTimeout(3500);
  // Zoom in so there is more graph than view: the view rectangle is then smaller than the map.
  const box = await canvasBox();
  await page.mouse.move(box.x + 400, box.y + 300);
  for (let i = 0; i < 4; i++) await page.mouse.wheel(0, -300);
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(OUT, 'minimap-1.png') });
  const before = await shot();
  // waits for the picture to become what is asked for, not a fixed time: a busy PC draws later
  const until = async (is, ms = 5000) => { for (const end = Date.now() + ms; ; await page.waitForTimeout(50)) { if (await is()) return true; if (Date.now() > end) return false; } };

  // A click near the top left of the minimap (200x140 at the bottom right with a 12 px margin).
  const mapLeft = box.x + box.width - 12 - 200, mapTop = box.y + box.height - 12 - 140;
  await page.mouse.click(mapLeft + 25, mapTop + 20);
  // the picture once it has stopped changing: taken while a frame was still to come, it never came back later
  const still = async () => { let last = await shot(); for (let same = 0; same < 3;) { await page.waitForTimeout(120); const now = await shot(); same = (await apart(now, last)) === 0 ? same + 1 : 0; last = now; } return last; };
  const moved = await until(async () => (await apart(await shot(), before)) > 100);
  await page.screenshot({ path: path.join(OUT, 'minimap-2.png') });
  const after = await still();
  check('a click on the minimap moves the view', moved);

  await page.click('button:has-text("Map")');
  const hides = await until(async () => (await apart(await shot(), after)) > 1000);
  await page.click('button:has-text("Map")');
  check('the Map button hides and shows it', hides && await until(async () => (await apart(await shot(), after)) === 0), hides ? '' : 'it stays');
  check('no browser errors', problems.length === 0, problems.join(' | '));
  await browser.close();
  process.exit(results.every(Boolean) ? 0 : 1);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
