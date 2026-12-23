// Drives the Studio in headless Chrome: real pointer/keyboard events on the canvas, checks via the toolbar status text and screenshots.
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const OUT = path.join(__dirname, 'out');
fs.mkdirSync(OUT, { recursive: true });
const URL = process.env.STUDIO_URL || 'http://localhost:5280/';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';

(async () => {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 }, acceptDownloads: true });
  const logs = [];
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') logs.push(m.type() + ': ' + m.text()); });
  page.on('pageerror', e => logs.push('PAGEERROR ' + e.message));

  const status = async () => (await page.textContent('.status')).trim();
  const shot = async n => page.screenshot({ path: `${OUT}/${n}.png` });
  const undoEnabled = async () => !(await page.getAttribute('button[title^="Undo"]', 'disabled') !== null);
  const results = [];
  const check = (name, ok, detail) => { results.push({ name, ok }); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };

  // Waits for a change instead of a fixed time: a busy PC took longer than 400 ms for the wheel's zoom now and then (2026-12-17).
  const until = async (is, ms = 5000) => { for (const end = Date.now() + ms; ; await page.waitForTimeout(50)) { if (await is()) return true; if (Date.now() > end) return false; } };

  await page.goto(URL);
  await page.waitForSelector('canvas');
  await require('./tab-offset')(page);
  await page.waitForTimeout(3500);
  const s0 = await status();
  check('example graph loads', /^7 nodes, 9 links/.test(s0), s0);

  // Drag the KSampler by its title bar.
  await page.mouse.move(1040, 234);
  await page.mouse.down();
  for (let i = 1; i <= 8; i++) await page.mouse.move(1040 + i * 15, 234 + i * 15);
  await page.mouse.up();
  check('dragging a node enables undo', await until(undoEnabled));
  await shot('drive-2-dragged');
  await page.keyboard.press('Control+z');
  check('ctrl+z undoes the drag', await until(async () => !(await undoEnabled())));

  // Wheel zoom at the cursor.
  const zoom = async () => parseInt((await status()).match(/(\d+)%/)[1]);
  const z0 = await zoom(); // 100 after the initial fit
  await page.mouse.move(800, 450);
  await page.mouse.wheel(0, -400);
  check('wheel zooms in', await until(async () => (await zoom()) > z0), `${z0}% -> ${await zoom()}%`);
  await page.mouse.click(200, 700); // deselect first: F fits the selection when there is one
  await page.keyboard.press('f');
  check('F fits the view again', await until(async () => (await zoom()) === z0), `${await zoom()}%`);

  // Double-click empty canvas: node search, add a node.
  await page.mouse.dblclick(200, 700);
  await page.waitForSelector('.search input');
  await shot('drive-3-search');
  await page.keyboard.type('preview');
  let listed = [];
  check('search filters the node list', await until(async () => { listed = await page.locator('.search li').allTextContents(); return listed.length >= 1 && listed.every(t => /preview/i.test(t)) && listed.some(t => /Preview Image/i.test(t)); }), listed.join(' | '));
  await page.keyboard.press('Enter');
  check('Enter in search places the node', await until(async () => /^8 nodes/.test(await status())), await status());
  await page.keyboard.press('Control+z');
  check('undo removes the placed node', await until(async () => /^7 nodes/.test(await status())), await status());

  // The seed's "control after generate" combo sits right under the seed: pick a mode.
  await page.mouse.click(1030, 378);
  await page.waitForSelector('.widget-edit select');
  await page.selectOption('.widget-edit select', 'increment');
  check('control after generate combo closes after a pick', await until(async () => (await page.locator('.widget-edit').count()) === 0));

  // Edit a widget in place: KSampler steps row (below the control row).
  await page.mouse.click(1030, 404);
  await page.waitForSelector('.widget-edit input');
  await shot('drive-4-widget-edit');
  await page.keyboard.press('Control+a');
  await page.keyboard.type('4');
  await page.keyboard.press('Enter');
  check('widget editor closes on Enter', await until(async () => (await page.locator('.widget-edit').count()) === 0));
  await shot('drive-5-after-edit');

  // Dragging along a number widget scrubs it (one step per 8 px): 4 + 6 steps = 10, and no editor opens.
  await page.mouse.move(1030, 404);
  await page.mouse.down();
  for (let i = 1; i <= 6; i++) await page.mouse.move(1030 + i * 8, 404);
  await page.mouse.up();
  await page.waitForTimeout(300);
  check('dragging a number widget scrubs it without opening the editor', (await page.locator('.widget-edit').count()) === 0);

  // Save the workflow and read what was downloaded.
  const [download] = await Promise.all([page.waitForEvent('download'), page.click('.toolbar button:has-text("Export")')]);
  const savePath = `${OUT}/saved-workflow.json`;
  await download.saveAs(savePath);
  const saved = JSON.parse(fs.readFileSync(savePath, 'utf8'));
  const sampler = saved.nodes.find(n => n.type === 'KSampler');
  check('saved workflow has the edited and scrubbed steps value', sampler && sampler.widgets_values[2] === 10, JSON.stringify(sampler && sampler.widgets_values));
  check('saved workflow has the chosen control mode', sampler && sampler.widgets_values[1] === 'increment', JSON.stringify(sampler && sampler.widgets_values));
  check('saved workflow has all nodes and links', saved.nodes.length === 7 && saved.links.length === 9, `${saved.nodes.length} nodes ${saved.links.length} links`);

  // Open ComfyUI's stock workflow through the file input.
  await page.setInputFiles('input[type=file]', path.join(__dirname, 'comfy-default-workflow.json'));
  await page.waitForTimeout(1200);
  check('opens a ComfyUI workflow', /^7 nodes, 9 links/.test(await status()), await status());
  await shot('drive-6-comfy-default');

  // Right-click the canvas: menu.
  await page.mouse.click(200, 760, { button: "right" });
  await page.waitForSelector('.menu');
  const items = await page.locator('.menu li').allTextContents();
  check('context menu on the canvas', items.some(i => /Add node/.test(i)), items.join(' | '));
  await shot('drive-7-menu');

  console.log('\nconsole warnings/errors:', logs.length ? '\n' + logs.slice(0, 10).join('\n') : 'none');
  const failed = results.filter(r => !r.ok).length;
  console.log(`\n${results.length - failed}/${results.length} passed`);
  await browser.close();
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
