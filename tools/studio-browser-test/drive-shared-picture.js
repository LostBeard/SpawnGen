// One picture shown by four nodes at once: two Load Image previews, and the Crop Image and Painter behind them. Each must show it, in the picture's own shape
// (600 x 300). Found 2026-12-23: only the first node that asked learned that a picture had loaded, so Crop Image stayed at "Loading the picture...".
//   STUDIO_URL (default http://localhost:8188/); the browser engine or the server, whichever the page starts with. Look at out/shared-picture.png.
const { chromium } = require('playwright-core');
const fs = require('fs'), path = require('path'), zlib = require('zlib');
const URL = process.env.STUDIO_URL || 'http://localhost:8188/';
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const OUT = path.join(__dirname, 'out'); fs.mkdirSync(OUT, { recursive: true });
function solidPng(w, h, [r, g, b]) {
  const crc = (buf) => { let c, t = []; for (let n = 0; n < 256; n++) { c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
    let x = 0xffffffff; for (const v of buf) x = t[(x ^ v) & 0xff] ^ (x >>> 8); return (x ^ 0xffffffff) >>> 0; };
  const chunk = (type, data) => { const len = Buffer.alloc(4); len.writeUInt32BE(data.length); const td = Buffer.concat([Buffer.from(type), data]);
    const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([len, td, c]); };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  const raw = Buffer.alloc((w * 3 + 1) * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) raw.set([r, g, b], y * (w * 3 + 1) + 1 + x * 3);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

const NAME = 'shared_picture_test.png';
const load = (id, y, links) => ({ id, type: 'LoadImage', pos: [20, y], size: [260, 300], flags: {}, order: id - 1, mode: 0, inputs: [],
  outputs: [{ name: 'IMAGE', type: 'IMAGE', links }, { name: 'MASK', type: 'MASK', links: [] }], properties: {}, widgets_values: [NAME, 'image'] });
const workflow = {
  last_node_id: 4, last_link_id: 2,
  nodes: [
    load(1, 60, [1]), load(2, 460, [2]),
    { id: 3, type: 'ImageCropV2', pos: [340, 60], size: [320, 520], flags: {}, order: 2, mode: 0, inputs: [{ name: 'image', type: 'IMAGE', link: 1 }],
      outputs: [{ name: 'IMAGE', type: 'IMAGE', links: [] }], properties: {}, widgets_values: [{ x: 0, y: 0, width: 600, height: 300 }] },
    { id: 4, type: 'Painter', pos: [720, 60], size: [320, 560], flags: {}, order: 3, mode: 0, inputs: [{ name: 'image', type: 'IMAGE', link: 2 }],
      outputs: [{ name: 'IMAGE', type: 'IMAGE', links: [] }, { name: 'MASK', type: 'MASK', links: [] }], properties: {}, widgets_values: ['', 512, 512, '#336699'] },
  ],
  links: [[1, 1, 0, 3, 0, 'IMAGE'], [2, 2, 0, 4, 0, 'IMAGE']], groups: [], config: {}, extra: {}, version: 0.4,
};

(async () => {
  const wfPath = path.join(OUT, 'shared-picture-workflow.json'), picPath = path.join(OUT, NAME);
  fs.writeFileSync(wfPath, JSON.stringify(workflow)); fs.writeFileSync(picPath, solidPng(600, 300, [255, 0, 255]));
  const browser = await chromium.launch({ executablePath: CHROME, headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  const problems = [];
  page.on('console', m => { if (m.type() === 'error') problems.push(m.text()); });
  page.on('pageerror', e => problems.push('PAGEERROR ' + e.message));
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };

  await page.goto(URL);
  await page.waitForSelector('canvas');
  await page.waitForTimeout(3500);
  await page.setInputFiles('input[accept*=".wav"]', picPath);
  await page.waitForTimeout(1000);
  await page.setInputFiles('input[accept=".json,.png"]', wfPath);

  // the boxes of connected magenta (red = blue, no green), bright or dimmed, left to right
  const boxes = () => page.evaluate(() => {
    const c = document.querySelector('canvas'), w = c.width, h = c.height, d = c.getContext('2d').getImageData(0, 0, w, h).data, seen = new Uint8Array(w * h), found = [];
    const hit = i => !seen[i] && d[i * 4] > 90 && d[i * 4 + 1] < 40 && Math.abs(d[i * 4] - d[i * 4 + 2]) < 12;
    for (let s = 0; s < w * h; s += 7) {
      if (!hit(s)) continue;
      const todo = [s]; seen[s] = 1; let x0 = w, x1 = 0, y0 = h, y1 = 0, n = 0;
      while (todo.length) {
        const i = todo.pop(), x = i % w, y = (i - x) / w; n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (j >= 0 && j < w * h && hit(j)) { seen[j] = 1; todo.push(j); }
      }
      if (n > 2000) found.push({ x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 });
    }
    return found.sort((a, b) => a.x - b.x || a.y - b.y);
  });
  let shown = [];
  for (let i = 0; i < 20 && shown.length < 4; i++) { await page.waitForTimeout(500); shown = await boxes(); }
  await page.waitForTimeout(500); shown = await boxes();
  await page.screenshot({ path: path.join(OUT, 'shared-picture.png') });
  check('all four nodes show the picture', shown.length === 4, JSON.stringify(shown));
  check('each in its own shape, twice as wide as high', shown.length > 0 && shown.every(b => Math.abs(b.w / b.h - 2) < 0.06), shown.map(b => (b.w / b.h).toFixed(2)).join(', '));
  check('no page errors', problems.length === 0, problems.slice(0, 3).join(' | '));
  await browser.close();
  process.exit(results.every(Boolean) ? 0 : 1);
})().catch(e => { console.error('SCRIPT ERROR', e); process.exit(2); });
