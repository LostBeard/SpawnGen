// node check-result-file.js <file> [...]: runs the drives' result checks (result-checks.js) on saved result files in installed Chrome: the
// picture decodes, is not one flat colour, and an animated one shows no latent grid in any sampled frame (GRID_STEP, GRID_LIMIT as in
// drive-example-variants.js). Exit code 1 when any file has a problem. Red-check: TJ's 2026-12-13 LTX clip must fail, a good clip must pass.
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');
const { checkResultBlobs } = require('./result-checks');

const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const TYPES = { '.webp': 'image/webp', '.png': 'image/png', '.gif': 'image/gif', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg' };

(async () => {
  const files = process.argv.slice(2);
  if (!files.length) { console.log('usage: node check-result-file.js <file> [...]'); process.exit(2); }
  const browser = await chromium.launch({ executablePath: CHROME, headless: true });
  const page = await browser.newPage();
  page.on('console', m => { if (m.text().startsWith('[frames]')) console.log('  ' + m.text()); });
  // a secure origin (https), or the page has no ImageDecoder and animated frames cannot be checked
  await page.route('https://check.local/', r => r.fulfill({ body: '<html><body></body></html>', contentType: 'text/html' }));
  await page.goto('https://check.local/');
  let failed = 0;
  for (const file of files) {
    const type = TYPES[path.extname(file).toLowerCase()];
    if (!type) { console.log(`SKIP ${file}: unknown type`); continue; }
    // the file reaches the page as a Blob through a route, never through the page's heap as a string
    const url = 'https://check.local/f/' + encodeURIComponent(path.basename(file));
    await page.route(url, r => r.fulfill({ body: fs.readFileSync(file), contentType: type, headers: { 'access-control-allow-origin': '*' } }));
    const problems = await page.evaluate(
      `(async () => { const b = await (await fetch(${JSON.stringify(url)})).blob();
         return (${checkResultBlobs.toString()})({ blobs: [new Blob([b], { type: ${JSON.stringify(type)} })],
           step: ${+(process.env.GRID_STEP || 8)}, limit: ${+(process.env.GRID_LIMIT || 0.10)} }); })()`);
    console.log(`${problems.length ? 'FAIL' : 'OK  '} ${file}`);
    for (const p of problems) console.log('  ' + p);
    if (problems.length) failed++;
  }
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
