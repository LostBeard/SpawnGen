// Which of the two builds a device gets (index.html, tools/light-build.sh): an iPhone the light one, everything else the page's own; ?light= chooses by hand; without light/ the page starts all the same; the engine's worker takes the page's build.
//   STUDIO_URL=<a site with light/> node drive-light.js
const { chromium } = require('playwright-core'), URL_ = process.env.STUDIO_URL || 'http://localhost:5310/', CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const IPHONE = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 Safari/604.1', MAC = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15', IPAD = IPHONE.replace('iPhone; CPU iPhone OS', 'iPad; CPU OS');
const phone = { width: 402, height: 874 }, pad = { width: 1032, height: 1376 }, desk = { width: 1400, height: 800 };
const cases = [ // name, address, options of the browser context, light?, what is refused
  ['Chrome on a computer', '', { viewport: desk, screen: desk }, false], ['an iPhone', '', { userAgent: IPHONE, viewport: phone, screen: phone, hasTouch: true, isMobile: true }, true], ['Chrome on an iPhone (CriOS)', '', { userAgent: IPHONE.replace('Version/26.0', 'CriOS/150.0'), viewport: phone, screen: phone, hasTouch: true, isMobile: true }, true],
  ["an iPhone that asks for the desktop's page", '', { userAgent: MAC, viewport: phone, screen: phone, hasTouch: true }, true], ['an iPad', '', { userAgent: IPAD, viewport: pad, screen: pad, hasTouch: true }, false], ['an iPad that says it is a Mac', '', { userAgent: MAC, viewport: pad, screen: pad, hasTouch: true }, false],
  ['Safari on a Mac', '', { userAgent: MAC, viewport: desk, screen: desk }, false], ['?light=1 on a computer', '?light=1', { viewport: desk, screen: desk }, true], ['?light=0 on an iPhone', '?light=0', { userAgent: IPHONE, viewport: phone, screen: phone, hasTouch: true, isMobile: true }, false],
  ['an iPhone, and the site has no light build', '', { userAgent: IPHONE, viewport: phone, screen: phone, hasTouch: true, isMobile: true }, false, /\/light\/main\.classic\.js/], ["the engine's worker, light", '?light=1&engine=worker', { viewport: desk, screen: desk }, true, null, true], ["the engine's worker, the page's own build", '?engine=worker', { viewport: desk, screen: desk }, false, null, true] ];
(async () => {
  const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] }); let failed = 0;
  for (const [name, query, options, light, refuse, worker] of cases) {
    const context = await browser.newContext(options), page = await context.newPage(), asked = [], errors = []; context.on('request', r => { if (/dotnet\.native\..*\.wasm|main\.classic\.js/.test(r.url())) asked.push(new URL(r.url()).pathname); }); page.on('pageerror', e => errors.push(e.message.slice(0, 160)));
    if (options.hasTouch) await context.addInitScript(() => Object.defineProperty(Navigator.prototype, 'maxTouchPoints', { get: () => 5 }));   // Chrome says 1, iPhones and iPads say 5
    if (refuse) await context.route(refuse, r => r.fulfill({ status: 404, body: 'no' })); let up = false; const t = Date.now();
    try {
      await page.goto(URL_ + query); await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => b.textContent.includes('Examples')), null, { timeout: 60000 }); up = true;
      if (worker) { await page.waitForTimeout(1500); await page.click('button:has-text("Examples")'); await page.click('.menu li:has-text("Upscale a picture")'); await page.waitForTimeout(800); await page.click('button:has-text("Queue")'); for (let i = 0; i < 60 && asked.filter(a => /main\.classic\.js/.test(a)).length < 2; i++) await page.waitForTimeout(500); await page.waitForTimeout(1500); }
    } catch (e) { errors.push(e.message.slice(0, 160)); }
    const native = asked.filter(a => /native/.test(a)), starts = asked.filter(a => /main\.classic\.js/.test(a)), right = native.length > 0 && native.every(a => /\/light\//.test(a) === light) && (!worker || starts.length >= 2 && starts.every(a => /\/light\//.test(a) === light)), said = await page.evaluate(() => window.spawngenLight).catch(() => '?'), ok = up && right && said === light && !errors.length; if (!ok) failed++;
    console.log(`${ok ? 'PASS' : 'FAIL'} ${name}: ${light ? 'the light build' : "the page's own build"}, up after ${((Date.now() - t) / 1000).toFixed(1)} s${ok ? '' : ` | up ${up}, light ${said}, asked for ${[...new Set(asked)].join(' ')} | ${errors.join(' | ')}`}`); await context.close();
  }
  await browser.close(); console.log(`${cases.length - failed} of ${cases.length} checks passed`); process.exit(failed ? 1 : 0);
})().catch(e => { console.error('SCRIPT ERROR', e.message.slice(0, 400)); process.exit(2); });
