// What other browsers on BrowserStack's Macs offer a page with a model: WebGPU, shared memory, their own file system. Playwright's builds of Firefox and WebKit (not Safari itself), Edge as well.
const pw = require('playwright-core'), bs = require('./browserstack'); const user = process.env.BROWSERSTACK_USERNAME, key = process.env.BROWSERSTACK_ACCESS_KEY;
const one = async ([browser, type]) => {
  const caps = { browser, browser_version: 'latest', os: 'OS X', os_version: 'Golden Gate', name: 'what ' + browser + ' offers', build: 'ILGPU.ML Qwen4', 'browserstack.username': user, 'browserstack.accessKey': key, 'client.playwrightVersion': require('playwright-core/package.json').version }; let b;
  try {
    b = await pw[type].connect(`wss://cdp.browserstack.com/playwright?caps=${encodeURIComponent(JSON.stringify(caps))}`, { timeout: 120000 }); const p = await b.newPage(); await p.goto('https://lostbeard.github.io/SpawnDev.ILGPU.ML/', { waitUntil: 'load', timeout: 90000 }); await p.waitForTimeout(12000);
    return `${browser} ${b.version()}: ` + JSON.stringify(await p.evaluate(async () => { let gpu = 'none'; try { const a = await navigator.gpu?.requestAdapter(); gpu = a ? `${a.info?.vendor} ${a.info?.architecture}, binding ${(a.limits.maxStorageBufferBindingSize / 2 ** 30).toFixed(1)} GB` : navigator.gpu ? 'no adapter' : 'no navigator.gpu'; } catch (e) { gpu = String(e).slice(0, 100); }
      let opfs = 'none'; try { opfs = (await navigator.storage.getDirectory()) ? 'yes' : 'no'; } catch (e) { opfs = String(e).slice(0, 80); } return { gpu, isolated: self.crossOriginIsolated, opfs, ua: navigator.userAgent.slice(-60) }; }));
  } catch (e) { return `${browser}: ${bs.mask(e.message).slice(0, 220)}`; } finally { await b?.close().catch(() => { }); }
};
Promise.all([['playwright-firefox', 'firefox'], ['playwright-webkit', 'webkit'], ['edge', 'chromium']].map(async x => console.log(await one(x)))).then(() => process.exit(0));
