// BrowserStack Automate for the drives (TJ 2026-12-15; Data's BrowserStackRemote.cs and Seven's probes are the models): a remote Chrome on
// BrowserStack's real hardware (the Macs are Apple Silicon with fast GPUs; BrowserStack's Windows VMs have no GPU) through Playwright's
// CDP endpoint. Credentials come from BROWSERSTACK_USERNAME / BROWSERSTACK_ACCESS_KEY in the environment and are never printed (errors
// are masked). Sessions are shared with the crew (5 parallel): put your count on _DevComms/board.md and close every browser in a finally.
// Long page waits must keep the socket busy (BrowserStack closes a session whose socket is idle): poll the page every few seconds.
const { chromium } = require('playwright-core');

const user = process.env.BROWSERSTACK_USERNAME, key = process.env.BROWSERSTACK_ACCESS_KEY;
const mask = s => String(s).split(user || '\u0000').join('***').split(key || '\u0000').join('***');

/** Connects one BrowserStack session. opts: { os: 'OS X' | 'Windows', osVersion, browserVersion, name, build, local, localIdentifier }. */
async function connect(opts = {}) {
  if (!user || !key) throw new Error('BROWSERSTACK_USERNAME / BROWSERSTACK_ACCESS_KEY are not set');
  const caps = {
    browser: 'chrome', browser_version: opts.browserVersion || 'latest',
    os: opts.os || 'OS X', os_version: opts.osVersion || 'Golden Gate',
    name: opts.name || 'SpawnGen drive', build: opts.build || 'SpawnGen drives',
    'browserstack.username': user, 'browserstack.accessKey': key, 'browserstack.idleTimeout': '300',
    'client.playwrightVersion': require('playwright-core/package.json').version,
  };
  if (opts.local) { caps['browserstack.local'] = 'true'; if (opts.localIdentifier) caps['browserstack.localIdentifier'] = opts.localIdentifier; }
  try {
    return await chromium.connect(`wss://cdp.browserstack.com/playwright?caps=${encodeURIComponent(JSON.stringify(caps))}`, { timeout: 180000 });
  } catch (e) { throw new Error(mask(e.message)); }
}

/** As connect, but in the browser's ordinary window: { browser, context }. connect() gives contexts that Chrome treats as private windows, whose storage ends at some hundred MB (0.4 to 0.9 GB seen, 2026-12-24): no large
 *  model can be stored there. This goes through BrowserStack's DevTools endpoint, whose default context has the profile on the disk. */
async function connectOrdinary(opts = {}) {
  if (!user || !key) throw new Error('BROWSERSTACK_USERNAME / BROWSERSTACK_ACCESS_KEY are not set');
  const caps = { browser: 'chrome', browser_version: opts.browserVersion || 'latest', os: opts.os || 'OS X', os_version: opts.osVersion || 'Golden Gate', name: opts.name || 'SpawnGen drive', build: opts.build || 'SpawnGen drives',
    'browserstack.username': user, 'browserstack.accessKey': key, 'browserstack.idleTimeout': '300' };
  if (opts.local) { caps['browserstack.local'] = 'true'; if (opts.localIdentifier) caps['browserstack.localIdentifier'] = opts.localIdentifier; }
  try {
    const browser = await chromium.connectOverCDP(`wss://cdp.browserstack.com/puppeteer?caps=${encodeURIComponent(JSON.stringify(caps))}`, { timeout: 180000 });
    const context = browser.contexts()[0]; if (!context) { await browser.close(); throw new Error('the browser has no ordinary window'); }
    return { browser, context };
  } catch (e) { throw new Error(mask(e.message)); }
}

/** Reports the session result to BrowserStack's dashboard (passed / failed with a reason). */
async function markSession(page, passed, reason) {
  const action = { action: 'setSessionStatus', arguments: { status: passed ? 'passed' : 'failed', reason: String(reason).slice(0, 250) } };
  await page.evaluate(() => {}, `browserstack_executor: ${JSON.stringify(action)}`).catch(() => {});
}

module.exports = { connect, connectOrdinary, markSession, mask };
