// The hive across networks on BrowserStack (2026-12-16, Lore; TJ: "using it to test SpawnGen hive will be VERY helpful"). Two BrowserStack
// sessions (Apple Silicon Macs by default: real GPUs) open the LIVE Studio with a public tracker; browser 1 creates the hive, browser 2 joins
// with the invite (the codes match, Yes). Then this machine's desktop app joins the same hive (`hive join`) and `hive probe` sends a slice
// only a browser's WebGPU can serve: the work crosses from a BrowserStack data centre to this machine and the bytes must match a local run.
// A reload keeps the owner. Hive 0.3.8 / Swarm 0.3.14 / RTC 2.5.18 brought TURN for peers that cannot reach each other directly.
// STUDIO_URL (default the live Pages site), TRACKER_URL (default the public hub), BS_OS / BS_OS_VERSION for browser 1, BS_OS2 /
// BS_OS2_VERSION for browser 2 (default the same as browser 1), BS_LOCAL_ID (a running BrowserStackLocal, for a localhost STUDIO_URL). Needs a Release build of SpawnGen.Server (SERVER_DLL). Processes stopped by
// PID; the temp folder is removed; the sessions are marked passed or failed on BrowserStack.
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const bs = require('./browserstack');
const DOTNET = process.env.DOTNET || path.join(process.env.LOCALAPPDATA, 'Microsoft', 'dotnet', 'dotnet.exe');
const SERVER_DLL = process.env.SERVER_DLL || path.join(__dirname, '..', '..', 'src', 'SpawnGen.Server', 'bin', 'Release', 'net10.0', 'SpawnGen.Server.dll');
// this machine's address as the internet sees it, by one STUN question ('' without an answer in 3 s)
const publicAddress = () => new Promise(done => {
  const s = require('dgram').createSocket('udp4'), ask = Buffer.concat([Buffer.from([0, 1, 0, 0, 0x21, 0x12, 0xa4, 0x42]), require('crypto').randomBytes(12)]);
  const end = a => { clearTimeout(late); try { s.close(); } catch { } done(a); }, late = setTimeout(() => end(''), 3000);
  s.on('error', () => end(''));
  s.on('message', m => { for (let i = 20; i + 12 <= m.length; i += 4 + ((m.readUInt16BE(i + 2) + 3) & ~3)) if (m.readUInt16BE(i) === 0x20 && m[i + 5] === 1) return end([...m.subarray(i + 8, i + 12)].map((x, k) => x ^ ask[4 + k]).join('.')); end(''); });
  s.send(ask, 19302, 'stun.l.google.com');
});
const STUDIO = process.env.STUDIO_URL || 'https://lostbeard.github.io/SpawnGen/';
const TRACKER_URL = process.env.TRACKER_URL || 'wss://hub.spawndev.com:44365/announce';
const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'spawngen-hive-bs-'));
const env = { ...process.env, DOTNET_ROOT: path.dirname(DOTNET), DOTNET_MULTILEVEL_LOOKUP: '0' };
const children = [];

function start(args) {
  const p = spawn(DOTNET, args, { env, stdio: ['pipe', 'pipe', 'pipe'] });
  p.out = '';
  p.stdout.on('data', d => { p.out += d.toString(); });
  p.stderr.on('data', d => { p.out += d.toString(); });
  children.push(p);
  return p;
}
async function until(fn, ms, what) {
  for (let t = 0; t < ms; t += 500) { if (await fn()) return true; await new Promise(r => setTimeout(r, 500)); }
  throw new Error('timed out waiting for ' + what);
}

(async () => {
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  [' + detail + ']' : '')); };
  const sessions = [];
  const log = [];
  const url = STUDIO + (STUDIO.includes('?') ? '&' : '?') + 'hivetracker=' + encodeURIComponent(TRACKER_URL);
  try {
    if (!fs.existsSync(SERVER_DLL)) throw new Error('no SpawnGen.Server build at ' + SERVER_DLL);
    const openBrowser = async (name, osName, osVersion) => {
      const browser = await bs.connect({ os: osName, osVersion, name: `hive ${name}`, local: !!process.env.BS_LOCAL_ID, localIdentifier: process.env.BS_LOCAL_ID });
      const page = await (await browser.newContext({ viewport: { width: 1400, height: 900 } })).newPage();
      sessions.push({ browser, page });
      page.on('console', m => log.push(`${name} ${m.type()}: ${m.text().slice(0, 240)}`));
      page.on('pageerror', e => log.push(`${name} pageerror: ${e.message.slice(0, 240)}`));
      await page.goto(url, { timeout: 120000 });
      await page.waitForSelector('canvas', { timeout: 180000 });
      const gpu = await page.evaluate(() => { try { const c = document.createElement('canvas').getContext('webgl2'); const e = c.getExtension('WEBGL_debug_renderer_info'); return c.getParameter(e.UNMASKED_RENDERER_WEBGL); } catch (x) { return '?'; } });
      console.log(`  ${name}: ${gpu}`);
      await page.getByRole('button', { name: 'Hive', exact: true }).click();
      return page;
    };

    // 1. browser 1 (a BrowserStack machine) creates the hive
    const owner = await openBrowser('owner', process.env.BS_OS, process.env.BS_OS_VERSION);
    await owner.waitForSelector('button.hive-create', { timeout: 60000 });
    await owner.fill('input.hive-join-label', 'bs-owner');
    await owner.locator('button.hive-create').click();
    await owner.waitForSelector('.hive-browser-member[data-owner="true"]', { timeout: 180000 });
    const ownerId = await owner.getAttribute('.hive-browser-member', 'data-device');
    check('a BrowserStack browser creates the hive: owner and first member', !!ownerId, ownerId?.slice(0, 16));

    const addDevice = async () => {
      await owner.locator('button.hive-add').click();
      await owner.waitForSelector('textarea.hive-invite', { timeout: 60000 });
      return (await owner.inputValue('textarea.hive-invite')).trim();
    };
    const confirmOnOwner = async (code, label) => {
      await owner.waitForSelector('.hive-code', { timeout: 180000 });
      const shown = await owner.textContent('.hive-code');
      await owner.locator('button.hive-yes').click();
      await owner.waitForSelector('.hive-result', { timeout: 120000 });
      return { matched: shown.includes(code) && shown.includes(label), shown, result: (await owner.textContent('.hive-result')).trim() };
    };

    // 2. browser 2 (another BrowserStack machine) joins
    const invite1 = await addDevice();
    check('the owner shows an invite', /^[0-9a-f]{100,}$/.test(invite1));
    const second = await openBrowser('second', process.env.BS_OS2 || process.env.BS_OS, process.env.BS_OS2_VERSION || process.env.BS_OS_VERSION);
    await second.waitForSelector('textarea.hive-join-invite', { timeout: 60000 });
    await second.fill('textarea.hive-join-invite', invite1);
    await second.fill('input.hive-join-label', 'bs-second');
    const tJoin = Date.now();
    await second.locator('button.hive-join').click();
    await second.waitForSelector('.hive-join-code b', { timeout: 180000 });
    const code2 = (await second.textContent('.hive-join-code b')).trim();
    const c2 = await confirmOnOwner(code2, 'bs-second');
    check('the owner shows the code the second browser shows', c2.matched, `second ${code2}; owner "${c2.shown.trim()}"`);
    await second.waitForSelector('.hive-browser-member', { timeout: 180000 });
    const secondId = await second.getAttribute('.hive-browser-member', 'data-device');
    check('the second BrowserStack browser joined (a member, not the owner)', c2.result.startsWith('Paired') && secondId && secondId !== ownerId
      && (await second.getAttribute('.hive-browser-member', 'data-owner')) === 'false', `${c2.result}; ${secondId?.slice(0, 16)}; ${((Date.now() - tJoin) / 1000).toFixed(1)} s`);

    // 3. this machine's desktop app joins across networks and sends a slice only a browser can serve
    await owner.waitForSelector('button.hive-add', { timeout: 60000 });
    const invite2 = await addDevice();
    const probe = path.join(ROOT, 'probe');
    const join = start([SERVER_DLL, 'hive', 'join', '--folder', probe, '--label', 'nv-desktop', invite2]);
    await until(() => /code with the owner device: \d{6}/.test(join.out) || join.exitCode !== null, 180000, 'the desktop code');
    if (join.exitCode !== null && !/code with the owner device/.test(join.out)) throw new Error('hive join: ' + join.out.trim().slice(-300));
    const c3 = await confirmOnOwner(join.out.match(/code with the owner device: (\d{6})/)[1], 'nv-desktop');
    await until(() => join.exitCode !== null, 120000, 'the desktop to finish joining');
    check('the desktop app here joins the BrowserStack-owned hive', c3.matched && join.exitCode === 0, join.out.trim().split('\n').pop());
    const backend = await owner.getAttribute('.hive-browser-member', 'data-backend');
    const tProbe = Date.now();
    const sent = spawnSync(DOTNET, [SERVER_DLL, 'hive', 'probe', '--folder', probe, '--backend', backend, '--seconds', '180'], { env, encoding: 'utf8', timeout: 400000 });
    const said = (sent.stdout + sent.stderr).trim().split('\n').filter(l => l.startsWith('probe:')).pop() || (sent.stdout + sent.stderr).trim().slice(-300);
    const servedBy = (said.match(/served by ([0-9a-f]{64})/) || [])[1];
    if (!(sent.status === 0 && said.includes('bytes match'))) console.log('hive probe output:' + String.fromCharCode(10) + (sent.stdout + sent.stderr).trim().slice(-2500));
    check(`a BrowserStack browser serves this machine's ${backend} slice across networks; bytes match`, sent.status === 0 && said.includes('bytes match') && [ownerId, secondId].includes(servedBy),
      `${said.slice(0, 140)}; ${servedBy === ownerId ? 'the owner' : servedBy === secondId ? 'the second browser' : '?'}; ${((Date.now() - tProbe) / 1000).toFixed(1)} s`);

    // 4. the network route of every pair (Hive 0.3.9 / Swarm 0.3.15, SwarmSession.GetSelectedRouteAsync; SpawnGen prints
    // "[hive] route to <peer>: relayed (srflx - relay, udp), local ..., remote ..."): a pair whose two ends are both "host" found itself on one
    // machine or LAN, which is not a test across networks (Seven 2026-12-16). Browsers print 5, 30 and 120 s after a session starts.
    await new Promise(r => setTimeout(r, 35000));
    const routeOf = line => { const m = line.match(/\[hive\] route to ([0-9a-f?]+): (.*)$/); return m ? { peer: m[1], route: m[2] } : null; };
    const routes = [];
    for (const l of log) { const r = routeOf(l); if (r) routes.push({ from: l.split(' ')[0], ...r }); }
    for (const l of (sent.stdout + sent.stderr).split('\n')) { const r = routeOf(l.trim()); if (r) routes.push({ from: 'nv-desktop', ...r }); }
    // the last route each device printed for each peer
    const last = new Map(); for (const r of routes) last.set(r.from + '>' + r.peer, r);
    for (const r of last.values()) console.log(`  route ${r.from} -> ${r.peer}: ${r.route}`);
    const hostHost = [...last.values()].filter(r => /\(host - host/.test(r.route));
    const none = [...last.values()].filter(r => /no selected pair/.test(r.route));
    check('every pair reports a route (owner, second browser and this machine)', last.size >= 3 && none.length === 0, `${last.size} routes; ${none.length} without a selected pair`);
    check('no pair connected host to host (one machine or LAN)', hostHost.length === 0, hostHost.map(r => `${r.from} -> ${r.peer}`).join(', '));
    // this machine and a BrowserStack machine are on different networks: a pair between them over a private (RFC 1918) address went through
    // this LAN (2026-12-16: with a BrowserStackLocal tunnel up, a Mac reached 192.168.1.150 directly and arrived from a LAN VM's address)
    const privateAddr = a => /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|fe80:|fc|fd)/i.test(a || '');
    // the desktop's key: the peer the browsers name that is neither of them
    const desktopKey = [...last.values()].map(r => r.peer).find(p => p !== ownerId.slice(0, 12) && p !== secondId.slice(0, 12));
    const lanPairs = [...last.values()].filter(r => (r.from === 'nv-desktop' || (desktopKey && r.peer === desktopKey))
      && privateAddr((r.route.match(/remote ([^,\s]+)/) || [])[1]));
    // each pair read from BOTH ends (Seven 2026-12-16): RELAYED if either end has a relay candidate, or a BrowserStack end reports a private
    // remote address (a data-centre machine reaches one only through the relay); DIRECT if both ends' local candidates are srflx; else unknown
    const keyOf = { owner: ownerId.slice(0, 12), second: secondId.slice(0, 12), 'nv-desktop': desktopKey || 'nv-desktop' };
    // a peer that is neither browser is this machine (the browsers may not print a route to the short-lived probe at all)
    const peerKey = p => Object.values(keyOf).includes(p) ? p : keyOf['nv-desktop'];
    const types = r => (r.route.match(/\((\w+) - (\w+),/) || []).slice(1);
    const pairs = new Map();
    for (const r of last.values()) {
      const a = keyOf[r.from]; if (!a) continue;
      const id = [a, peerKey(r.peer)].sort().join('|');
      (pairs.get(id) || pairs.set(id, []).get(id)).push(r);
    }
    const nameOf = k => Object.keys(keyOf).find(n => keyOf[n] === k) || k;
    for (const [id, ends] of pairs) {
      const relayed = ends.some(e => types(e).includes('relay'))
        || ends.some(e => e.from !== 'nv-desktop' && privateAddr((e.route.match(/remote ([^,\s]+)/) || [])[1]));
      const direct = !relayed && ends.length === 2 && ends.every(e => types(e)[0] === 'srflx');
      console.log(`  pair ${id.split('|').map(nameOf).join(' <-> ')}: ${relayed ? 'RELAYED' : direct ? 'DIRECT' : 'unknown'} (${ends.length} end${ends.length === 1 ? '' : 's'} reported)`);
    }
    // ...unless the tracker's TURN relay itself is on this network (TJ's hub.spawndev.com is: its public address is this network's, it lives
    // on a LAN VM): then the relay hands a BrowserStack browser's packets to this machine from the relay's LAN address, and the route seen
    // here cannot tell that leg from a LAN pair. The BrowserStack side of such a pair still crossed the internet to reach the relay.
    const hubHost = new URL(TRACKER_URL).hostname;
    const hubAddr = await require('dns').promises.lookup(hubHost).then(r => r.address, () => '');
    const relayAddrs = new Set([...last.values()].filter(r => /relay/.test(r.route)).flatMap(r => [(r.route.match(/local ([^,\s]+)/) || [])[1], (r.route.match(/remote ([^,\s]+)/) || [])[1]]));
    // the browsers' own pair is often direct (2026-12-29), then no route names the relay: this machine's public address tells as well
    const hubIsHere = lanPairs.length > 0 && hubAddr && lanPairs.every(r => /prflx/.test(r.route)) && (relayAddrs.has(hubAddr) || await publicAddress() === hubAddr);
    if (hubIsHere) console.log(`NOTE the TURN relay (${hubHost} = ${hubAddr}) is on this machine's network: the BrowserStack browsers reached it across the internet `
      + `(${relayAddrs.has(hubAddr) ? `their routes are relayed via ${hubAddr}` : `${hubAddr} is this machine's public address, too`}), and this machine saw them arrive from the relay's LAN address, so this leg cannot be judged from here: `
      + lanPairs.map(r => `${r.from} -> ${r.peer}: ${r.route}`).join(' | '));
    else check('this machine and the BrowserStack browsers did not meet over this LAN (remote address public)', lanPairs.length === 0,
      lanPairs.map(r => `${r.from} -> ${r.peer}: ${r.route}`).join(' | ') + (process.env.BS_LOCAL_ID ? ' (a BrowserStackLocal tunnel was up)' : ''));

    // 5. a reload keeps the owner
    await owner.reload({ timeout: 120000 });
    await owner.waitForSelector('canvas', { timeout: 180000 });
    await owner.getByRole('button', { name: 'Hive', exact: true }).click();
    await owner.waitForSelector('.hive-browser-member', { timeout: 180000 });
    check('after a reload the owner is still owner and member, the same device',
      (await owner.getAttribute('.hive-browser-member', 'data-owner')) === 'true' && (await owner.getAttribute('.hive-browser-member', 'data-device')) === ownerId);
  } catch (e) {
    check('drive', false, bs.mask(e.message.split('\n')[0]));
    const join = children.find(c => c.spawnargs.includes('join'));
    if (join) console.log('hive join output: ' + join.out.trim().slice(-600));
  } finally {
    const failed = results.filter(r => !r).length;
    console.log(log.filter(l => /hive|swarm|rtc|ice|turn|error|fail/i.test(l)).slice(-40).join('\n'));
    for (const s of sessions) {
      try { await bs.markSession(s.page, !failed, failed ? `${failed} checks failed` : 'hive across networks passed'); } catch { }
      try { await s.browser.close(); } catch { }
    }
    for (const c of children) if (c.exitCode === null) { try { process.kill(c.pid); } catch { } }
    try { fs.rmSync(ROOT, { recursive: true, force: true }); } catch { }
    console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
    process.exit(failed ? 1 : 0);
  }
})();
