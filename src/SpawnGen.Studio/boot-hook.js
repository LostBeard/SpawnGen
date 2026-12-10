// The Studio's boot resource loader (SpawnDev.SpawnJS.WebWorkers' SpawnJSBootHook, 2.2.10+): bundled into main.classic.js and run before
// the .NET runtime is created, in the page and in every worker that boots the bundle, so all of them load the runtime files the same way.
//
// The site ships ONE copy of each file. gzboot.json (written at deploy time by tools/gzboot.sh; the source's copy lists nothing) says which
// runtime files exist only as <name>.gz: all of them on a host that sends files uncompressed (the Hugging Face Space: the AOT runtime is
// 91 MB raw, 24 MB gzipped), or the few over a host's file size limit. Those are fetched as .gz and inflated by the browser's own
// DecompressionStream; every other file is fetched as the runtime would.
//
// Each file is held to what the runtime's own loader does, and a bit more:
// - cache: 'force-cache', the runtime's mode for its fingerprinted files. A wrong answer the browser stored for the URL (a host's 503 page
//   during an outage, dotnet/runtime#135090) would otherwise be served on every load: a failed or wrong answer is asked for once more,
//   past the cache (SpawnDev.Blazor.BootRecovery does the same for any fetch the runtime makes itself).
// - the integrity check: the bytes must hash to the file's integrity value (a hand-made Response would skip the browser's check). Bytes
//   that do not inflate or do not match (an error page answered with 200, a damaged upload) are asked for once more and then fail the boot.

let gzList = null;

function gzboot() {
    if (!gzList) {
        const base = typeof document !== 'undefined' ? document.baseURI : self.location.href;
        gzList = fetch(new URL('gzboot.json', base), { cache: 'no-cache' })
            .then(r => (r.ok ? r.json() : null))
            .catch(() => null);
    }
    return gzList;
}

async function checkIntegrity(bytes, integrity) {
    if (!integrity || integrity.indexOf('sha256-') !== 0 || !globalThis.crypto || !crypto.subtle) return;
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    let text = '';
    for (let i = 0; i < hash.length; i++) text += String.fromCharCode(hash[i]);
    if ('sha256-' + btoa(text) !== integrity) throw new Error('the file does not match its integrity value');
}

async function load(type, defaultUri, integrity, compressed, cacheMode) {
    const contentType = type === 'dotnetwasm' ? 'application/wasm' : 'application/octet-stream';
    if (!compressed) {
        const r = await fetch(defaultUri, { cache: cacheMode, integrity: integrity || undefined });
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r;
    }
    const r = await fetch(defaultUri + '.gz', { cache: cacheMode });
    if (r.status === 404) return null;                    // no compressed copy after all: the original below
    if (!r.ok) throw new Error('HTTP ' + r.status);
    // a server that already sent it with Content-Encoding: gzip had the browser inflate it
    const body = r.headers.get('content-encoding') ? r.body : r.body.pipeThrough(new DecompressionStream('gzip'));
    const bytes = await new Response(body).arrayBuffer();
    await checkIntegrity(bytes, integrity);
    return new Response(bytes, { headers: { 'content-type': contentType } });
}

export function configureBoot(builder, info) {
    return builder.withResourceLoader((type, name, defaultUri, integrity, behavior) => {
        // .NET wants URLs for JS modules and dotnet.js: the default path
        if (type === 'dotnetjs' || type === 'configuration' || type === 'manifest' || String(behavior || '').startsWith('js-module')) return undefined;
        return (async () => {
            const gz = await gzboot();
            const compressed = !!gz && typeof DecompressionStream !== 'undefined'
                && (gz.all ? !/\.(js|json)$/.test(name) : (gz.files || []).indexOf(name) >= 0);
            let response;
            try { response = await load(type, defaultUri, integrity, compressed, 'force-cache'); }
            catch (e) {
                console.warn('[boot] ' + name + (compressed ? '.gz' : '') + ' did not load (' + (e && e.message) + '): asking again, past the cache');
                response = await load(type, defaultUri, integrity, compressed, 'reload');
            }
            return response || load(type, defaultUri, integrity, false, 'force-cache');   // the original, when no .gz copy exists
        })();
    });
}
