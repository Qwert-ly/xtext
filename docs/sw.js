const CACHE_PREFIX = 'pboc';
// BEGIN GENERATED APP ASSETS (python xlsx2json.py --web-assets)
const APP_VERSION = 'v19-8d9f9a7a6dcd8b24';
const APP_ASSETS = {
  "index.html": "3cf1fa796e4abb2bab7346caa2ffd77e86ff8d28cabe2f9d512901b5a949757c",
  "styles.css": "65584d6428bd379da674b612de24ecf3b76c4c4677578af11d267b2456b1cea7",
  "script.js": "a81c40e3994b85a420100ce28c73689004b1f1410eaa01cd65f4aef1813ed3ae",
  "vendor/html-to-image.min.js": "7d2f04e6d1d7fae94592069dfcd6e54cbf73aebf9f48063c8e3e6e53d7fc4b91",
  "manifest.webmanifest": "9f7b8e14df5efc91459cc2fd97e12a63135995ad4c11eb083ab90a23975f07f5",
  "icons/icon-192.png": "33e91782bdff2fedbea013f7d30d47d33376c45392e53b443a5a3f1ffef4f14c",
  "icons/icon-512.png": "356765bb9f095a4bb1b3a289dd29e8dcfd508145f4f48b45d1a787d50a8ff28d",
  "icons/icon-maskable-192.png": "8c807225d6c38b175914244d58aeb49bca0c4270aaf10af2a229341a6ac578f6",
  "icons/icon-maskable-512.png": "8d882cfff36d49beda62e864f831ea69d2c3024ad4e9281f3e43c540022f1d0d"
};
// END GENERATED APP ASSETS
const APP_CACHE = CACHE_PREFIX + '-app-' + APP_VERSION;
const FONT_CACHE = CACHE_PREFIX + '-fonts-v2';
const FONT_STYLE_CACHE = CACHE_PREFIX + '-font-css-v1';
const MAX_FONT_CACHE_ENTRIES = 512;
const FONT_LRU_THRESHOLD = 384;
const DICT_CACHE_PREFIX = CACHE_PREFIX + '-dict';
const REFRESH_TIMEOUT_MS = 15000;
const EXTERNAL_CACHE_HOSTS = new Set(['cdn.jsdelivr.net', 'fastly.jsdelivr.net', 'unpkg.com']);
const scopeUrl = new URL(self.registration.scope);
const BASE_PATH = scopeUrl.pathname.endsWith('/') ? scopeUrl.pathname : scopeUrl.pathname + '/';
const READY_URL = new URL('__app_ready__', scopeUrl).href;
let fontWriteQueue = Promise.resolve();

function assetUrl(name, hash = APP_ASSETS[name]) {
  const url = new URL(name, scopeUrl);
  url.searchParams.set('v', hash.slice(0, 16));
  return url.href;
}

async function digestHex(bytes) {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
}

async function fetchVerifiedAsset(name) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REFRESH_TIMEOUT_MS);
  try {
    const response = await fetch(new Request(assetUrl(name), { cache: 'reload' }), { signal: controller.signal });
    if (!response.ok || await digestHex(await response.clone().arrayBuffer()) !== APP_ASSETS[name]) {
      throw new Error('頁面更新尚未完整發佈，請稍後重試');
    }
    return response;
  } finally {
    clearTimeout(timer);
  }
}

async function installAppSnapshot() {
  const cache = await caches.open(APP_CACHE);
  if (await cache.match(READY_URL) && (await Promise.all(Object.keys(APP_ASSETS).map(name => cache.match(assetUrl(name))))).every(Boolean)) return;
  try {
    const files = await Promise.all(Object.keys(APP_ASSETS).map(async name => [name, await fetchVerifiedAsset(name)]));
    await Promise.all(files.map(([name, response]) => cache.put(assetUrl(name), response)));
    // A complete verified snapshot is published only by writing this final marker.
    await cache.put(READY_URL, Response.json({ version: APP_VERSION }));
  } catch (error) {
    await caches.delete(APP_CACHE);
    throw error;
  }
}

async function findCachedIndexInReadySnapshot() {
  const names = (await caches.keys()).filter(name => name.startsWith(CACHE_PREFIX + '-app-') && name !== APP_CACHE);
  for (let i = names.length - 1; i >= 0; i--) {
    const cache = await caches.open(names[i]);
    if (!(await cache.match(READY_URL))) continue;
    for (const req of await cache.keys()) {
      if (new URL(req.url).pathname === BASE_PATH + 'index.html') {
        const cached = await cache.match(req);
        if (cached) return cached;
      }
    }
  }
  return null;
}

async function navigateApp(request) {
  try {
    return await appAsset(request, 'index.html');
  } catch (_error) {
    const fallbackCached = await findCachedIndexInReadySnapshot();
    if (fallbackCached) return fallbackCached;
    self.registration?.update?.().catch(() => {});
    return await fetch(request);
  }
}

async function appAsset(request, name) {
  const url = new URL(request.url);
  const revision = url.searchParams.get('v');
  if (revision && revision !== APP_ASSETS[name].slice(0, 16)) {
    // An older open document may still request its revision after an explicit update.
    for (const cacheName of await caches.keys()) {
      if (!cacheName.startsWith(CACHE_PREFIX + '-app-')) continue;
      const cache = await caches.open(cacheName);
      const cached = await cache.match(request);
      if (cached && await cache.match(READY_URL)) return cached;
    }
    // If our own snapshot was evicted and navigation fell back to live network HTML,
    // allow its versioned subresources to load from network instead of breaking the page.
    const hasReadyCurrent = (await caches.has(APP_CACHE)) && Boolean(await (await caches.open(APP_CACHE)).match(READY_URL));
    if (!hasReadyCurrent) return fetch(request);
    return Response.error();
  }
  const cache = await caches.open(APP_CACHE);
  const cached = await cache.match(assetUrl(name));
  if (cached) return cached;
  const response = await fetchVerifiedAsset(name);
  await cache.put(assetUrl(name), response.clone());
  return response;
}

async function refreshShellCaches() {
  // Never overwrite the live snapshot with independently refreshed files.
  const cache = await caches.open(APP_CACHE);
  const missing = [];
  for (const name of Object.keys(APP_ASSETS)) {
    if (!(await cache.match(assetUrl(name)))) missing.push(name);
  }
  if (!missing.length) {
    if (!(await cache.match(READY_URL))) {
      await cache.put(READY_URL, Response.json({ version: APP_VERSION }));
    }
    return { ok: true, version: APP_VERSION, changed: false, changedCount: 0 };
  }
  const files = await Promise.all(missing.map(async name => [name, await fetchVerifiedAsset(name)]));
  await Promise.all(files.map(([name, response]) => cache.put(assetUrl(name), response)));
  if (!(await cache.match(READY_URL))) {
    await cache.put(READY_URL, Response.json({ version: APP_VERSION }));
  }
  return { ok: true, version: APP_VERSION, changed: true, changedCount: files.length };
}

function isFontAsset(url) {
  return /\.(?:woff2?|ttf|otf)$/i.test(url.pathname);
}

function queueFontWrite(action) {
  const task = fontWriteQueue.then(action);
  fontWriteQueue = task.catch(() => {});
  return task;
}

async function storeFont(request, response) {
  return queueFontWrite(async () => {
    const cache = await caches.open(FONT_CACHE);
    // Cache.put keeps insertion order for existing keys; delete first to mark a hit recent.
    await cache.delete(request);
    await cache.put(request, response);
    const keys = await cache.keys();
    for (const key of keys.slice(0, Math.max(0, keys.length - MAX_FONT_CACHE_ENTRIES))) await cache.delete(key);
  });
}

async function touchFont(request) {
  return queueFontWrite(async () => {
    const cache = await caches.open(FONT_CACHE);
    const keys = await cache.keys();
    if (keys.length < FONT_LRU_THRESHOLD) return;
    const idx = keys.findIndex(k => k.url === request.url);
    if (idx < 0 || idx >= keys.length - Math.floor(MAX_FONT_CACHE_ENTRIES / 2)) return;
    const current = await cache.match(request);
    if (!current) return;
    const copy = new Response(await current.arrayBuffer(), {
      status: current.status,
      statusText: current.statusText,
      headers: current.headers,
    });
    await cache.delete(request);
    await cache.put(request, copy);
  });
}

async function fontResource(event, styleSheet = false) {
  const request = event.request;
  const cache = await caches.open(styleSheet ? FONT_STYLE_CACHE : FONT_CACHE);
  let cached = await cache.match(request);
  if (!cached && styleSheet && await caches.has(FONT_CACHE)) {
    const legacy = await caches.open(FONT_CACHE);
    cached = await legacy.match(request);
    if (cached) {
      await cache.put(request, cached.clone());
      await legacy.delete(request);
    }
  }
  if (cached) {
    if (!styleSheet) event.waitUntil(touchFont(request).catch(error => console.warn('字體快取更新失敗:', error)));
    return cached;
  }
  const response = await fetch(request);
  if (response.ok && response.type !== 'opaque') {
    const copy = response.clone();
    const save = styleSheet ? cache.put(request, copy) : storeFont(request, copy);
    event.waitUntil(save.catch(error => console.warn('無法保存字體快取:', error)));
  }
  return response;
}

self.addEventListener('message', event => {
  const port = event.ports?.[0];
  const reply = value => port?.postMessage(value);
  if (event.data?.type === 'GET_APP_INFO') reply({ ok: true, version: APP_VERSION });
  else if (event.data?.type === 'SKIP_WAITING') {
    event.waitUntil(self.skipWaiting());
    reply({ ok: true });
  } else if (event.data?.type === 'REFRESH_SHELL') {
    event.waitUntil(refreshShellCaches().then(reply).catch(error => reply({ ok: false, error: error.message })));
  }
});

self.addEventListener('install', event => {
  // Let open documents finish on their own revision; update only when requested or closed.
  event.waitUntil(installAppSnapshot());
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    const names = await caches.keys();
    const previous = names.filter(name => name.startsWith(CACHE_PREFIX + '-app-') && name !== APP_CACHE).at(-1);
    const keep = new Set([APP_CACHE, previous, FONT_CACHE, FONT_STYLE_CACHE]);
    for (const name of names) {
      if (name.startsWith(CACHE_PREFIX + '-') && !name.startsWith(DICT_CACHE_PREFIX) && !keep.has(name)) await caches.delete(name);
    }
    // Remove legacy CSS from the bounded font cache without another network request.
    const fonts = await caches.open(FONT_CACHE);
    const styles = await caches.open(FONT_STYLE_CACHE);
    for (const request of await fonts.keys()) {
      if (new URL(request.url).pathname.endsWith('.css')) {
        await styles.put(request, await fonts.match(request));
        await fonts.delete(request);
      }
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', event => {
  const { request } = event;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.pathname.endsWith('.json.gz') || url.pathname === BASE_PATH + 'data-version.json') return;
  if (url.origin !== self.location.origin) {
    if (EXTERNAL_CACHE_HOSTS.has(url.hostname) && (isFontAsset(url) || url.pathname.endsWith('.css'))) {
      event.respondWith(fontResource(event, !isFontAsset(url)));
    }
    return;
  }
  if (request.mode === 'navigate') {
    event.respondWith(navigateApp(request));
    return;
  }
  const name = url.pathname.startsWith(BASE_PATH) ? url.pathname.slice(BASE_PATH.length) : '';
  if (Object.hasOwn(APP_ASSETS, name)) event.respondWith(appAsset(request, name));
  else if (isFontAsset(url)) event.respondWith(fontResource(event));
});
