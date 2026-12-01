const CACHE_PREFIX = 'pboc';
const APP_VERSION = 'v16';
const SHELL_CACHE = `${CACHE_PREFIX}-shell-${APP_VERSION}`;
const STATIC_CACHE = `${CACHE_PREFIX}-static-${APP_VERSION}`;
const FONT_CACHE = `${CACHE_PREFIX}-fonts-v2`;
const MAX_FONT_CACHE_ENTRIES = 48;
const DICT_CACHE_PREFIX = `${CACHE_PREFIX}-dict`;
const LEGACY_CACHE_PREFIXES = ['nocm-', 'poc-'];
const REFRESH_TIMEOUT_MS = 15000;

const scopeUrl = new URL(self.registration.scope);
const BASE_PATH = scopeUrl.pathname.endsWith('/') ? scopeUrl.pathname : `${scopeUrl.pathname}/`;
const SHELL_URLS = [BASE_PATH, `${BASE_PATH}index.html`];
const STATIC_URLS = [
  `${BASE_PATH}styles.css`,
  `${BASE_PATH}script.js`,
  `${BASE_PATH}vendor/html-to-image.min.js`,
  `${BASE_PATH}manifest.webmanifest`,
  `${BASE_PATH}icons/icon-192.png`,
  `${BASE_PATH}icons/icon-512.png`,
  `${BASE_PATH}icons/icon-maskable-192.png`,
  `${BASE_PATH}icons/icon-maskable-512.png`,
];

const EXTERNAL_CACHE_HOSTS = new Set([
  'cdn.jsdelivr.net',
  'fastly.jsdelivr.net',
  'unpkg.com',
]);

async function trimCache(cache, maxEntries) {
  const keys = await cache.keys();
  if (keys.length <= maxEntries) return;
  const excess = keys.slice(0, keys.length - maxEntries);
  await Promise.all(excess.map(k => cache.delete(k)));
}

async function putIfCacheable(cacheName, request, response) {
  if (response && response.ok && response.type !== 'opaque') {
    try {
      const cache = await caches.open(cacheName);
      await cache.put(request, response.clone());
      if (cacheName === FONT_CACHE) {
        await trimCache(cache, MAX_FONT_CACHE_ENTRIES);
      }
    } catch (error) {
      console.warn('無法保存頁面緩存:', error);
    }
  }
  return response;
}

async function staleWhileRevalidate(event, cacheName = STATIC_CACHE) {
  const { request } = event;
  const isNavigation = request.mode === 'navigate';
  const cacheKey = isNavigation ? `${BASE_PATH}index.html` : request;
  let cached;
  try {
    const cache = await caches.open(cacheName);
    cached = await cache.match(cacheKey);
  } catch (_error) {}
  const networkPromise = fetch(request, isNavigation ? { cache: 'no-cache' } : undefined)
    .then(response => putIfCacheable(cacheName, cacheKey, response))
    .catch(() => null);

  if (cached) {
    event.waitUntil(networkPromise.then(() => undefined, () => undefined));
    return cached;
  }

  const fresh = await networkPromise;
  return fresh || Response.error();
}

async function cacheFirst(request, cacheName = STATIC_CACHE) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(request);
  if (cached) return cached;
  const response = await fetch(request);
  await putIfCacheable(cacheName, request, response);
  return response;
}

function isFontAsset(url) {
  return /\.(?:woff2?|ttf|otf)$/i.test(url.pathname);
}

function isStaticAsset(url) {
  return /\.(?:css|js|webmanifest|png|svg|ico)$/i.test(url.pathname);
}

function freshRequests(urls) {
  return urls.map(url => new Request(url, { cache: 'reload' }));
}

async function fetchFreshWithTimeout(url, timeoutMs = REFRESH_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(new Request(url, { cache: 'reload' }), { signal: controller.signal });
    if (!response.ok) throw new Error(`拉取 ${url} 失敗：${response.status}`);
    const body = await response.clone().arrayBuffer();
    return { response, body };
  } catch (error) {
    if (error && error.name === 'AbortError') throw new Error('頁面資源拉取超時，請檢查網絡連線');
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

function buffersDiffer(a, b) {
  if (!a || !b || a.byteLength !== b.byteLength) return true;
  const va = new Uint8Array(a);
  const vb = new Uint8Array(b);
  for (let i = 0; i < va.length; i++) {
    if (va[i] !== vb[i]) return true;
  }
  return false;
}

async function refreshShellCaches() {
  const targets = [
    ...SHELL_URLS.map(url => ({ cacheName: SHELL_CACHE, url })),
    ...STATIC_URLS.map(url => ({ cacheName: STATIC_CACHE, url })),
  ];
  const fetched = await Promise.all(targets.map(async target => {
    const { response, body } = await fetchFreshWithTimeout(target.url);
    return { ...target, response, body };
  }));

  const cacheMap = new Map();
  const openCache = name => {
    if (!cacheMap.has(name)) cacheMap.set(name, caches.open(name));
    return cacheMap.get(name);
  };

  let changedCount = 0;
  for (const item of fetched) {
    const cache = await openCache(item.cacheName);
    const prev = await cache.match(item.url);
    const prevBody = prev ? await prev.clone().arrayBuffer().catch(() => null) : null;
    if (buffersDiffer(prevBody, item.body)) changedCount++;
  }

  await Promise.all(fetched.map(async item => {
    const cache = await openCache(item.cacheName);
    await cache.put(item.url, item.response.clone());
  }));

  return {
    ok: true,
    version: APP_VERSION,
    changed: changedCount > 0,
    changedCount,
  };
}

self.addEventListener('message', event => {
  const type = event.data?.type;
  const port = event.ports?.[0];
  const reply = payload => {
    if (port) port.postMessage(payload);
  };

  if (type === 'GET_APP_INFO') {
    reply({ ok: true, version: APP_VERSION });
    return;
  }

  if (type === 'SKIP_WAITING') {
    self.skipWaiting();
    reply({ ok: true });
    return;
  }

  if (type === 'REFRESH_SHELL') {
    event.waitUntil(
      refreshShellCaches()
        .then(result => reply(result))
        .catch(error => reply({ ok: false, error: error?.message || '頁面緩存更新失敗' }))
    );
  }
});

self.addEventListener('install', event => {
  event.waitUntil(
    Promise.all([
      caches.open(SHELL_CACHE).then(cache => cache.addAll(freshRequests(SHELL_URLS))),
      caches.open(STATIC_CACHE).then(cache => cache.addAll(freshRequests(STATIC_URLS))),
    ]).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', event => {
  const keep = new Set([SHELL_CACHE, STATIC_CACHE, FONT_CACHE]);
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(
        keys
          .filter(key =>
            LEGACY_CACHE_PREFIXES.some(p => key.startsWith(p)) ||
            (key.startsWith(`${CACHE_PREFIX}-`) && !keep.has(key) && !key.startsWith(DICT_CACHE_PREFIX))
          )
          .map(key => caches.delete(key))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);

  if (url.pathname.endsWith('.json.gz') || url.pathname === `${BASE_PATH}data-version.json`) return;

  if (request.mode === 'navigate') {
    event.respondWith(staleWhileRevalidate(event, SHELL_CACHE));
    return;
  }

  if (url.origin !== self.location.origin) {
    if (EXTERNAL_CACHE_HOSTS.has(url.hostname)) {
      event.respondWith(isFontAsset(url) ? cacheFirst(request, FONT_CACHE) : staleWhileRevalidate(event, FONT_CACHE));
    }
    return;
  }

  if (isFontAsset(url)) {
    event.respondWith(cacheFirst(request, FONT_CACHE));
    return;
  }

  event.respondWith(isStaticAsset(url) ? staleWhileRevalidate(event) : cacheFirst(request));
});
