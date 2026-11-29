const CACHE_PREFIX = 'pboc';
const APP_VERSION = 'v12';
const SHELL_CACHE = `${CACHE_PREFIX}-shell-${APP_VERSION}`;
const STATIC_CACHE = `${CACHE_PREFIX}-static-${APP_VERSION}`;
const FONT_CACHE = `${CACHE_PREFIX}-fonts-v1`;
const DICT_CACHE_PREFIX = `${CACHE_PREFIX}-dict`;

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
]);

async function putIfCacheable(cacheName, request, response) {
  if (response && (response.ok || response.type === 'opaque')) {
    try {
      const cache = await caches.open(cacheName);
      await cache.put(request, response.clone());
    } catch (error) {
      console.warn('無法保存頁面快取:', error);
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
          .filter(key => key.startsWith(`${CACHE_PREFIX}-`) && !keep.has(key) && !key.startsWith(DICT_CACHE_PREFIX))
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
