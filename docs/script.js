const $ = id => document.getElementById(id);

let dictData = [];
const meaningIndex = new Map();
const exactIndexes = { z: new Map(), p: new Map(), y: new Map(), a: new Map(), m: new Map() };
const BASE_INDEX_KEYS = ['z', 'p', 'y', 'a'];
const ALL_INDEX_KEYS = ['z', 'p', 'y', 'a', 'm'];

const DICT_CACHE = 'pboc-dict-v1';
const DICT_URLS = ['base.json.gz', 'extra.json.gz'];
const DICT_VERSION_URL = 'data-version.json';
const DICT_RELEASE_PREFIX = `${DICT_CACHE}-release-`;
const DICT_CHECK_INTERVAL = 24 * 60 * 60 * 1000;

const SEARCH_MODES = new Set(['default', 'exact', 'regex', 'meaning', 'batch']);
const MODE_LABELS = { default: '默認', exact: '精確', regex: '正則', meaning: '釋義', batch: '批量' };
const CJK_RANGE = '\\u{3400}-\\u{4DBF}\\u{4E00}-\\u{9FFF}\\u{F900}-\\u{FAFF}\\u{20000}-\\u{323AF}';
const CJK_RE = new RegExp(`[${CJK_RANGE}]`, 'u');
const CJK_TOKEN_RE = new RegExp(`[${CJK_RANGE}]+|[^${CJK_RANGE}]+`, 'gu');
const BATCH_MAX_LENGTH = 5000;
const REGEX_MAX_LEN = 100;
const REDOS_PATTERN = /(\(.*\*.*\*|\(.*\+.*\+|\(\?=.*\*|\(\?!.*\*|(\.\*){3,}|\(\w+\+\)\+|\(\w+\*\)\+)/;

const IMAGE_EXPORT_URL = 'https://cdnjs.cloudflare.com/ajax/libs/html-to-image/1.11.11/html-to-image.min.js';
const IMAGE_EXPORT_TIMEOUT = 15000;

const DEFAULT_PAGE_SIZE = 50;
const PAGE_SIZE_OPTIONS = [20, 50, 100, 200];
const PAGE_SIZE_STORAGE_KEY = 'pboc-page-size';
const HISTORY_STORAGE_KEY = 'pboc-search-history';
const THEME_STORAGE_KEY = 'pboc-theme';
const VIEW_STORAGE_KEY = 'pboc-result-view';
const HISTORY_MAX = 20;
const RICH_TOKEN_RE = /【[^【】\r\n]{1,40}】|\{[^{}\r\n]{1,20}\}/g;
const SORT_OPTIONS = [
    { value: 'default',  label: '默認順序', field: null },
    { value: 'pinyin',   label: '按拼音',   field: 'p' },
    { value: 'phonetic', label: '按擬音',   field: 'y' },
    { value: 'domain',   label: '按諧聲域', field: 'a' },
];
const zhCollator = new Intl.Collator('zh', { sensitivity: 'base' });

let dictionaryLoading = false;
let dictionaryRefreshPromise = null;
let updateNotified = false;
let _batchRows = null;
let _batchState = null;
let batchView = 'ruby';
let batchRubyField = 'y';
let imageExportLoader = null;

let currentResults = [];
let currentQuery = '';
let currentMode = 'default';
let currentSort = 'default';
let currentPage = 1;
let pendingUrlPage = 1;
let pageSize = normalizePageSize(readStorage(PAGE_SIZE_STORAGE_KEY));
let resultView = readStorage(VIEW_STORAGE_KEY) === 'table' ? 'table' : 'card';

function escapeHtml(unsafe) {
    if (typeof unsafe !== 'string') return unsafe;
    return unsafe
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

function readStorage(key, fallback = null) {
    try { return localStorage.getItem(key) ?? fallback; } catch (_e) { return fallback; }
}

function writeStorage(key, value) {
    try { localStorage.setItem(key, value); } catch (_e) {}
}

function getEffectiveTheme() {
    const stored = readStorage(THEME_STORAGE_KEY);
    if (stored === 'dark' || stored === 'light') return stored;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function applyTheme(theme, persist = false) {
    const isDark = theme === 'dark';
    document.documentElement.dataset.theme = isDark ? 'dark' : 'light';
    const icon = $('themeIcon');
    const label = $('themeLabel');
    if (icon) icon.textContent = isDark ? '☀️' : '🌙';
    if (label) label.textContent = isDark ? '淺色' : '深色';
    document.querySelectorAll('meta[name="theme-color"]').forEach(meta => {
        meta.setAttribute('content', isDark ? '#1c1a17' : '#f7f3ee');
    });
    if (persist) writeStorage(THEME_STORAGE_KEY, isDark ? 'dark' : 'light');
}

applyTheme(getEffectiveTheme());

function showUpdateNotification() {
    if (updateNotified) return;
    updateNotified = true;
    const bar = $('updateBar');
    if (bar) bar.style.display = 'flex';
}

function addToIndex(index, key, item) {
    if (!key) return;
    const normalized = String(key).trim();
    if (!normalized) return;
    let bucket = index.get(normalized);
    if (!bucket) index.set(normalized, (bucket = []));
    bucket.push(item);
}

function buildIndexes({ includeExtra = false } = {}) {
    ALL_INDEX_KEYS.forEach(k => exactIndexes[k].clear());
    meaningIndex.clear();

    const keys = includeExtra ? ALL_INDEX_KEYS : BASE_INDEX_KEYS;
    dictData.forEach((item, index) => {
        keys.forEach(k => addToIndex(exactIndexes[k], item[k], item));
        if (includeExtra) {
            const addMeaningText = text => {
                if (!text) return;
                for (const char of text) {
                    let set = meaningIndex.get(char);
                    if (!set) meaningIndex.set(char, (set = new Set()));
                    set.add(index);
                }
            };
            item.d?.[1]?.forEach(addMeaningText);
            addMeaningText(item.n);
        }
    });
}

function appendUnique(target, seen, items) {
    if (!items) return;
    items.forEach(item => {
        if (!seen.has(item)) {
            seen.add(item);
            target.push(item);
        }
    });
}

function regexMatches(regex, ...values) {
    return values.some(value => {
        if (!value) return false;
        regex.lastIndex = 0;
        return regex.test(value);
    });
}

function responseBodyIsAlreadyDecoded(response) {
    const encoding = response.headers.get('content-encoding');
    return !!encoding && encoding.toLowerCase() !== 'identity';
}

function formatProgress(loaded, total) {
    return total ? `${Math.round((loaded / total) * 100)}%` : `${(loaded / 1024 / 1024).toFixed(2)} MB`;
}

async function streamAndParseJson(response, progressCallback, { compressed = false } = {}) {
    const contentLength = response.headers.get('content-length');
    const total = contentLength ? parseInt(contentLength, 10) : 0;
    let loaded = 0;

    if (compressed && !('DecompressionStream' in window)) {
        throw new Error('此瀏覽器不支持DecompressionStream，無法直接讀取.json.gz。需要Chrome 80+/Firefox 113+/Safari 16.4+');
    }

    const progressStream = new TransformStream({
        transform(chunk, controller) {
            loaded += chunk.byteLength;
            if (progressCallback) progressCallback(loaded, total);
            controller.enqueue(chunk);
        }
    });

    let stream = response.body.pipeThrough(progressStream);
    if (compressed) stream = stream.pipeThrough(new DecompressionStream('gzip'));

    return JSON.parse(await new Response(stream).text());
}

function validateDictionaryPair(base, extra) {
    if (!Array.isArray(base) || !Array.isArray(extra) || !base.length || base.length !== extra.length) {
        throw new Error('基礎字庫與擴展字庫不完整或條目數不一致');
    }
}

async function fetchWithTimeout(url, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 10000);
    try {
        return await fetch(url, { ...options, signal: controller.signal });
    } finally {
        clearTimeout(timeout);
    }
}

async function fetchDictionaryVersion() {
    const response = await fetchWithTimeout(DICT_VERSION_URL, { cache: 'no-store' });
    if (!response.ok) throw new Error(`字庫版本檢查失敗：${response.status}`);
    const release = await response.json();
    if (!release || typeof release.version !== 'string' || !/^[\w.-]{1,80}$/.test(release.version) ||
        !Number.isFinite(Date.parse(release.updatedAt))) {
        throw new Error('字庫版本資訊無效');
    }
    return { version: release.version, updatedAt: release.updatedAt };
}

async function readCachedDictionarySource() {
    if (!('caches' in window)) return null;
    try {
        const stateCache = await caches.open(DICT_CACHE);
        const stateResponse = await stateCache.match(DICT_VERSION_URL);
        let state = null;
        try { state = stateResponse ? await stateResponse.json() : null; } catch (_error) {}
        if (!state || typeof state.version !== 'string' || typeof state.cacheName !== 'string' ||
            !state.cacheName.startsWith(DICT_RELEASE_PREFIX)) {
            return null;
        }
        try {
            const cache = await caches.open(state.cacheName);
            const responses = await Promise.all(DICT_URLS.map(url => cache.match(url)));
            if (responses.some(response => !response)) return null;
            const data = await Promise.all(responses.map(response => streamAndParseJson(
                response.clone(), null, { compressed: !responseBodyIsAlreadyDecoded(response) }
            )));
            validateDictionaryPair(...data);
            return {
                ...state,
                fromCache: true,
                responses: new Map(DICT_URLS.map((url, i) => [url, responses[i]])),
                data: new Map(DICT_URLS.map((url, i) => [url, data[i]])),
            };
        } catch (error) {
            console.warn('本地字庫無法讀取，將嘗試重新下載:', error);
        }
    } catch (error) {
        console.warn('瀏覽器無法開啟字庫緩存:', error);
    }
    return null;
}

function createDictionarySource(release) {
    return {
        ...release,
        cacheName: `${DICT_RELEASE_PREFIX}${release.version}`,
        fromCache: false,
        responses: new Map(),
        data: new Map(),
    };
}

async function getDictionarySource() {
    return (await readCachedDictionarySource()) || createDictionarySource(await fetchDictionaryVersion());
}

async function fetchGzJson(url, progressCallback, source) {
    let response = source.responses.get(url);
    if (!response) {
        // 版本號只在發佈字庫時變動，頁面、樣式更新不會使字庫重新下載。
        const requestUrl = new URL(url, document.baseURI);
        requestUrl.searchParams.set('v', source.version);
        response = await fetch(requestUrl.href);
        if (!response.ok) throw new Error(`請求${url}失敗：${response.status}`);
        source.responses.set(url, response.clone());
        source.data.set(url, await streamAndParseJson(response, progressCallback, {
            compressed: !responseBodyIsAlreadyDecoded(response),
        }));
    }
    const updatedAt = Date.parse(source.updatedAt) || Date.parse(response?.headers.get('last-modified') || '') || null;
    return { data: source.data.get(url), fromCache: source.fromCache, updatedAt };
}

async function saveDictionaryState(source) {
    const writeState = async () => {
        const cache = await caches.open(DICT_CACHE);
        let current;
        try { current = await (await cache.match(DICT_VERSION_URL))?.json(); } catch (_error) {}
        // 另一分頁可能已完成更新，較慢返回的舊版本檢查不能將它覆蓋。
        if (Date.parse(current?.updatedAt) > Date.parse(source.updatedAt)) return false;
        await cache.put(DICT_VERSION_URL, new Response(JSON.stringify({
            version: source.version,
            updatedAt: source.updatedAt,
            cacheName: source.cacheName,
            checkedAt: Date.now(),
        }), { headers: { 'Content-Type': 'application/json' } }));
        return true;
    };
    return navigator.locks?.request
        ? navigator.locks.request(`${DICT_CACHE}:${new URL(DICT_VERSION_URL, document.baseURI)}`, writeState)
        : writeState();
}

async function saveDictionarySource(source) {
    if (!('caches' in window)) return false;
    validateDictionaryPair(...DICT_URLS.map(url => source.data.get(url)));
    try {
        const cache = await caches.open(source.cacheName);
        await Promise.all(DICT_URLS.map(url => cache.put(url, source.responses.get(url).clone())));
        // 先存齊兩份資料，最後才切換指標；下載或寫入失敗時繼續使用完整舊版。
        return await saveDictionaryState(source);
    } catch (error) {
        console.warn('字庫已載入，但本地保存失敗:', error);
        return false;
    }
}

function scheduleDictionaryCacheRefresh(source) {
    const elapsed = Date.now() - source.checkedAt;
    if (!('caches' in window) || dictionaryRefreshPromise ||
        (source.checkedAt && elapsed >= 0 && elapsed < DICT_CHECK_INTERVAL)) return;
    dictionaryRefreshPromise = checkDictionaryCacheRefresh(source)
        .catch(error => console.warn('字庫更新失敗，繼續使用本地資料:', error))
        .finally(() => { dictionaryRefreshPromise = null; });
}

async function checkDictionaryCacheRefresh(source) {
    const release = await fetchDictionaryVersion();
    if (source.version === release.version) {
        await saveDictionaryState(source);
        return;
    }

    const next = createDictionarySource(release);
    await Promise.all(DICT_URLS.map(url => fetchGzJson(url, null, next)));
    validateDictionaryPair(...DICT_URLS.map(url => next.data.get(url)));
    // 若下載期間又發佈了新版，不提交可能來自不同發佈批次的檔案。
    if ((await fetchDictionaryVersion()).version !== release.version) return;
    if (await saveDictionarySource(next)) showUpdateNotification();
}

function requestDictionaryPersistence() {
    if (navigator.storage?.persisted && navigator.storage?.persist) {
        navigator.storage.persisted()
            .then(persistent => persistent || navigator.storage.persist())
            .catch(() => {});
    }
}

async function copyText(text, btnElement) {
    try {
        await navigator.clipboard.writeText(text);
        const originalText = btnElement.textContent;
        btnElement.textContent = '已複製';
        btnElement.classList.add('is-copied');
        setTimeout(() => {
            btnElement.textContent = originalText;
            btnElement.classList.remove('is-copied');
        }, 1500);
    } catch (err) {
        console.error('複製失敗:', err);
    }
}

function loadImageExportLibrary() {
    if (window.htmlToImage) return Promise.resolve(window.htmlToImage);
    if (imageExportLoader) return imageExportLoader;

    imageExportLoader = new Promise((resolve, reject) => {
        const script = document.createElement('script');
        const timeoutId = window.setTimeout(() => {
            script.remove();
            reject(new Error('圖片導出組件加載超時'));
        }, IMAGE_EXPORT_TIMEOUT);
        script.src = IMAGE_EXPORT_URL;
        script.async = true;
        script.onload = () => {
            window.clearTimeout(timeoutId);
            if (window.htmlToImage) resolve(window.htmlToImage);
            else reject(new Error('圖片導出組件未提供 htmlToImage'));
        };
        script.onerror = () => {
            window.clearTimeout(timeoutId);
            script.remove();
            reject(new Error('圖片導出組件加載失敗'));
        };
        document.head.appendChild(script);
    }).catch(error => {
        imageExportLoader = null;
        throw error;
    });

    return imageExportLoader;
}

function safeFileName(value, fallback = 'result-card') {
    const cleaned = String(value || '')
        .replace(/[<>:"/\\|?*\x00-\x1F]/g, '_')
        .replace(/\s+/g, ' ')
        .trim()
        .slice(0, 60);
    return cleaned || fallback;
}

async function exportCard(card, triggerBtn = null) {
    const btn = triggerBtn || card?.querySelector('.export-btn');
    if (!card || !btn || btn.disabled) return;

    const originalText = btn.textContent;
    btn.disabled = true;
    btn.setAttribute('aria-busy', 'true');
    btn.textContent = '準備中…';

    try {
        const htmlToImage = await loadImageExportLibrary();
        if (document.fonts?.ready) await document.fonts.ready;
        btn.textContent = '導出中…';

        const dataUrl = await htmlToImage.toPng(card, {
            pixelRatio: Math.min(2, window.devicePixelRatio || 1),
            backgroundColor: window.getComputedStyle(card).backgroundColor,
            cacheBust: true,
            filter: node => !node.classList?.contains('copy-btn') &&
                !node.classList?.contains('export-btn') &&
                !node.classList?.contains('batch-passage-hint'),
            style: { margin: '0', animation: 'none', transform: 'none', opacity: '1' }
        });

        const zi = safeFileName(card.dataset.char, 'result-card');
        const phonetic = safeFileName(card.dataset.phonetic, '');
        const link = document.createElement('a');
        link.download = phonetic ? `pboc-${zi}-${phonetic}.png` : `pboc-${zi}.png`;
        link.href = dataUrl;
        document.body.appendChild(link);
        link.click();
        link.remove();
        btn.textContent = '已儲存';
    } catch (error) {
        console.error('圖片導出失敗:', error);
        btn.textContent = '導出失敗';
    } finally {
        btn.removeAttribute('aria-busy');
        window.setTimeout(() => {
            btn.textContent = originalText;
            btn.disabled = false;
        }, 1600);
    }
}

function getSelectedMode() {
    return document.querySelector('input[name="searchMode"]:checked')?.value || 'default';
}

function getActiveInput() {
    return getSelectedMode() === 'batch' ? $('batchInput') : $('searchInput');
}

function getSearchInputValue() {
    return getActiveInput()?.value || '';
}

function setSearchInputValue(val) {
    const str = String(val ?? '');
    const singleInput = $('searchInput');
    const batchInput = $('batchInput');
    if (singleInput) singleInput.value = str;
    if (batchInput) batchInput.value = str;
    syncClearButton();
}

function syncClearButton() {
    const clearBtn = $('clearSearchBtn');
    if (clearBtn) clearBtn.hidden = !getSearchInputValue().length;
}

function syncWelcomeButton() {
    const welcomeBtn = $('welcomeBtn');
    if (!welcomeBtn) return;
    const isWelcome = !currentQuery;
    welcomeBtn.classList.toggle('is-active', isWelcome);
    if (isWelcome) welcomeBtn.setAttribute('aria-current', 'page');
    else welcomeBtn.removeAttribute('aria-current');
}

function resetToWelcome(focusInput = false) {
    setSearchInputValue('');
    currentQuery = '';
    currentResults = [];
    _batchRows = null;
    _batchState = null;
    const regexErrorDiv = $('regexError');
    if (regexErrorDiv) {
        regexErrorDiv.style.display = 'none';
        regexErrorDiv.textContent = '';
    }
    updateSearchUrl();
    syncWelcomeButton();
    renderWelcomePage();
    renderSearchHistory();
    if (focusInput) getActiveInput()?.focus();
}

function setSearchMode(mode) {
    const radio = mode && SEARCH_MODES.has(mode)
        ? document.querySelector(`input[name="searchMode"][value="${mode}"]`)
        : null;
    if (radio) radio.checked = true;
    syncSearchModeUI();
}

function applySearch(query, mode, scrollTop = false) {
    setSearchMode(mode);
    setSearchInputValue(query);
    searchDict();
    if (scrollTop) window.scrollTo({ top: 0, behavior: 'smooth' });
}

function syncSearchModeUI() {
    const searchInput = $('searchInput');
    const batchInput = $('batchInput');
    const searchBox = $('searchBox');
    const mode = getSelectedMode();
    if (!searchInput || !mode) return;

    const isBatch = mode === 'batch';
    if (batchInput) {
        if (isBatch && batchInput.hidden) {
            batchInput.value = searchInput.value;
        } else if (!isBatch && !batchInput.hidden) {
            searchInput.value = batchInput.value.replace(/\s+/g, ' ').trim().slice(0, 100);
        }
        batchInput.hidden = !isBatch;
        searchInput.hidden = isBatch;
    }
    searchBox?.classList.toggle('is-batch', isBatch);

    if (isBatch) {
        searchInput.maxLength = BATCH_MAX_LENGTH;
    } else {
        searchInput.setAttribute('maxlength', '100');
        if (searchInput.placeholder.includes('標注擬音')) {
            searchInput.placeholder = dictData.length
                ? `已加載${dictData.length}條目—請輸入關鍵字`
                : '正在加載字庫…';
        }
    }
    syncClearButton();
}

function handleResultsClick(event) {
    if (!(event.target instanceof Element)) return;

    const copyBtn = event.target.closest('.copy-btn');
    if (copyBtn) {
        copyText(copyBtn.dataset.copyText || '', copyBtn);
        return;
    }

    const exactSearchBtn = event.target.closest('[data-exact-search]');
    if (exactSearchBtn) {
        applySearch(exactSearchBtn.dataset.exactSearch || '', 'exact', true);
        return;
    }

    const charSearchBtn = event.target.closest('[data-char-search]');
    if (charSearchBtn) {
        applySearch(charSearchBtn.dataset.charSearch || '', 'default', true);
        return;
    }

    const exportBtn = event.target.closest('.export-btn');
    if (exportBtn) {
        exportCard(exportBtn.closest('.result-card'));
        return;
    }

    const batchExportBtn = event.target.closest('[data-batch-export]');
    if (batchExportBtn) {
        exportCard(document.querySelector('.batch-passage-card'), batchExportBtn);
        return;
    }

    const resultViewBtn = event.target.closest('[data-result-view]');
    if (resultViewBtn) {
        const nextView = resultViewBtn.dataset.resultView === 'table' ? 'table' : 'card';
        if (nextView !== resultView) {
            resultView = nextView;
            writeStorage(VIEW_STORAGE_KEY, resultView);
            renderPaginatedResults(false, false);
        }
        return;
    }

    const compactRow = event.target.closest('[data-compact-toggle]');
    if (compactRow && !event.target.closest('button, a')) {
        toggleCompactDetail(compactRow);
        return;
    }

    const batchViewBtn = event.target.closest('[data-batch-view]');
    if (batchViewBtn && _batchState) {
        const nextView = batchViewBtn.dataset.batchView === 'table' ? 'table' : 'ruby';
        if (nextView !== batchView) {
            batchView = nextView;
            renderBatchResults(_batchState.text);
        }
        return;
    }

    const batchRubyBtn = event.target.closest('[data-batch-ruby]');
    if (batchRubyBtn && _batchState) {
        const nextField = batchRubyBtn.dataset.batchRuby === 'p' ? 'p' : 'y';
        if (nextField !== batchRubyField) {
            batchRubyField = nextField;
            renderBatchResults(_batchState.text);
        }
        return;
    }

    const rubyChar = event.target.closest('.ruby-char[data-occ-idx]');
    if (rubyChar && _batchState) {
        const occIdx = parseInt(rubyChar.dataset.occIdx, 10);
        _batchState.activeOcc = _batchState.activeOcc === occIdx ? null : occIdx;
        renderBatchResults(_batchState.text);
        return;
    }

    if (event.target.closest('[data-close-inspector]') && _batchState) {
        _batchState.activeOcc = null;
        renderBatchResults(_batchState.text);
        return;
    }

    const selectReadingEl = event.target.closest('[data-select-reading]');
    if (selectReadingEl && _batchState) {
        const rIdx = parseInt(selectReadingEl.dataset.selectReading, 10) || 0;
        const allChar = selectReadingEl.dataset.selectAllChar;
        if (allChar) {
            _batchState.rows.forEach(row => {
                if (row.char === allChar) _batchState.selections.set(row.occIdx, rIdx);
            });
        } else {
            const occIdx = parseInt(selectReadingEl.dataset.selectOcc, 10);
            if (Number.isFinite(occIdx)) _batchState.selections.set(occIdx, rIdx);
        }
        renderBatchResults(_batchState.text);
        return;
    }

    const batchCopyBtn = event.target.closest('[data-batch-copy]');
    if (!batchCopyBtn || !_batchRows) return;

    const format = batchCopyBtn.dataset.batchCopy;
    if (format === 'tsv') {
        const lines = ['字\t拼音\t擬音\t諧聲域', ..._batchRows.flatMap(row => {
            if (!row.items.length) return [`${row.char}\t\t\t未收錄`];
            const customIdx = _batchState?.selections.get(row.occIdx);
            const chosen = customIdx != null && row.items[customIdx] ? [row.items[customIdx]] : row.items;
            return chosen.map(it => `${row.char}\t${it.p || ''}\t${it.y || ''}\t${it.a || ''}`);
        })];
        copyText(lines.join('\n'), batchCopyBtn);
    } else if (format === 'text') {
        if (batchView === 'ruby' && _batchState) {
            const field = batchRubyField;
            const annotated = _batchState.tokens.map(tok => {
                if (tok.type !== 'char') return tok.raw;
                const row = _batchState.rows[tok.occIdx];
                if (!row?.items.length) return `${row.char}（?）`;
                const selIdx = _batchState.selections.get(row.occIdx);
                if (selIdx != null && row.items[selIdx]) {
                    return `${row.char}（${row.items[selIdx][field] || '?'}）`;
                }
                const vals = Array.from(new Set(row.items.map(it => it[field] || '?')));
                return `${row.char}（${vals.join(' / ')}）`;
            }).join('');
            copyText(annotated, batchCopyBtn);
        } else {
            const seen = new Set();
            const parts = _batchRows.filter(row => !seen.has(row.char) && seen.add(row.char)).map(row =>
                `${row.char}（${row.items.length ? row.items.map(it => it.y || '?').join(' / ') : '?'}）`
            );
            copyText(parts.join('\n'), batchCopyBtn);
        }
    }
}

function toggleCompactDetail(rowEl) {
    const idx = rowEl.dataset.compactToggle;
    const detailRow = rowEl.parentElement?.querySelector(`[data-compact-detail="${idx}"]`);
    if (!detailRow) return;
    const expanding = detailRow.hidden;
    detailRow.hidden = !expanding;
    rowEl.classList.toggle('is-expanded', expanding);
    rowEl.setAttribute('aria-expanded', String(expanding));
    const cell = rowEl.querySelector('.compact-expand-cell');
    if (cell) cell.textContent = expanding ? '收起 ▴' : '展開 ▾';
}

function updateDataUpdatedAt(timestamps) {
    const element = $('dataUpdatedAt');
    if (!element) return;

    const latest = timestamps.filter(Number.isFinite).reduce((a, b) => Math.max(a, b), 0);
    element.textContent = latest
        ? `資料最後更新：${new Intl.DateTimeFormat(undefined, {
            year: 'numeric', month: 'long', day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric'
        }).format(new Date(latest))}`
        : '資料最後更新：無法取得';
}

function renderWelcomePage() {
    const resultsDiv = $('results');
    const template = $('welcomeTemplate');
    if (!resultsDiv || !template) return;

    resultsDiv.replaceChildren(template.content.cloneNode(true));
    resultsDiv.setAttribute('aria-label', 'PBOC 說明');
}

async function initDictionary() {
    if (dictionaryLoading) return;
    dictionaryLoading = true;
    const input  = $('searchInput');
    const btn    = $('searchBtn');
    const status = $('extraStatus');
    let source;
    let baseUpdatedAt = null;

    try {
        btn.dataset.action = 'loading';
        btn.disabled = true;
        btn.textContent = '加載中...';
        input.placeholder = '讀取本地字庫…';
        source = await getDictionarySource();
        input.placeholder = source.fromCache ? '讀取本地基礎字庫…' : '下載基礎字庫…';
        const { data: baseData, updatedAt } = await fetchGzJson('base.json.gz', (loaded, total) => {
            input.placeholder = `下載基礎字庫... ${formatProgress(loaded, total)}`;
        }, source);
        baseUpdatedAt = updatedAt;
        updateDataUpdatedAt([baseUpdatedAt]);
        dictData = baseData;
        buildIndexes();
        input.placeholder = `已加載${dictData.length}條目—請輸入關鍵字`;
        input.disabled = false;
        if ($('batchInput')) $('batchInput').disabled = false;
        btn.disabled = false;
        btn.dataset.action = 'search';
        btn.textContent = '查詢';

        loadFromUrl();
    } catch (error) {
        console.error('基礎字典加載錯誤:', error);
        updateDataUpdatedAt([]);
        input.placeholder = '加載字典失敗，請檢查網絡';
        btn.textContent = '重試';
        btn.dataset.action = 'retry';
        btn.disabled = false;
        dictionaryLoading = false;
        return;
    }

    try {
        status.style.display = 'block';
        status.style.color = 'var(--gold)';
        status.innerText = source.fromCache ? '讀取本地釋義與注釋…' : '下載釋義與注釋…';
        const { data: extraData, updatedAt: extraUpdatedAt } = await fetchGzJson('extra.json.gz', (loaded, total) => {
            status.innerText = `下載釋義與注釋... ${formatProgress(loaded, total)}`;
        }, source);

        updateDataUpdatedAt([baseUpdatedAt, extraUpdatedAt]);

        validateDictionaryPair(dictData, extraData);
        extraData.forEach((ext, i) => { Object.assign(dictData[i], ext); });
        buildIndexes({ includeExtra: true });

        status.innerText = '擴展數據與索引加載完成！';
        if (getSearchInputValue().trim()) searchDict(false);

        if (source.fromCache) {
            scheduleDictionaryCacheRefresh(source);
        } else if (!await saveDictionarySource(source)) {
            status.innerText = '字庫已載入，但無法保存至本地；下次開啟可能需要重新下載';
            status.style.color = 'var(--vermilion)';
            dictionaryLoading = false;
            return;
        }
        requestDictionaryPersistence();
        setTimeout(() => { status.style.display = 'none'; }, 2000);
    } catch (error) {
        console.error('擴充字典加載錯誤:', error);
        updateDataUpdatedAt([baseUpdatedAt]);
        status.innerText = '釋義加載失敗，目前僅提供基礎查詢';
        status.style.color = 'var(--vermilion)';
    }

    dictionaryLoading = false;
}

function loadFromUrl() {
    const params = new URLSearchParams(window.location.search);
    const q = params.get('q');
    const sort = params.get('sort');
    pageSize = normalizePageSize(params.get('size') || pageSize);
    pendingUrlPage = Math.max(1, parseInt(params.get('page'), 10) || 1);
    currentSort = SORT_OPTIONS.some(o => o.value === sort) ? sort : 'default';

    setSearchMode(params.get('mode'));
    if (q) {
        setSearchInputValue(q);
        searchDict(false);
    } else {
        setSearchInputValue('');
        currentQuery = '';
        currentResults = [];
        syncWelcomeButton();
        renderWelcomePage();
        renderSearchHistory();
    }
}

function safeRegex(str, flags = '') {
    if (str.length > REGEX_MAX_LEN) return { ok: false, msg: `正則表達式過長（${str.length}/${REGEX_MAX_LEN}字元）` };
    if (REDOS_PATTERN.test(str)) return { ok: false, msg: '正則表達式含有可能造成卡頓的模式，已拒絕執行' };
    try {
        const safeFlags = Array.from(new Set(flags.replace(/g/g, ''))).join('');
        return { ok: true, regex: new RegExp(str, safeFlags) };
    } catch (e) {
        return { ok: false, msg: `正則語法錯誤：${e.message}` };
    }
}

function parseLinks(text, formatText = escapeHtml) {
    if (!text) return text;
    const urlRegex = /((?:https?:\/\/)?(?:www\.)?[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?\.[a-zA-Z]{2,}(?:\/[a-zA-Z0-9._~:/?@!$&'()*+,;=%#-]*)?)/g;

    let html = '';
    let lastIndex = 0;
    for (const match of text.matchAll(urlRegex)) {
        const url = match[0];
        html += formatText(text.slice(lastIndex, match.index));
        const cleanUrl = url.replace(/[.,?!)\]]+$/, '');
        const trailingText = url.slice(cleanUrl.length);
        if (url.length < 7) {
            html += formatText(url);
        } else {
            const href = cleanUrl.startsWith('http') ? cleanUrl : `https://${cleanUrl}`;
            html += `<a href="${escapeHtml(href)}" target="_blank" rel="noopener" class="annotation-link">${escapeHtml(cleanUrl)}</a>`;
            html += formatText(trailingText);
        }
        lastIndex = match.index + url.length;
    }
    return html + formatText(text.slice(lastIndex));
}

function renderAnnotation(text) {
    const lines = String(text).split(/\r?\n|\r/).filter(line => line.trim());
    if (!lines.length) return '';
    return `<ul class="annotation-list">${lines.map(line =>
        `<li>${parseLinks(line, formatRichText)}</li>`
    ).join('')}</ul>`;
}

function highlightMeaningSearchTerm(text) {
    const escapedText = escapeHtml(text);
    if (currentMode !== 'meaning' || !currentQuery) return escapedText;
    const escapedQuery = escapeHtml(currentQuery);
    return escapedText.split(escapedQuery).join(`<mark class="meaning-search-hit">${escapedQuery}</mark>`);
}

function formatRichText(text) {
    if (!text) return '';
    let html = '';
    let lastIndex = 0;
    for (const match of String(text).matchAll(RICH_TOKEN_RE)) {
        const token = match[0];
        html += highlightMeaningSearchTerm(text.slice(lastIndex, match.index));
        if (token.startsWith('【')) {
            html += `<span class="gloss-tag">${highlightMeaningSearchTerm(token)}</span>`;
        } else {
            const inner = token.slice(1, -1).trim();
            if (exactIndexes.z.has(inner)) {
                const safeInner = escapeHtml(inner);
                html += `<button type="button" class="brace-link" data-char-search="${safeInner}" title="點擊查詢「${safeInner}」">${highlightMeaningSearchTerm(token)}</button>`;
            } else {
                html += `<span class="brace-ref">${highlightMeaningSearchTerm(token)}</span>`;
            }
        }
        lastIndex = match.index + token.length;
    }
    return html + highlightMeaningSearchTerm(text.slice(lastIndex));
}

function normalizePageSize(value) {
    const parsed = parseInt(value, 10);
    return PAGE_SIZE_OPTIONS.includes(parsed) ? parsed : DEFAULT_PAGE_SIZE;
}

function readSearchHistory() {
    try { return JSON.parse(readStorage(HISTORY_STORAGE_KEY, '[]')); } catch (_e) { return []; }
}

function updateSearchHistory(mutator, rerender = false) {
    const next = mutator(readSearchHistory());
    writeStorage(HISTORY_STORAGE_KEY, JSON.stringify(next));
    if (rerender) renderSearchHistory();
}

function renderSearchHistory() {
    const container = $('searchHistory');
    if (!container) return;
    const history = readSearchHistory();
    if (!history.length) { container.replaceChildren(); return; }

    container.innerHTML = `
        <div class="search-history-header">
            <span class="search-history-title">最近查詢</span>
            <button class="history-clear-btn" type="button">清空歷史</button>
        </div>
        <ul class="search-history-list">${history.map(h => {
            const safeQ = escapeHtml(h.query);
            const modeLabel = MODE_LABELS[h.mode] || h.mode;
            return `<li class="history-item" role="button" tabindex="0" aria-label="再次查詢：${safeQ}" data-query="${safeQ}" data-mode="${escapeHtml(h.mode)}">
                <span class="history-item-query" title="${safeQ}">${safeQ}</span>
                ${h.mode !== 'default' ? `<span class="history-item-mode">${escapeHtml(modeLabel)}</span>` : ''}
                <button class="history-item-delete" type="button" title="刪除" aria-label="刪除「${safeQ}」">&times;</button>
            </li>`;
        }).join('')}</ul>`;
}

function sortResults(results, sortKey) {
    const field = SORT_OPTIONS.find(o => o.value === sortKey)?.field;
    return (!field || !results.length)
        ? results
        : [...results].sort((a, b) => zhCollator.compare(a[field] || '', b[field] || ''));
}

function updateSearchUrl() {
    const url = new URL(window.location);
    const params = currentQuery ? {
        q: currentQuery,
        mode: currentMode,
        page: currentPage > 1 ? String(currentPage) : null,
        size: pageSize !== DEFAULT_PAGE_SIZE ? String(pageSize) : null,
        sort: currentSort !== 'default' ? currentSort : null,
    } : { q: null, mode: null, page: null, size: null, sort: null };

    for (const [k, v] of Object.entries(params)) {
        if (v == null) url.searchParams.delete(k);
        else url.searchParams.set(k, v);
    }
    if (window.location.search !== url.search) window.history.pushState({}, '', url);
}

function pageWindow(page, totalPages) {
    const pages = new Set([1, totalPages]);
    for (let p = page - 2; p <= page + 2; p++) {
        if (p >= 1 && p <= totalPages) pages.add(p);
    }
    return Array.from(pages).sort((a, b) => a - b);
}

function createPageButton(label, page, disabled = false, current = false) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = label;
    btn.disabled = disabled;
    if (current) btn.setAttribute('aria-current', 'page');
    btn.setAttribute('aria-label', current ? `第 ${page} 頁，目前頁` : `前往第 ${page} 頁`);
    btn.addEventListener('click', () => {
        if (!disabled && !current) goToPage(page);
    });
    return btn;
}

function createSelectControl(className, labelText, ariaLabel, options, selectedValue, onChange) {
    const label = document.createElement('label');
    label.className = className;
    label.textContent = labelText;
    const select = document.createElement('select');
    select.setAttribute('aria-label', ariaLabel);
    options.forEach(({ value, label: text }) => {
        const option = document.createElement('option');
        option.value = String(value);
        option.textContent = text;
        option.selected = value === selectedValue;
        select.appendChild(option);
    });
    select.addEventListener('change', () => onChange(select.value));
    label.appendChild(select);
    return label;
}

function createPaginationBar(total, position = 'top', includeOptions = position === 'top') {
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    const start = (currentPage - 1) * pageSize + 1;
    const end = Math.min(total, currentPage * pageSize);
    const bar = document.createElement('nav');
    bar.className = `pagination-bar ${position}`;
    bar.setAttribute('aria-label', position === 'top' ? '查詢結果分頁' : '查詢結果底部分頁');

    const summary = document.createElement('div');
    summary.className = 'pagination-summary';
    summary.innerHTML = `找到<b>${total}</b>條，顯示<b>${start}–${end}</b>條 / 第<b>${currentPage}</b>頁，共<b>${totalPages}</b>頁`;
    bar.appendChild(summary);

    const controls = document.createElement('div');
    controls.className = 'pagination-controls';

    if (includeOptions) {
        if (total > 1) {
            const viewSwitch = document.createElement('div');
            viewSwitch.className = 'view-switch';
            viewSwitch.setAttribute('role', 'group');
            viewSwitch.setAttribute('aria-label', '結果視圖模式');
            viewSwitch.innerHTML = `
                <button type="button" class="${resultView === 'card' ? 'active' : ''}" data-result-view="card" aria-pressed="${resultView === 'card'}">卡片</button>
                <button type="button" class="${resultView === 'table' ? 'active' : ''}" data-result-view="table" aria-pressed="${resultView === 'table'}">列表</button>`;
            controls.appendChild(viewSwitch);
        }
        controls.appendChild(createSelectControl(
            'pagination-size', '每頁', '每頁顯示條數',
            PAGE_SIZE_OPTIONS.map(size => ({ value: size, label: `${size}條` })),
            pageSize, changePageSize
        ));
        controls.appendChild(createSelectControl(
            'sort-select', '排序', '結果排序方式',
            SORT_OPTIONS, currentSort, changeSort
        ));
    }

    if (totalPages > 1) {
        controls.appendChild(createPageButton('首頁', 1, currentPage === 1));
        controls.appendChild(createPageButton('上一頁', currentPage - 1, currentPage === 1));

        let last = 0;
        pageWindow(currentPage, totalPages).forEach(page => {
            if (page - last > 1) {
                const ellipsis = document.createElement('span');
                ellipsis.className = 'pagination-ellipsis';
                ellipsis.textContent = '…';
                controls.appendChild(ellipsis);
            }
            controls.appendChild(createPageButton(String(page), page, false, page === currentPage));
            last = page;
        });

        controls.appendChild(createPageButton('下一頁', currentPage + 1, currentPage === totalPages));
        controls.appendChild(createPageButton('末頁', totalPages, currentPage === totalPages));
    }

    bar.appendChild(controls);
    return bar;
}

function renderResultCard(item, idx) {
    const card = document.createElement('div');
    card.className = 'result-card';
    card.lang = document.documentElement.lang;
    card.style.animationDelay = `${Math.min(idx, 10) * 0.06}s`;
    card.dataset.char = item.z || '';
    card.dataset.phonetic = item.y || '';
    const safeZ = escapeHtml(item.z) || '？';
    const safeA = escapeHtml(item.a);
    const safeY = escapeHtml(item.y) || '—';
    const safeP = escapeHtml(item.p) || '—';
    const safeM = escapeHtml(item.m);
    const ziUrl = item.z ? encodeURIComponent(item.z) : '';
    const rhymeBase = `https://suzukish.sakura.ne.jp/search/xianqin/index.php?yunzi=${ziUrl}`;

    let tags = '';
    if (item.a) tags += `<button class="tag xiesheng-tag" type="button" data-exact-search="${safeA}" title="點擊查找同諧聲域字" aria-label="諧聲域 ${safeA}，點擊查詢同域字">諧聲域: ${safeA}</button>`;
    if (item.s === 1) tags += `<a class="tag rhyme-tag" href="${rhymeBase}" target="_blank" rel="noopener noreferrer" title="在先秦兩漢韻部資料庫查閱詩經韻">見詩經韻</a>`;
    if (item.q === 1) tags += `<a class="tag rhyme-tag" href="${rhymeBase}" target="_blank" rel="noopener noreferrer" title="在先秦兩漢韻部資料庫查閱戰國韻">見戰國韻</a>`;

    let meaningsHtml = '<p class="empty-meaning">暫無釋義</p>';
    let meaningNote = '';
    if (item.d?.[1]?.length > 0) {
        meaningNote = item.d[0] ? `<span class="section-note">（${escapeHtml(item.d[0])}）</span>` : '';
        meaningsHtml = `<ol class="meanings-list">${item.d[1].map((m, i) =>
            `<li><span class="sense-num">${i + 1}</span><span class="meaning-text">${parseLinks(m, formatRichText)}</span></li>`
        ).join('')}</ol>`;
    }

    const annotationHtml = item.n ? renderAnnotation(item.n) : '';

    card.innerHTML = `
        <div class="char-banner">
            <div class="char-glyph-wrap">
                <div class="char-glyph">${safeZ}</div>
                ${item.z ? `<a class="zi-link" href="https://zi.tools/zi/${ziUrl}" target="_blank" rel="noopener" title="在字統網查閱字源">字統↗</a>` : ''}
            </div>
            <div class="char-phonetics">
                <div class="phonetic-row">
                    <span class="phonetic-label">擬音</span>
                    <span class="phonetic-value">${safeY}</span>
                    ${item.y ? `<button class="copy-btn" type="button" data-copy-text="${safeY}" title="複製擬音" aria-label="複製擬音">複製</button>` : ''}
                </div>
                <div class="phonetic-row">
                    <span class="phonetic-label">拼音</span>
                    <span class="pinyin-value">${safeP}</span>
                    ${item.p ? `<button class="copy-btn" type="button" data-copy-text="${safeP}" title="複製拼音" aria-label="複製拼音">複製</button>` : ''}
                </div>
                ${item.m ? `
                <div class="phonetic-row">
                    <span class="phonetic-label">聲首</span>
                    <button class="initial-value initial-search" type="button" data-exact-search="${safeM}" title="點擊查找同聲首字" aria-label="聲首 ${safeM}，點擊查詢同聲首字">${safeM}</button>
                </div>` : ''}
                ${tags ? `<div class="char-tags">${tags}</div>` : ''}
            </div>
            <button class="export-btn" type="button" title="導出爲圖片" aria-label="導出此條目爲圖片">📷 導出</button>
        </div>
        <div class="card-body">
            <div class="section">
                <div class="section-header">
                    <span class="section-label">釋義</span>${meaningNote}
                </div>
                ${meaningsHtml}
            </div>
            ${annotationHtml ? `
            <div class="section-divider"></div>
            <div class="section">
                <div class="section-header">
                    <span class="section-label">注釋</span>
                </div>
                <div class="text-block">${annotationHtml}</div>
            </div>` : ''}
        </div>`;
    return card;
}

function renderCompactTable(items) {
    const wrap = document.createElement('div');
    wrap.className = 'compact-table-wrap';
    wrap.lang = document.documentElement.lang;

    const rowsHtml = items.map((item, idx) => {
        const safeZ = escapeHtml(item.z) || '？';
        const safeY = escapeHtml(item.y) || '—';
        const safeP = escapeHtml(item.p) || '—';
        const safeM = escapeHtml(item.m);
        const safeA = escapeHtml(item.a);
        const ziUrl = item.z ? encodeURIComponent(item.z) : '';
        const rhymeBase = `https://suzukish.sakura.ne.jp/search/xianqin/index.php?yunzi=${ziUrl}`;
        const rhymes = [item.s === 1 ? '詩' : '', item.q === 1 ? '戰' : ''].filter(Boolean).join('·') || '—';
        const firstMeaning = item.d?.[1]?.[0]
            ? String(item.d[1][0]).replace(/\s+/g, ' ').trim()
            : (item.n ? String(item.n).replace(/\s+/g, ' ').trim() : '暫無釋義');

        let meaningsHtml = '<p class="empty-meaning">暫無釋義</p>';
        let meaningNote = '';
        if (item.d?.[1]?.length > 0) {
            meaningNote = item.d[0] ? `<span class="section-note">（${escapeHtml(item.d[0])}）</span>` : '';
            meaningsHtml = `<ol class="meanings-list">${item.d[1].map((m, i) =>
                `<li><span class="sense-num">${i + 1}</span><span class="meaning-text">${parseLinks(m, formatRichText)}</span></li>`
            ).join('')}</ol>`;
        }
        const annotationHtml = item.n ? renderAnnotation(item.n) : '';

        return `
            <tr class="compact-row" data-compact-toggle="${idx}" tabindex="0" role="button" aria-expanded="false">
                <td class="compact-char">${safeZ}</td>
                <td class="compact-phonetic">${safeY}</td>
                <td class="compact-pinyin">${safeP}</td>
                <td>${item.m ? `<button type="button" class="compact-link-btn" data-exact-search="${safeM}" title="查詢同聲首字">${safeM}</button>` : '—'}</td>
                <td>${item.a ? `<button type="button" class="compact-link-btn compact-domain" data-exact-search="${safeA}" title="查詢同諧聲域字">${safeA}</button>` : '—'}</td>
                <td class="compact-rhyme">${rhymes}</td>
                <td class="compact-summary" title="${escapeHtml(firstMeaning)}">${escapeHtml(firstMeaning)}</td>
                <td class="compact-expand-cell">展開 ▾</td>
            </tr>
            <tr class="compact-detail-row" data-compact-detail="${idx}" hidden>
                <td colspan="8">
                    <div class="compact-detail-inner">
                        <div class="compact-detail-links">
                            ${item.z ? `<a href="https://zi.tools/zi/${ziUrl}" target="_blank" rel="noopener">字統網字源↗</a>` : ''}
                            ${item.s === 1 ? `<a href="${rhymeBase}" target="_blank" rel="noopener noreferrer">見詩經韻↗</a>` : ''}
                            ${item.q === 1 ? `<a href="${rhymeBase}" target="_blank" rel="noopener noreferrer">見戰國韻↗</a>` : ''}
                        </div>
                        <div class="section">
                            <div class="section-header"><span class="section-label">釋義</span>${meaningNote}</div>
                            ${meaningsHtml}
                        </div>
                        ${annotationHtml ? `
                        <div class="section-divider"></div>
                        <div class="section">
                            <div class="section-header"><span class="section-label">注釋</span></div>
                            <div class="text-block">${annotationHtml}</div>
                        </div>` : ''}
                    </div>
                </td>
            </tr>`;
    }).join('');

    wrap.innerHTML = `
        <table class="compact-table">
            <thead>
                <tr>
                    <th>字</th>
                    <th>擬音</th>
                    <th>拼音</th>
                    <th>聲首</th>
                    <th>諧聲域</th>
                    <th>韻例</th>
                    <th>釋義摘要</th>
                    <th></th>
                </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
        </table>`;
    return wrap;
}

function renderPaginatedResults(updateUrl = true, shouldScroll = false) {
    const resultsDiv = $('results');
    resultsDiv.replaceChildren();
    if (!currentQuery) return;

    if (!currentResults.length) {
        resultsDiv.setAttribute('aria-label', '查詢結果：無結果');
        resultsDiv.innerHTML = `<div class="no-result" role="status">未找到「${escapeHtml(currentQuery)}」的相關條目<br><span>可嘗試輸入單個漢字、拼音、諧聲域或使用正則</span></div>`;
        if (updateUrl) updateSearchUrl();
        return;
    }

    const sortedResults = sortResults(currentResults, currentSort);
    const totalPages = Math.max(1, Math.ceil(sortedResults.length / pageSize));
    currentPage = Math.min(Math.max(1, currentPage), totalPages);
    const startIndex = (currentPage - 1) * pageSize;
    const displayResults = sortedResults.slice(startIndex, startIndex + pageSize);
    resultsDiv.setAttribute('aria-label', `查詢結果：共 ${sortedResults.length} 條，第 ${currentPage} 頁，共 ${totalPages} 頁`);

    resultsDiv.appendChild(createPaginationBar(sortedResults.length, 'top'));

    if (resultView === 'table' && displayResults.length > 1) {
        resultsDiv.appendChild(renderCompactTable(displayResults));
    } else {
        const fragment = document.createDocumentFragment();
        displayResults.forEach((item, idx) => fragment.appendChild(renderResultCard(item, idx)));
        resultsDiv.appendChild(fragment);
    }

    if (currentResults.length > pageSize) {
        resultsDiv.appendChild(createPaginationBar(sortedResults.length, 'bottom', false));
    }

    if (updateUrl) updateSearchUrl();
    if (shouldScroll) {
        document.querySelector('.search-container')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function goToPage(page) {
    const totalPages = Math.max(1, Math.ceil(currentResults.length / pageSize));
    const nextPage = Math.min(Math.max(1, parseInt(page, 10) || 1), totalPages);
    if (nextPage === currentPage) return;
    currentPage = nextPage;
    renderPaginatedResults(true, true);
}

function changePageSize(value) {
    pageSize = normalizePageSize(value);
    writeStorage(PAGE_SIZE_STORAGE_KEY, String(pageSize));
    currentPage = 1;
    renderPaginatedResults(true, true);
}

function changeSort(value) {
    if (currentSort === value) return;
    currentSort = value;
    currentPage = 1;
    renderPaginatedResults(true, false);
}

function searchDict(updateUrl = true) {
    const mode = getSelectedMode();
    const rawValue = getSearchInputValue();
    const query = rawValue.trim();
    setSearchInputValue(rawValue);
    const resultsDiv = $('results');
    const regexErrorDiv = $('regexError');

    currentQuery = query;
    currentMode = mode;
    currentResults = [];
    currentPage = updateUrl ? 1 : pendingUrlPage;
    syncWelcomeButton();

    resultsDiv.replaceChildren();
    regexErrorDiv.style.display = 'none';
    regexErrorDiv.textContent = '';
    if (!query) {
        if (updateUrl) updateSearchUrl();
        renderWelcomePage();
        renderSearchHistory();
        return;
    }

    $('searchHistory')?.replaceChildren();

    // Batch mode
    if (mode === 'batch') {
        renderBatchResults(query);
        if (updateUrl) updateSearchUrl();
        return;
    }

    let results = [];
    if (mode === 'meaning') {
        const [firstChar] = query;
        results = Array.from(meaningIndex.get(firstChar) || [], i => dictData[i])
            .filter(item => item.d?.[1]?.some(m => m.includes(query)) || item.n?.includes(query));
    } else {
        const isRegexMode = mode === 'regex' || (query.startsWith('/') && query.endsWith('/') && query.length > 2);
        const isExactMode = mode === 'exact' || (query.startsWith('"') && query.endsWith('"') && query.length > 2);

        if (isRegexMode) {
            const match = query.match(/^\/(.+)\/([gimsuy]*)$/);
            const result = safeRegex(match ? match[1] : query, match ? match[2] : '');
            if (!result.ok) {
                regexErrorDiv.textContent = result.msg;
                regexErrorDiv.style.display = 'block';
                return;
            }
            results = dictData.filter(item => regexMatches(result.regex, item.z, item.y, item.p, item.a));
        } else if (isExactMode) {
            const exactStr = (query.startsWith('"') && query.endsWith('"')) ? query.slice(1, -1) : query;
            const seen = new Set();
            ALL_INDEX_KEYS.forEach(k => appendUnique(results, seen, exactIndexes[k].get(exactStr)));
        } else {
            const tokens = query.split(/\s+/).flatMap(p =>
                (p.match(CJK_TOKEN_RE) || []).flatMap(m => CJK_RE.test(m) ? Array.from(m) : [m])
            );
            if (!tokens.length) tokens.push(query);

            const seen = new Set();
            tokens.forEach(val => {
                const isUpper = /^[A-Z0-9]+$/.test(val);
                const isHan = CJK_RE.test(val);
                BASE_INDEX_KEYS.forEach(k => appendUnique(results, seen, exactIndexes[k].get(val)));

                if (isUpper) {
                    for (const [domain, items] of exactIndexes.a) {
                        if (domain.includes(val)) appendUnique(results, seen, items);
                    }
                }
                if (!isHan) {
                    dictData.forEach(item => {
                        if (!seen.has(item) && (item.y?.includes(val) || item.p?.includes(val))) {
                            seen.add(item);
                            results.push(item);
                        }
                    });
                }
            });
        }
    }

    currentResults = results;
    if (results.length) {
        updateSearchHistory(history => [
            { query, mode },
            ...history.filter(h => !(h.query === query && h.mode === mode)),
        ].slice(0, HISTORY_MAX));
    }
    renderPaginatedResults(updateUrl);
}

function buildBatchState(text) {
    const allChars = Array.from(text);
    const sliced = allChars.slice(0, BATCH_MAX_LENGTH);
    const tokens = [];
    const rows = [];
    sliced.forEach(ch => {
        if (CJK_RE.test(ch)) {
            const occIdx = rows.length;
            const items = exactIndexes.z.get(ch) || [];
            rows.push({ occIdx, char: ch, items });
            tokens.push({ type: 'char', occIdx, char: ch });
        } else {
            tokens.push({ type: 'punct', raw: ch });
        }
    });
    return {
        text,
        totalInputLen: allChars.length,
        tokens,
        rows,
        selections: new Map(),
        activeOcc: null,
    };
}

function renderBatchInspector(state) {
    if (state.activeOcc == null) return '';
    const row = state.rows[state.activeOcc];
    if (!row || !row.items.length) return '';

    const selectedIdx = state.selections.get(row.occIdx) ?? 0;
    const sameCharCount = state.rows.filter(r => r.char === row.char).length;
    const safeChar = escapeHtml(row.char);

    const readingsHtml = row.items.map((it, idx) => {
        const isSelected = idx === selectedIdx;
        const firstMeaning = it.d?.[1]?.[0]
            ? String(it.d[1][0]).replace(/\s+/g, ' ').trim().slice(0, 72)
            : (it.n ? String(it.n).replace(/\s+/g, ' ').trim().slice(0, 72) : '暫無釋義');
        return `
            <li class="batch-reading-item${isSelected ? ' is-selected' : ''}"
                role="button" tabindex="0"
                data-select-occ="${row.occIdx}" data-select-reading="${idx}">
                <span class="batch-reading-phonetic">${escapeHtml(it.y || '—')}</span>
                <span class="batch-reading-pinyin">${escapeHtml(it.p || '—')}</span>
                ${it.a ? `<span class="batch-reading-domain">${escapeHtml(it.a)}</span>` : ''}
                <span class="batch-reading-meaning">${escapeHtml(firstMeaning)}</span>
                ${sameCharCount > 1 && row.items.length > 1 ? `<button type="button" class="batch-inspector-link" data-select-reading="${idx}" data-select-all-char="${safeChar}" title="將全篇所有「${safeChar}」均設為此讀音">全篇適用</button>` : ''}
            </li>`;
    }).join('');

    return `
        <div class="batch-inspector" role="region" aria-label="字音選擇與釋義預覽">
            <div class="batch-inspector-header">
                <div class="batch-inspector-title">
                    <span class="batch-inspector-char">${safeChar}</span>
                    <span class="batch-inspector-sub">${row.items.length > 1 ? `共 ${row.items.length} 個讀音（點擊可切換此處標音）` : '單一讀音'}</span>
                </div>
                <div class="batch-inspector-actions">
                    <button type="button" class="batch-inspector-link" data-char-search="${safeChar}">查閱完整詞條</button>
                    <button type="button" class="batch-inspector-close" data-close-inspector="true" aria-label="關閉">關閉</button>
                </div>
            </div>
            <ul class="batch-reading-list">${readingsHtml}</ul>
        </div>`;
}

function renderBatchResults(text) {
    const resultsDiv = $('results');
    if (!_batchState || _batchState.text !== text) {
        _batchState = buildBatchState(text);
    }
    const state = _batchState;
    const { rows, tokens, selections } = state;
    _batchRows = rows;

    if (!rows.length) {
        resultsDiv.innerHTML = '<div class="no-result" role="status">未找到可標音的漢字<br><span>請輸入包含漢字的文本</span></div>';
        return;
    }

    const totalChars = rows.length;
    const foundChars = rows.filter(r => r.items.length > 0).length;
    const polyphoneChars = rows.filter(r => r.items.length > 1).length;
    const totalRows = rows.reduce((sum, r) => sum + Math.max(1, r.items.length), 0);
    const truncationNote = state.totalInputLen > BATCH_MAX_LENGTH ? `，已截取前${BATCH_MAX_LENGTH}字` : '';

    const toolbarHtml = `
        <div class="batch-actions">
            <div class="batch-actions-group">
                <div class="view-switch" role="group" aria-label="批量標音視圖切換">
                    <button type="button" class="${batchView === 'ruby' ? 'active' : ''}" data-batch-view="ruby" aria-pressed="${batchView === 'ruby'}">段落注音</button>
                    <button type="button" class="${batchView === 'table' ? 'active' : ''}" data-batch-view="table" aria-pressed="${batchView === 'table'}">字表視圖</button>
                </div>
                ${batchView === 'ruby' ? `
                <div class="view-switch" role="group" aria-label="注音內容切換">
                    <button type="button" class="${batchRubyField === 'y' ? 'active' : ''}" data-batch-ruby="y" aria-pressed="${batchRubyField === 'y'}">擬音</button>
                    <button type="button" class="${batchRubyField === 'p' ? 'active' : ''}" data-batch-ruby="p" aria-pressed="${batchRubyField === 'p'}">拼音</button>
                </div>` : ''}
            </div>
            <div class="batch-actions-group">
                <button type="button" data-batch-copy="text" title="複製為標音文本">複製標音文本</button>
                <button type="button" data-batch-copy="tsv" title="複製為 TSV 格式（可貼入 Excel）">複製 TSV</button>
                ${batchView === 'ruby' ? `<button type="button" data-batch-export="true" title="導出段落注音為圖片">📷 導出</button>` : ''}
            </div>
        </div>`;

    let bodyHtml = '';
    if (batchView === 'ruby') {
        const linesHtml = [];
        let currentLine = '';
        tokens.forEach(tok => {
            if (tok.type === 'punct') {
                if (tok.raw === '\n') {
                    linesHtml.push(`<div class="batch-line">${currentLine || '&nbsp;'}</div>`);
                    currentLine = '';
                } else if (tok.raw !== '\r') {
                    currentLine += escapeHtml(tok.raw);
                }
                return;
            }
            const row = rows[tok.occIdx];
            const safeChar = escapeHtml(row.char);
            if (!row.items.length) {
                currentLine += `<ruby class="ruby-char is-missing" title="未收錄">${safeChar}<rt>—</rt></ruby>`;
                return;
            }
            const hasCustom = selections.has(row.occIdx);
            const selIdx = selections.get(row.occIdx) ?? 0;
            const chosen = row.items[selIdx] || row.items[0];
            const rubyVal = chosen[batchRubyField] || '—';
            const classes = [
                'ruby-char',
                row.items.length > 1 ? 'is-polyphone' : '',
                hasCustom ? 'is-custom' : '',
                state.activeOcc === row.occIdx ? 'is-active' : '',
            ].filter(Boolean).join(' ');
            const tip = row.items.length > 1
                ? `多音字（共${row.items.length}音）：點擊切換讀音或查看釋義`
                : '點擊查看釋義';
            currentLine += `<ruby class="${classes}" data-occ-idx="${row.occIdx}" tabindex="0" role="button" title="${tip}">${safeChar}<rt>${escapeHtml(rubyVal)}</rt></ruby>`;
        });
        if (currentLine || !linesHtml.length) {
            linesHtml.push(`<div class="batch-line">${currentLine}</div>`);
        }

        bodyHtml = `
            ${renderBatchInspector(state)}
            <div class="batch-passage-card" data-char="批量標音">
                <div class="batch-passage-hint">
                    <span>點擊漢字可預覽釋義${polyphoneChars > 0 ? `；虛線標記為多音字（共 ${polyphoneChars} 處），點擊可切換讀音` : ''}</span>
                </div>
                <div class="batch-passage-body">${linesHtml.join('')}</div>
            </div>`;
    } else {
        let tableRows = '';
        let idx = 0;
        rows.forEach(row => {
            if (!row.items.length) {
                idx++;
                tableRows += `<tr><td>${idx}</td><td class="batch-char">${escapeHtml(row.char)}</td><td class="batch-not-found" colspan="3">未收錄</td></tr>`;
            } else {
                const span = row.items.length > 1 ? ` rowspan="${row.items.length}"` : '';
                row.items.forEach((item, i) => {
                    idx++;
                    const lead = i === 0 ? `<td${span}>${idx}</td><td class="batch-char"${span}>${escapeHtml(row.char)}</td>` : '';
                    tableRows += `<tr>${lead}
                        <td class="batch-pinyin">${escapeHtml(item.p || '—')}</td>
                        <td class="batch-phonetic">${escapeHtml(item.y || '—')}</td>
                        <td class="batch-domain">${escapeHtml(item.a || '—')}</td></tr>`;
                });
            }
        });
        bodyHtml = `
            <div class="batch-table-wrap">
                <table class="batch-table">
                    <thead><tr><th>#</th><th>字</th><th>拼音</th><th>擬音</th><th>諧聲域</th></tr></thead>
                    <tbody>${tableRows}</tbody>
                </table>
            </div>`;
    }

    resultsDiv.innerHTML = `
        <div class="batch-container">
            ${toolbarHtml}
            ${bodyHtml}
            <p class="batch-summary">共 ${totalChars} 字，${foundChars} 字有擬音，${totalChars - foundChars} 字未收錄，展開 ${totalRows} 行${truncationNote}</p>
        </div>`;
}

function setupEventListeners() {
    // 全域快捷鍵：按下 / 快速 focus 搜尋框
    document.addEventListener('keydown', e => {
        const t = e.target;
        const isTyping = t instanceof HTMLElement &&
            (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
        if (e.key === '/' && !e.metaKey && !e.ctrlKey && !e.altKey && !isTyping) {
            e.preventDefault();
            getActiveInput()?.focus();
        }
    });

    $('welcomeBtn')?.addEventListener('click', () => {
        if (currentQuery) resetToWelcome(false);
        else $('results')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    $('themeToggle')?.addEventListener('click', () => {
        const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
        applyTheme(next, true);
    });

    $('clearSearchBtn')?.addEventListener('click', () => resetToWelcome(true));

    const searchInput = $('searchInput');
    const batchInput = $('batchInput');
    searchInput?.addEventListener('input', syncClearButton);
    batchInput?.addEventListener('input', syncClearButton);

    searchInput?.addEventListener('keydown', e => {
        if (e.key === 'Enter' && !e.isComposing) searchDict();
        else if (e.key === 'Escape' && searchInput.value) {
            e.preventDefault();
            resetToWelcome(true);
        }
    });
    batchInput?.addEventListener('keydown', e => {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !e.isComposing) {
            e.preventDefault();
            searchDict();
        } else if (e.key === 'Escape' && batchInput.value) {
            e.preventDefault();
            resetToWelcome(true);
        }
    });
    $('searchBtn')?.addEventListener('click', e => {
        if (e.currentTarget.dataset.action === 'retry') initDictionary();
        else searchDict();
    });
    document.querySelectorAll('input[name="searchMode"]').forEach(input => {
        input.addEventListener('change', () => {
            syncSearchModeUI();
            searchDict();
        });
    });
    syncSearchModeUI();

    $('reloadBtn')?.addEventListener('click', () => location.reload());
    $('dismissUpdateBtn')?.addEventListener('click', () => {
        const bar = $('updateBar');
        if (bar) bar.style.display = 'none';
    });
    $('results')?.addEventListener('click', handleResultsClick);
    $('results')?.addEventListener('keydown', e => {
        if ((e.key !== 'Enter' && e.key !== ' ') || !(e.target instanceof Element)) return;
        const compactRow = e.target.closest('[data-compact-toggle]');
        if (compactRow && !e.target.closest('button, a')) {
            e.preventDefault();
            toggleCompactDetail(compactRow);
            return;
        }
        const rubyChar = e.target.closest('.ruby-char[data-occ-idx]');
        if (rubyChar && _batchState) {
            e.preventDefault();
            const occIdx = parseInt(rubyChar.dataset.occIdx, 10);
            _batchState.activeOcc = _batchState.activeOcc === occIdx ? null : occIdx;
            renderBatchResults(_batchState.text);
            return;
        }
        const readingItem = e.target.closest('.batch-reading-item[data-select-reading]');
        if (readingItem && !e.target.closest('button') && _batchState) {
            e.preventDefault();
            const rIdx = parseInt(readingItem.dataset.selectReading, 10) || 0;
            const occIdx = parseInt(readingItem.dataset.selectOcc, 10);
            if (Number.isFinite(occIdx)) _batchState.selections.set(occIdx, rIdx);
            renderBatchResults(_batchState.text);
        }
    });

    const historyEl = $('searchHistory');
    historyEl?.addEventListener('click', e => {
        if (!(e.target instanceof Element)) return;
        if (e.target.closest('.history-clear-btn')) {
            updateSearchHistory(() => [], true);
            return;
        }
        const item = e.target.closest('.history-item');
        if (!item) return;
        if (e.target.closest('.history-item-delete')) {
            updateSearchHistory(h => h.filter(x => !(x.query === item.dataset.query && x.mode === item.dataset.mode)), true);
        } else {
            applySearch(item.dataset.query, item.dataset.mode);
        }
    });
    historyEl?.addEventListener('keydown', e => {
        if ((e.key !== 'Enter' && e.key !== ' ') || !(e.target instanceof Element)) return;
        const item = e.target.closest('.history-item');
        if (!item || e.target.closest('button')) return;
        e.preventDefault();
        applySearch(item.dataset.query, item.dataset.mode);
    });

    const backToTop = $('backToTop');
    const pageHeader = document.querySelector('.page-header');
    if (backToTop && pageHeader) {
        new IntersectionObserver(
            ([entry]) => backToTop.classList.toggle('visible', !entry.isIntersecting),
            { threshold: 0, rootMargin: '0px' }
        ).observe(pageHeader);

        backToTop.addEventListener('click', () => {
            window.scrollTo({ top: 0, behavior: 'smooth' });
            getActiveInput()?.focus({ preventScroll: true });
        });
    }

    window.addEventListener('popstate', loadFromUrl);
}

setupEventListeners();
renderWelcomePage();
initDictionary();

if ('serviceWorker' in navigator) {
    if (['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname)) {
        navigator.serviceWorker.getRegistrations()
            .then(regs => Promise.all(regs.map(r => r.unregister())))
            .catch(() => {});
    } else {
        window.addEventListener('load', () => {
            let hadController = !!navigator.serviceWorker.controller;
            navigator.serviceWorker.register('sw.js', { scope: './' }).catch(() => {});
            navigator.serviceWorker.addEventListener('controllerchange', () => {
                if (hadController) showUpdateNotification();
                hadController = true;
            });
        });
    }
}
