const $ = id => document.getElementById(id);

let dictData = [];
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
const CANGJIE_CH1 = '蒼頡作書，以教後嗣。幼子承詔，謹慎敬戒。勉力諷誦，晝夜勿置。苟務成史，計會辯治。超等軼群，出尤別異。初雖勞苦，卒必有憙。愨愿忠信，微密瘱㥶。';
const MODE_DEFAULTS = {
    default: {
        text: '風雅頌',
        placeholder: '示例：風雅頌（漢字、擬音、拼音、諧聲域分詞檢索）',
        tip: '填入默認模式示例“風雅頌”並查詢',
    },
    exact: {
        text: 'JANG',
        placeholder: '示例：JANG（精確匹配單一字頭、擬音、拼音、聲首或諧聲域）',
        tip: '填入精確模式示例“JANG”並查詢',
    },
    regex: {
        text: '^C\\.r',
        placeholder: '示例：^C\\.r（正則匹配字頭、擬音、拼音或諧聲域）',
        tip: '填入正則模式示例“^C\\.r”（特殊來母）並查詢',
    },
    meaning: {
        text: '楚簡',
        placeholder: '示例：楚簡 或 楚簡 通假（從釋義與注釋反查，空格分隔）',
        tip: '填入釋義反查示例“楚簡”並查詢',
    },
    batch: {
        text: CANGJIE_CH1,
        placeholder: `示例（《蒼頡篇》第一章，點“示例”即可標音）：\n${CANGJIE_CH1}`,
        tip: '填入《蒼頡篇》第一章示例並批量標音',
    },
};

const CJK_RANGE = '\\u{3400}-\\u{4DBF}\\u{4E00}-\\u{9FFF}\\u{F900}-\\u{FAFF}\\u{20000}-\\u{323AF}';
const CJK_RE = new RegExp(`[${CJK_RANGE}]`, 'u');
const CJK_TOKEN_RE = new RegExp(`[${CJK_RANGE}]+|[^${CJK_RANGE}]+`, 'gu');
const URL_RE = /((?:https?:\/\/)?(?:www\.)?[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?\.[a-zA-Z]{2,}(?:\/[a-zA-Z0-9._~:/?@!$&'()*+,;=%#-]*)?)/g;
const RICH_TOKEN_RE = /【[^【】\r\n]{1,40}】|\{[^{}\r\n]{1,20}\}/g;
const BATCH_MAX_LENGTH = 5000;
const REGEX_MAX_LEN = 100;
const DICT_STALL_TIMEOUT = 15000;
const REDOS_PATTERN = /(\(.*\*.*\*|\(.*\+.*\+|\(\?=.*\*|\(\?!.*\*|(\.\*){3,}|\(\w+\+\)\+|\(\w+\*\)\+)/;

const IMAGE_EXPORT_URL = 'vendor/html-to-image.min.js';
const IMAGE_EXPORT_TIMEOUT = 15000;
const EXPORT_FONT_WAIT_MS = 1500;

const DEFAULT_PAGE_SIZE = 50;
const PAGE_SIZE_OPTIONS = [20, 50, 100, 200];
const PAGE_SIZE_STORAGE_KEY = 'pboc-page-size';
const HISTORY_STORAGE_KEY = 'pboc-search-history';
const THEME_STORAGE_KEY = 'pboc-theme';
const VIEW_STORAGE_KEY = 'pboc-result-view';
const HISTORY_MAX = 20;
const SORT_OPTIONS = [
    { value: 'default',  label: '默認順序', field: null },
    { value: 'pinyin',   label: '按拼音',   field: 'p' },
    { value: 'phonetic', label: '按擬音',   field: 'y' },
    { value: 'domain',   label: '按諧聲域', field: 'a' },
];
const zhCollator = new Intl.Collator('zh', { sensitivity: 'base' });

const TONE_CLASSES = { 平: 'tone-ping', 上: 'tone-shang', 去: 'tone-qu', 入: 'tone-ru' };
const TONE_LIST = Object.entries(TONE_CLASSES);

const INITIAL_GROUP_DEFS = [
    { key: 'labial',     label: '唇音',       initials: ['p', 'pʰ', 'b', 'm', 'm̥'] },
    { key: 'dental',     label: '舌尖塞/鼻',  initials: ['t', 'st', 'tʰ', 'd', 'n', 'n̥'] },
    { key: 'sibilant',   label: '齒音',       initials: ['ts', 'tsʰ', 'dz', 's'] },
    { key: 'liquid',     label: '邊/流音',    initials: ['l', 'l̥', 'sl', 'ml', 'r', 'r̥', 'C.r', 'L'] },
    { key: 'palatal',    label: '羊系',       initials: ['j', 'j̊', 'kj', 'kʰj', 'sj', 'mj'] },
    { key: 'velar',      label: '舌根/喉音',  initials: ['k', 'kʰ', 'g', 'ŋ', 'ŋ̊', 'h', 'ʔ'] },
    { key: 'labiovelar', label: '圓唇舌根/喉', initials: ['kw', 'kʰw', 'gw', 'ŋw', 'w', 'ẘ', 'ʔw'] },
];
const INITIAL_TO_GROUP = new Map();
const CANONICAL_INITIALS = [];
INITIAL_GROUP_DEFS.forEach(g => {
    g.initials.forEach(init => {
        INITIAL_TO_GROUP.set(init, g.key);
        if (init !== 'L') CANONICAL_INITIALS.push(init);
    });
});

const INITIAL_FEATURE_DEFS = [
    { value: 'vson',   label: '清響音',      initials: ['m̥', 'n̥', 'l̥', 'r̥', 'j̊', 'ŋ̊', 'ẘ'] },
    { value: 'spref',  label: 's-前綴組',   initials: ['st', 'sl', 'sj'], suffix: '-' },
    { value: 'mpref',  label: 'm-前綴組',   initials: ['ml', 'mj'], suffix: '-' },
    { value: 'cr',     label: 'C.r-特殊來母', initials: ['C.r'], suffix: '-' },
    { value: 'kj',     label: 'k(ʰ)j-羊系', initials: ['kj', 'kʰj'], suffix: '-' },
    { value: 'asp',    label: '送氣清音',    initials: ['pʰ', 'tʰ', 'tsʰ', 'kʰ', 'kʰj', 'kʰw'] },
    { value: 'voiced', label: '全濁塞/塞擦', initials: ['b', 'd', 'dz', 'g', 'gw'] },
    { value: 'nasal',  label: '鼻音',        initials: ['m', 'm̥', 'ml', 'mj', 'n', 'n̥', 'ŋ', 'ŋ̊', 'ŋw'] },
];
const INITIAL_FEATURE_SETS = INITIAL_FEATURE_DEFS.map(f => [f.value, new Set(f.initials)]);

const RHYME_KEYS = [
    'a', 'aŋ_ak', 'aj_as', 'ar', 'an_at', 'am_ap', 'aw_awk',
    'e_es', 'eŋ_ek', 'en_et', 'em_ep', 'ew_ewk',
    'i_is', 'iŋ_ik', 'in_it', 'im_ip', 'iw_iwk',
    'ə', 'əŋ_ək', 'əj_əs', 'ən_ət', 'əm_əp',
    'o', 'oŋ_ok', 'oj_os', 'or', 'on_ot',
    'u', 'uŋ_uk', 'uj_us', 'un_ut', 'um_əps',
];
const RHYME_KEY_SET = new Set(RHYME_KEYS);
const SYLLABLE_RHYME_ROWS = RHYME_KEYS.map(key => {
    const [a, b] = key.split('_');
    return {
        key,
        vGroup: key[0],
        label: b ? `-${a} / -${b}` : (key === 'a' ? '-a / -ia' : `-${key}`),
        enterNote: b ? `入: -${b}` : (key.endsWith('r') ? '乾尾 -r' : '陰 / 去'),
    };
});
const CODA_PAIR = {
    ŋ: ['ŋ', 'k'], k: ['ŋ', 'k'], n: ['n', 't'], t: ['n', 't'],
    m: ['m', 'p'], p: ['m', 'p'], w: ['w', 'wk'], wk: ['w', 'wk'],
    j: ['j', 's'], s: ['j', 's'],
};
const BROAD_CODA_MAP = { w: 'w/wk', wk: 'w/wk', s: 't/s', t: 't/s', ps: 't/s', k: '∅/k', open: '∅/k' };
const ENTERING_TAILS = new Set(['p', 't', 'k', 'wk', 's', 'ps']);

const SYL_VGROUP_OPTIONS = [
    { val: 'all', label: '全部元音' },
    { val: 'a',   label: '-a/-ia' },
    { val: 'e',   label: '-e' },
    { val: 'i',   label: '-i' },
    { val: 'ə',   label: '-ə' },
    { val: 'o',   label: '-o' },
    { val: 'u',   label: '-u' },
];
const MEDIAL_DEFS = [
    { key: 'none', code: '',   label: '三等無-r- (∅)', btnLabel: '三等 (∅)',    short: '∅' },
    { key: 'r',    code: 'r',  label: '三等帶-r-',     btnLabel: '三等 (-r-)',  short: 'r' },
    { key: 'phr',  code: 'ˤ',  label: '非三等(ˤ)',     btnLabel: '非三等(ˤ)',  short: 'ˤ' },
    { key: 'phrr', code: 'ˤr', label: '非三等帶ˤr',    btnLabel: '非三等(ˤr)', short: 'ˤr' },
];
const SYL_MED_OPTIONS = [{ val: 'all', label: '全部等第' }, ...MEDIAL_DEFS.map(m => ({ val: m.key, label: m.btnLabel }))];

const FILTER_GROUPS = [
    {
        dim: 'ig',
        label: '聲母組',
        options: INITIAL_GROUP_DEFS.map(g => ({ value: g.key, label: g.label, tip: g.initials.join(', ') })),
    },
    {
        dim: 'feat',
        label: '聲母特徵',
        options: INITIAL_FEATURE_DEFS.map(f => ({
            value: f.value,
            label: f.label,
            tip: f.initials.map(s => `${s}${f.suffix || ''}`).join(', '),
        })),
    },
    {
        dim: 'med',
        label: '等第 / 介音',
        options: MEDIAL_DEFS.map(m => ({ value: m.key, label: m.label })),
    },
    {
        dim: 'vow',
        label: '主元音',
        options: ['a', 'ia', 'e', 'i', 'ə', 'o', 'u'].map(v => ({ value: v, label: `-${v}-` })),
    },
    {
        dim: 'coda',
        label: '韻尾',
        options: [
            { value: 'open', label: '陰聲 (-∅)' },
            { value: 'j',    label: '歌尾 (-j)' },
            { value: 'w',    label: '豪尾 (-w)' },
            { value: 'r',    label: '乾尾 (-r)' },
            { value: 'm',    label: '陽聲 (-m)' },
            { value: 'n',    label: '陽聲 (-n)' },
            { value: 'ŋ',    label: '陽聲 (-ŋ)' },
            { value: 'p',    label: '入聲 (-p)' },
            { value: 't',    label: '入聲 (-t)' },
            { value: 'k',    label: '入聲 (-k)' },
            { value: 'wk',   label: '藥覺 (-wk)' },
            { value: 's',    label: '去入 (-s)' },
            { value: 'ps',   label: '緝去 (-əps)' },
        ],
    },
    {
        dim: 'tone',
        label: '四聲類別',
        options: [
            { value: '平', label: '平聲' },
            { value: '上', label: '上聲 (-ʔ)' },
            { value: '去', label: '去聲 (-h)' },
            { value: '入', label: '入聲 (-p/-t/-k/-s)' },
        ],
    },
    {
        dim: 'att',
        label: '先秦韻例',
        options: [
            { value: 's', label: '見詩經韻' },
            { value: 'q', label: '見戰國韻' },
        ],
    },
];
const PH_SCALAR_FILTERS = [
    ['ig', 'initialGroup'], ['med', 'medKey'], ['vow', 'vowel'], ['coda', 'coda'], ['tone', 'tone'],
];

const VERSE_PARTICLES = new Set(['兮', '止', '之', '矣', '也', '焉', '哉', '乎', '思', '忌', '只', '些', '夫', '與', '歟', '邪', '耶', '耳', '爾', '云']);
const ALWAYS_PARTICLES = new Set(['兮', '矣', '也', '焉', '乎', '只', '些', '夫', '歟', '邪', '耶']);
const RHYME_COLOR_CLASSES = ['rhyme-c0', 'rhyme-c1', 'rhyme-c2', 'rhyme-c3', 'rhyme-c4', 'rhyme-c5', 'rhyme-c6', 'rhyme-c7'];
const BRACKET_PAIRS = new Map([
    ['“', '”'], ['「', '」'], ['『', '』'],
    ['（', '）'], ['(', ')'], ['《', '》'], ['〈', '〉'],
]);
const BRACKET_CLOSERS = new Set(BRACKET_PAIRS.values());

let dictionaryLoading = false;
let dictionaryReady = false;
let extraLoaded = false;
let extraLoadFailed = false;
let pendingUserSearch = false;
let isSampleQuery = false;
let dictionaryRefreshPromise = null;
let updateNotifiedKind = null;
let extraStatusTimer = null;
let lastSelectedMode = 'default';
let cachedHighlightQuery = '';
let cachedHighlightRe = null;
let _batchState = null;
let batchRubyField = 'y';
let batchRhymeMode = 'clause';
let batchIgnoreParticles = true;
let batchActiveRhymeKey = null;
let imageExportLoader = null;
const cachedFontEmbedCSS = new Map();

let activePageView = 'dict';
let filterPanelOpen = false;
const activeFilters = {
    ig: new Set(), feat: new Set(), med: new Set(), vow: new Set(),
    coda: new Set(), tone: new Set(), att: new Set(),
};
let syllableGridCache = null;
let syllableGridPaintPending = false;
let syllableGridGen = 0;
let syllableViewClock = 0;
const SYLLABLE_HTML_CACHE_MAX = 6;
const SYLLABLE_VIEW_CACHE_MAX = 3;
// 不支持 content-visibility 的瀏覽器上隱藏的整表仍會參與排版，此時不緩存 DOM。
const SYLLABLE_VIEW_CACHEABLE = Boolean(window.CSS?.supports?.('content-visibility', 'hidden'));
let syllableSearchTimer = null;
let syllableSearchComposing = false;
const syllableTableState = {
    vGroup: 'all',
    medial: 'all',
    displayMode: 'char',
    search: '',
    hideEmpty: true,
    activeCellKey: null,
};

let currentResults = [];
let cachedSortedSource = null;
let cachedSortedKey = null;
let cachedSortedList = null;
let currentQuery = '';
let currentMode = 'default';
let currentSort = 'default';
let currentPage = 1;
let pageSize = normalizePageSize(readStorage(PAGE_SIZE_STORAGE_KEY));
let resultView = readStorage(VIEW_STORAGE_KEY) === 'table' ? 'table' : 'card';

const cleanSpaces = s => String(s || '').replace(/\s+/g, ' ').trim();
const clipText = (s, max) => s.length > max ? `${s.slice(0, max - 2).replace(/[，、；：\s]+$/, '')}…` : s;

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
    try {
        if (value == null) localStorage.removeItem(key);
        else localStorage.setItem(key, value);
    } catch (_e) {}
}

function getSystemTheme() {
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function applyTheme(theme, persist = false) {
    const isDark = theme === 'dark';
    const nextTheme = isDark ? 'dark' : 'light';
    document.documentElement.dataset.theme = nextTheme;
    if ($('themeIconMoon')) $('themeIconMoon').hidden = isDark;
    if ($('themeIconSun')) $('themeIconSun').hidden = !isDark;
    if ($('themeLabel')) $('themeLabel').textContent = isDark ? '淺色' : '深色';
    document.querySelectorAll('meta[name="theme-color"]').forEach(meta => {
        meta.setAttribute('content', isDark ? '#1c1a17' : '#f7f3ee');
    });
    if (persist) writeStorage(THEME_STORAGE_KEY, nextTheme === getSystemTheme() ? null : nextTheme);
}

applyTheme(document.documentElement.dataset.theme || getSystemTheme());
window.matchMedia?.('(prefers-color-scheme: dark)')?.addEventListener?.('change', e => {
    if (!readStorage(THEME_STORAGE_KEY)) applyTheme(e.matches ? 'dark' : 'light');
});

function showUpdateNotification(kind = 'dict') {
    if (updateNotifiedKind === kind) return;
    updateNotifiedKind = kind;
    const bar = $('updateBar');
    const text = $('updateBarText');
    if (text) {
        text.textContent = kind === 'page'
            ? '頁面有新版本已就緒，重新載入即可使用'
            : '字庫有新版本已下載至本地，重新載入即可使用';
    }
    if (bar) bar.hidden = false;
}

function addToIndex(index, key, item) {
    if (!key) return;
    const normalized = String(key).trim();
    if (!normalized) return;
    let bucket = index.get(normalized);
    if (!bucket) index.set(normalized, (bucket = []));
    bucket.push(item);
}

function getTableRowKey(vowel, coda) {
    if (coda === 'ps') return 'um_əps';
    const v = vowel === 'ia' ? 'a' : vowel;
    if (coda === 'open') return (v === 'e' || v === 'i') ? `${v}_${v}s` : v;
    if (coda === 's' && (v === 'e' || v === 'i')) return `${v}_${v}s`;
    if (coda === 'r' && (v === 'a' || v === 'o')) return `${v}r`;
    if (v === 'u' && (coda === 'm' || coda === 'p')) return 'um_əps';
    const pair = CODA_PAIR[coda];
    if (pair) {
        const key = `${v}${pair[0]}_${v}${pair[1]}`;
        if (RHYME_KEY_SET.has(key)) return key;
    }
    return `${vowel}_${coda}`;
}

function parsePhonology(y) {
    if (!y || typeof y !== 'string') return null;
    const m = y.trim().match(/^([^aeiouə]+)(ia|[aeiouə])(.*)$/);
    if (!m) return null;
    const [, onset, vowel, rawTail] = m;
    const tail = rawTail.replace(/\?$/, '');

    let initial = onset;
    let medCode = '';
    if (onset.startsWith('C.r')) {
        initial = 'C.r'; medCode = onset.slice(3);
    } else if (onset.startsWith('r̥')) {
        initial = 'r̥'; medCode = onset.slice(2);
    } else if (onset.startsWith('r')) {
        initial = 'r'; medCode = onset.slice(1);
    } else {
        const m2 = onset.match(/^(.+?)(ˤ?r?)$/);
        if (m2) [, initial, medCode] = m2;
    }

    const medKey = medCode === 'ˤr' ? 'phrr' : (medCode === 'ˤ' ? 'phr' : (medCode === 'r' ? 'r' : 'none'));
    const initialGroup = INITIAL_TO_GROUP.get(initial) || 'other';

    let tone = '平';
    let coda = tail || 'open';
    if (tail.endsWith('ʔ')) {
        tone = '上';
        coda = tail.slice(0, -1) || 'open';
    } else if (tail.endsWith('h')) {
        tone = '去';
        coda = tail.slice(0, -1) || 'open';
    } else if (ENTERING_TAILS.has(tail)) {
        tone = '入';
    }

    const rhymeV = vowel === 'ia' ? 'a' : vowel;
    const strictRhyme = `-${rhymeV}${coda === 'open' ? '' : coda}`;
    const broadRhyme = `-${rhymeV}${BROAD_CODA_MAP[coda] || coda}`;

    const feats = new Set();
    for (const [k, set] of INITIAL_FEATURE_SETS) {
        if (set.has(initial)) feats.add(k);
    }

    return {
        initial,
        initialGroup,
        medKey,
        vowel,
        coda,
        tone,
        tableRow: getTableRowKey(vowel, coda),
        strictRhyme,
        broadRhyme,
        feats,
    };
}

function buildBaseIndexes() {
    BASE_INDEX_KEYS.forEach(k => exactIndexes[k].clear());
    syllableGridCache = null;

    dictData.forEach(item => {
        if (!item._ph && item.y) item._ph = parsePhonology(item.y);
        item._lcYP = `${item.y || ''}\0${item.p || ''}`.toLowerCase();
        BASE_INDEX_KEYS.forEach(k => addToIndex(exactIndexes[k], item[k], item));
    });
}

function decodeExtraInWorker(buffer, compressed) {
    const workerSrc = `self.onmessage = async ({ data: { buffer, compressed } }) => {
        try {
            let stream = new Response(buffer).body;
            if (compressed) {
                if (typeof DecompressionStream === 'undefined') throw new Error('NO_DECOMPRESSION_STREAM');
                stream = stream.pipeThrough(new DecompressionStream('gzip'));
            }
            self.postMessage({ ok: true, data: JSON.parse(await new Response(stream).text()) });
        } catch (err) {
            self.postMessage({ ok: false, message: err && err.message ? err.message : String(err) });
        }
    };`;
    const blobUrl = URL.createObjectURL(new Blob([workerSrc], { type: 'application/javascript' }));
    return new Promise((resolve, reject) => {
        let worker;
        try {
            worker = new Worker(blobUrl);
        } catch (err) {
            URL.revokeObjectURL(blobUrl);
            reject(err);
            return;
        }
        const cleanup = () => {
            worker.terminate();
            URL.revokeObjectURL(blobUrl);
        };
        worker.onmessage = ({ data }) => {
            cleanup();
            if (data?.ok) resolve(data.data);
            else reject(new Error(data?.message || 'Worker 解析失敗'));
        };
        worker.onerror = err => {
            cleanup();
            reject(err);
        };
        worker.postMessage({ buffer, compressed }, [buffer]);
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

function isCompressed(response) {
    const encoding = response.headers.get('content-encoding');
    return !encoding || encoding.toLowerCase() === 'identity';
}

function formatProgress(loaded, total) {
    return total ? `${Math.round((loaded / total) * 100)}%` : `${(loaded / 1024 / 1024).toFixed(2)} MB`;
}

function bodyWithProgress(response, progressCallback, stallMs = DICT_STALL_TIMEOUT) {
    if (!response.body || (!progressCallback && !(stallMs > 0))) return response.body;
    const total = parseInt(response.headers.get('content-length'), 10) || 0;
    let loaded = 0;
    let timer = null;
    const clear = () => { if (timer) { clearTimeout(timer); timer = null; } };
    const arm = controller => {
        if (!(stallMs > 0)) return;
        clear();
        timer = setTimeout(() => {
            timer = null;
            controller.error(new Error('字庫下載超時，請檢查網絡連線'));
        }, stallMs);
    };
    return response.body.pipeThrough(new TransformStream({
        start(controller) { arm(controller); },
        transform(chunk, controller) {
            arm(controller);
            loaded += chunk.byteLength;
            if (progressCallback) progressCallback(loaded, total);
            controller.enqueue(chunk);
        },
        flush() { clear(); },
        cancel() { clear(); },
    }));
}

async function streamAndParseJson(response, progressCallback, { compressed = false } = {}) {
    if (compressed && !('DecompressionStream' in window)) {
        throw new Error('此瀏覽器不支持DecompressionStream，無法直接讀取.json.gz。需要Chrome 80+/Firefox 113+/Safari 16.4+');
    }
    let stream = bodyWithProgress(response, progressCallback);
    if (compressed) stream = stream.pipeThrough(new DecompressionStream('gzip'));
    return JSON.parse(await new Response(stream).text());
}

function validateDictionaryPair(base, extra) {
    if (!Array.isArray(base) || !Array.isArray(extra) || !base.length || base.length !== extra.length) {
        throw new Error('基礎字庫與擴展字庫不完整或條目數不一致');
    }
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 10000) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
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
        const cache = await caches.open(state.cacheName);
        const responses = await Promise.all(DICT_URLS.map(url => cache.match(url)));
        if (responses.some(r => !r)) return null;
        return {
            ...state,
            fromCache: true,
            responses: new Map(DICT_URLS.map((url, i) => [url, responses[i]])),
            pendingFetches: new Map(),
        };
    } catch (error) {
        console.warn('瀏覽器無法開啟字庫緩存:', error);
        return null;
    }
}

function createDictionarySource(release) {
    return {
        ...release,
        cacheName: `${DICT_RELEASE_PREFIX}${release.version}`,
        fromCache: false,
        responses: new Map(),
        pendingFetches: new Map(),
    };
}

// 版本號只在發佈字庫時變動，頁面、樣式更新不會使字庫重新下載。
function fetchVersioned(url, source) {
    const requestUrl = new URL(url, document.baseURI);
    requestUrl.searchParams.set('v', source.version);
    return fetchWithTimeout(requestUrl.href, {}, DICT_STALL_TIMEOUT);
}

function prefetchGzResponse(url, source) {
    if (source.responses.has(url) || source.pendingFetches.has(url)) return;
    const promise = fetchVersioned(url, source);
    promise.catch(() => {});
    source.pendingFetches.set(url, promise);
}

async function getDictionarySource() {
    return (await readCachedDictionarySource()) || createDictionarySource(await fetchDictionaryVersion());
}

// 返回可直接讀取的 Response；source.responses 內保留未讀取的副本供保存與重試。
async function getGzResponse(url, source) {
    const cached = source.responses.get(url);
    if (cached) return cached.clone();
    const pending = source.pendingFetches.get(url);
    source.pendingFetches.delete(url);
    const response = await (pending || fetchVersioned(url, source));
    if (!response.ok) throw new Error(`請求${url}失敗：${response.status}`);
    source.responses.set(url, response.clone());
    return response;
}

function getSourceUpdatedAt(url, source) {
    return Date.parse(source.updatedAt) || Date.parse(source.responses.get(url)?.headers.get('last-modified') || '') || null;
}

async function loadGzJson(url, source, progressCallback = null, { inWorker = false, onDecodeStart = null } = {}) {
    const response = await getGzResponse(url, source);
    const compressed = isCompressed(response);
    let data;
    if (inWorker && typeof Worker === 'function' && typeof Blob === 'function') {
        try {
            const buffer = await (response.body
                ? new Response(bodyWithProgress(response, progressCallback)).arrayBuffer()
                : response.arrayBuffer());
            if (onDecodeStart) onDecodeStart();
            data = await decodeExtraInWorker(buffer, compressed);
        } catch (err) {
            console.warn('Worker 解析失敗，回退主線程解析:', err);
            const retryResp = source.responses.get(url)?.clone();
            if (!retryResp) throw err;
            data = await streamAndParseJson(retryResp, null, { compressed: isCompressed(retryResp) });
        }
    } else {
        data = await streamAndParseJson(response, progressCallback, { compressed });
    }
    return { data, updatedAt: getSourceUpdatedAt(url, source) };
}

async function cleanupOldDictCaches(keepCacheName) {
    try {
        const keys = await caches.keys();
        await Promise.all(
            keys.filter(k => k.startsWith(DICT_RELEASE_PREFIX) && k !== keepCacheName)
                .map(k => caches.delete(k))
        );
    } catch (_e) {}
}

async function saveDictionaryState(source) {
    const cache = await caches.open(DICT_CACHE);
    let current;
    try { current = await (await cache.match(DICT_VERSION_URL))?.json(); } catch (_error) {}
    if (Date.parse(current?.updatedAt) > Date.parse(source.updatedAt)) return false;
    await cache.put(DICT_VERSION_URL, new Response(JSON.stringify({
        version: source.version,
        updatedAt: source.updatedAt,
        cacheName: source.cacheName,
        checkedAt: Date.now(),
    }), { headers: { 'Content-Type': 'application/json' } }));
    cleanupOldDictCaches(source.cacheName);
    return true;
}

async function saveDictionarySource(source, baseData, extraData) {
    if (!('caches' in window)) return false;
    validateDictionaryPair(baseData, extraData);
    try {
        const cache = await caches.open(source.cacheName);
        await Promise.all(DICT_URLS.map(url => cache.put(url, source.responses.get(url).clone())));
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
    const [baseRes, extraRes] = await Promise.all(DICT_URLS.map(url => loadGzJson(url, next)));
    if (await saveDictionarySource(next, baseRes.data, extraRes.data)) showUpdateNotification();
}

function requestDictionaryPersistence() {
    if (navigator.storage?.persisted && navigator.storage?.persist) {
        navigator.storage.persisted()
            .then(persistent => persistent || navigator.storage.persist())
            .catch(() => {});
    }
}

function fallbackCopyText(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (_e) { ok = false; }
    ta.remove();
    return ok;
}

async function copyText(text, btnElement) {
    let copied = false;
    try {
        if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(text);
            copied = true;
        }
    } catch (_err) {
        copied = false;
    }
    if (!copied) copied = fallbackCopyText(text);
    if (!btnElement) return;

    if (!('origText' in btnElement.dataset)) btnElement.dataset.origText = btnElement.textContent;
    if (btnElement._copyTimer) clearTimeout(btnElement._copyTimer);
    btnElement.classList.remove('is-copied', 'is-copy-failed');
    if (copied) {
        btnElement.textContent = '已複製';
        btnElement.classList.add('is-copied');
    } else {
        btnElement.textContent = '複製失敗';
        btnElement.classList.add('is-copy-failed');
    }
    btnElement._copyTimer = setTimeout(() => {
        btnElement.textContent = btnElement.dataset.origText;
        btnElement.classList.remove('is-copied', 'is-copy-failed');
        btnElement._copyTimer = null;
    }, 1500);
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
    const scrollBody = card.querySelector('.batch-passage-body');
    const prevScrollTop = scrollBody ? scrollBody.scrollTop : 0;
    btn.disabled = true;
    btn.textContent = '準備中…';

    try {
        const htmlToImage = await loadImageExportLibrary();
        if (document.fonts?.ready) {
            await Promise.race([
                document.fonts.ready,
                new Promise(resolve => window.setTimeout(resolve, EXPORT_FONT_WAIT_MS)),
            ]);
        }
        btn.textContent = '導出中…';

        let fontEmbedCSS;
        if (typeof htmlToImage.getFontEmbedCSS === 'function') {
            const cacheKey = card.classList.contains('batch-passage-card') ? 'batch' : 'card';
            if (!cachedFontEmbedCSS.has(cacheKey)) {
                cachedFontEmbedCSS.set(cacheKey, htmlToImage.getFontEmbedCSS(card, { cacheBust: false }).catch(() => {
                    cachedFontEmbedCSS.delete(cacheKey);
                    return undefined;
                }));
            }
            fontEmbedCSS = await cachedFontEmbedCSS.get(cacheKey);
        }

        const options = {
            pixelRatio: Math.min(2, window.devicePixelRatio || 1),
            backgroundColor: window.getComputedStyle(card).backgroundColor,
            cacheBust: false,
            filter: node => !node.classList?.contains('copy-btn') &&
                !node.classList?.contains('export-btn') &&
                !node.classList?.contains('batch-passage-hint'),
            style: { margin: '0', animation: 'none', transform: 'none', opacity: '1' }
        };
        if (fontEmbedCSS) options.fontEmbedCSS = fontEmbedCSS;

        card.classList.add('is-exporting');
        const dataUrl = await htmlToImage.toPng(card, options);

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
        card.classList.remove('is-exporting');
        if (scrollBody) scrollBody.scrollTop = prevScrollTop;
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

function setSearchInputValue(val, { all = false } = {}) {
    const str = String(val ?? '');
    // 值相同時不重新賦值，以免清掉瀏覽器的撤銷記錄。
    const assign = el => { if (el && el.value !== str) el.value = str; };
    if (all) {
        assign($('searchInput'));
        assign($('batchInput'));
    } else {
        assign(getActiveInput());
    }
    syncClearButton();
}

// 以編輯操作清空輸入框，保留撤銷記錄，誤清後可用 Ctrl+Z 恢復。
function clearInputUndoable(el) {
    if (!el?.value) return;
    el.focus();
    el.select();
    let ok = false;
    try { ok = document.execCommand('delete'); } catch (_e) { ok = false; }
    if (!ok || el.value) el.value = '';
}

function clearRegexError() {
    const div = $('regexError');
    if (div) {
        div.hidden = true;
        div.textContent = '';
    }
}

function setLoadProgress(percent = null) {
    const wrap = $('loadProgress');
    if (!wrap) return;
    if (percent === false) {
        wrap.hidden = true;
        wrap.classList.remove('is-indeterminate');
        return;
    }
    wrap.hidden = false;
    const bar = wrap.firstElementChild;
    if (percent == null || !Number.isFinite(percent)) {
        wrap.classList.add('is-indeterminate');
        if (bar) bar.style.width = '';
    } else {
        wrap.classList.remove('is-indeterminate');
        if (bar) bar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
    }
}

function syncBatchCharCount() {
    const meta = $('batchInputMeta');
    const countEl = $('batchCharCount');
    const isBatch = getSelectedMode() === 'batch';
    if (meta) meta.hidden = !isBatch;
    if (!isBatch || !countEl) return;
    const len = Array.from($('batchInput')?.value || '').length;
    countEl.textContent = `${len} / ${BATCH_MAX_LENGTH} 字`;
    countEl.classList.toggle('is-over-limit', len > BATCH_MAX_LENGTH);
}

function syncClearButton() {
    const hasText = Boolean(getSearchInputValue().length);
    const clearBtn = $('clearSearchBtn');
    if (clearBtn) {
        clearBtn.hidden = !hasText;
        clearBtn.title = getSelectedMode() === 'batch' ? '清空輸入（可用 Ctrl+Z 恢復）' : '清空輸入 (Esc)';
    }
    const sampleBtn = $('fillSampleBtn');
    if (sampleBtn) {
        const def = MODE_DEFAULTS[getSelectedMode()] || MODE_DEFAULTS.default;
        sampleBtn.hidden = hasText;
        sampleBtn.disabled = !dictionaryReady;
        sampleBtn.title = def.tip;
    }
    syncBatchCharCount();
}

function applyModeSample(mode = getSelectedMode()) {
    if (!dictionaryReady) return;
    const def = MODE_DEFAULTS[mode] || MODE_DEFAULTS.default;
    setSearchMode(mode);
    setSearchInputValue(def.text);
    isSampleQuery = true;
    searchDict(true);
}

function triggerUserSearch() {
    if (!dictionaryReady) {
        if (getSearchInputValue().trim() || hasActiveFilters()) {
            pendingUserSearch = true;
            const btn = $('searchBtn');
            if (btn && btn.dataset.action === 'loading') btn.textContent = '待查詢…';
        }
        return;
    }
    pendingUserSearch = false;
    searchDict(true, { recordHistory: true });
}

function getActiveFilterCount() {
    let count = 0;
    for (const set of Object.values(activeFilters)) count += set.size;
    return count;
}

function hasActiveFilters() {
    return getActiveFilterCount() > 0;
}

function clearAllFilters(rerender = true, closePanel = false) {
    for (const set of Object.values(activeFilters)) set.clear();
    if (closePanel) filterPanelOpen = false;
    renderPhonologyFilterPanel();
    if (rerender) searchDict(false);
}

function itemMatchesPhonologyFilters(item) {
    const ph = item._ph;
    if (activeFilters.att.size &&
        !(activeFilters.att.has('s') && item.s === 1) &&
        !(activeFilters.att.has('q') && item.q === 1)) {
        return false;
    }
    if (!ph) {
        return !PH_SCALAR_FILTERS.some(([dim]) => activeFilters[dim].size) && !activeFilters.feat.size;
    }
    for (const [dim, prop] of PH_SCALAR_FILTERS) {
        if (activeFilters[dim].size && !activeFilters[dim].has(ph[prop])) return false;
    }
    if (activeFilters.feat.size) {
        for (const f of activeFilters.feat) if (ph.feats.has(f)) return true;
        return false;
    }
    return true;
}

function syncFilterToggleButton() {
    const btn = $('filterToggleBtn');
    const badge = $('filterCountBadge');
    const count = getActiveFilterCount();
    const hideFilter = getSelectedMode() === 'batch' || activePageView === 'syllable';
    if (btn) {
        btn.hidden = hideFilter;
        btn.classList.toggle('is-active', filterPanelOpen || count > 0);
        btn.classList.toggle('is-open', !hideFilter && filterPanelOpen);
    }
    if (badge) {
        badge.textContent = String(count);
        badge.hidden = count === 0;
    }
}

function renderPhonologyFilterPanel() {
    const panel = $('phonologyFilterPanel');
    if (!panel) return;
    const hideFilter = getSelectedMode() === 'batch' || activePageView === 'syllable';
    panel.hidden = hideFilter || !filterPanelOpen;
    syncFilterToggleButton();
    if (hideFilter || !filterPanelOpen) return;

    if (!panel.firstElementChild) {
        const rowsHtml = FILTER_GROUPS.map(group => `
            <div class="filter-group-row">
                <span class="filter-group-label">${escapeHtml(group.label)}</span>
                <div class="filter-pills-wrap">${group.options.map(opt =>
                    `<button type="button" class="filter-pill" data-filter-dim="${escapeHtml(group.dim)}" data-filter-val="${escapeHtml(opt.value)}"${opt.tip ? ` title="${escapeHtml(opt.tip)}"` : ''}>${escapeHtml(opt.label)}</button>`
                ).join('')}</div>
            </div>`).join('');

        panel.innerHTML = `
            <div class="panel-header">
                <div class="filter-panel-title-wrap">
                    <span class="filter-panel-title">音韻條件組合篩選</span>
                    <span class="filter-panel-hint">同維度內為“或”，跨維度為“且”；可不輸入關鍵字直接篩選全字庫</span>
                </div>
                <div class="filter-panel-actions">
                    <button type="button" class="btn-outline is-danger" data-filter-action="reset" hidden></button>
                    <button type="button" class="btn-outline" data-filter-action="close">收起 ▴</button>
                </div>
            </div>
            <div class="filter-groups-body">${rowsHtml}</div>`;
    }

    const count = getActiveFilterCount();
    panel.querySelectorAll('.filter-pill[data-filter-dim]').forEach(pill => {
        pill.classList.toggle('is-active', Boolean(activeFilters[pill.dataset.filterDim]?.has(pill.dataset.filterVal)));
    });
    const resetBtn = panel.querySelector('[data-filter-action="reset"]');
    if (resetBtn) {
        resetBtn.hidden = count === 0;
        resetBtn.textContent = `重置全部 (${count})`;
    }
}

function toggleFilterPanel(forceState) {
    filterPanelOpen = typeof forceState === 'boolean' ? forceState : !filterPanelOpen;
    renderPhonologyFilterPanel();
}

function syncNavButtons() {
    const isSyllable = activePageView === 'syllable';
    const isWelcome = !isSyllable && !currentQuery && !hasActiveFilters();
    document.body.classList.toggle('is-syllable-view', isSyllable);
    for (const [id, active] of [['welcomeBtn', isWelcome], ['syllableTableBtn', isSyllable]]) {
        $(id)?.classList.toggle('is-active', active);
    }
    renderPhonologyFilterPanel();
}

function resetPendingSearch() {
    isSampleQuery = false;
    pendingUserSearch = false;
    const btn = $('searchBtn');
    if (!dictionaryReady && btn?.dataset.action === 'loading') btn.textContent = '加載中…';
}

function resetToWelcome(focusInput = false) {
    activePageView = 'dict';
    resetPendingSearch();
    setSearchInputValue('', { all: true });
    currentQuery = '';
    currentResults = [];
    _batchState = null;
    clearAllFilters(false, true);
    clearRegexError();
    updateSearchUrl();
    syncNavButtons();
    renderWelcomePage(true);
    if (focusInput) getActiveInput()?.focus();
}

function clearSearchInputOnly(focusInput = true) {
    clearInputUndoable(getActiveInput());
    if (getSelectedMode() !== 'batch' && hasActiveFilters()) {
        resetPendingSearch();
        setSearchInputValue('');
        searchDict(true);
        if (focusInput) getActiveInput()?.focus();
    } else {
        resetToWelcome(focusInput);
    }
}

function openSyllableTableView(updateUrl = true) {
    activePageView = 'syllable';
    $('searchHistory')?.replaceChildren();
    clearRegexError();
    syncNavButtons();
    renderSyllableTable();
    if (updateUrl) updateSearchUrl();
}

function setSearchMode(mode) {
    const radio = mode && SEARCH_MODES.has(mode)
        ? document.querySelector(`input[name="searchMode"][value="${mode}"]`)
        : null;
    if (radio) radio.checked = true;
    lastSelectedMode = getSelectedMode();
    syncSearchModeUI();
}

function applySearch(query, mode, scrollTop = false, { clearFilters = false } = {}) {
    activePageView = 'dict';
    isSampleQuery = false;
    if (clearFilters) clearAllFilters(false, true);
    setSearchMode(mode);
    setSearchInputValue(query);
    searchDict(true, { recordHistory: true });
    if (scrollTop) window.scrollTo({ top: 0, behavior: 'smooth' });
}

function syncLayoutWidth(wide) {
    document.body.classList.toggle('is-wide-view', Boolean(wide));
}

function syncSearchModeUI() {
    const searchInput = $('searchInput');
    const batchInput = $('batchInput');
    const mode = getSelectedMode();
    if (!searchInput) return;

    const isBatch = mode === 'batch';
    if (batchInput) {
        batchInput.hidden = !isBatch;
        searchInput.hidden = isBatch;
    }
    $('searchBox')?.classList.toggle('is-batch', isBatch);
    document.querySelector('.search-container')?.classList.toggle('is-batch', isBatch);

    if (dictionaryReady) {
        const def = MODE_DEFAULTS[mode] || MODE_DEFAULTS.default;
        if (!isBatch) searchInput.placeholder = def.placeholder;
        if (batchInput) batchInput.placeholder = MODE_DEFAULTS.batch.placeholder;
    }
    renderPhonologyFilterPanel();
    syncClearButton();
}

function revealInspector() {
    document.querySelector('.inspector-panel')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function updateSyllableState(patch) {
    Object.assign(syllableTableState, patch);
    renderSyllableTable();
}

function selectSyllableCell(key, { scrollInspector = false } = {}) {
    const nextKey = syllableTableState.activeCellKey === key ? null : key;
    syllableTableState.activeCellKey = nextKey;

    const resultsDiv = $('results');
    const slot = $('syllableInspectorSlot');
    if (resultsDiv && slot) {
        markActiveSyllableCell(resultsDiv);
        const { cells } = buildSyllableGrid();
        slot.innerHTML = renderSyllableInspector(nextKey ? cells.get(nextKey) : null);
    } else {
        renderSyllableTable();
    }
    if (scrollInspector && nextKey) revealInspector();
}

function renderOptionButtons(options, current, attr) {
    return options.map(({ val, label, title }) =>
        `<button type="button" class="${current === val ? 'is-active' : ''}" data-${attr}="${val}"${title ? ` title="${escapeHtml(title)}"` : ''}>${escapeHtml(label)}</button>`
    ).join('');
}

function formatBatchRubyTitle(row, chosen, rhymeGroup) {
    return [
        row.items.length > 1 ? `多音字（共${row.items.length}音）` : '點擊查看釋義',
        rhymeGroup ? `韻群 ${rhymeGroup.tag} (${rhymeGroup.label})` : '',
        chosen.a ? `諧聲域 ${chosen.a}` : '',
    ].filter(Boolean).join('-');
}

function setSlotHtml(slot, html, noAnim = false) {
    if (!slot) return;
    slot.innerHTML = html;
    if (noAnim) slot.firstElementChild?.classList.add('no-anim');
}

function updateBatchPassageDom(state) {
    const passageBody = document.querySelector('.batch-passage-body');
    if (!state || !passageBody) return false;
    const prevScrollTop = passageBody.scrollTop;
    const focusedOcc = passageBody.contains(document.activeElement)
        ? document.activeElement.closest('.ruby-char[data-occ-idx]')?.dataset.occIdx
        : null;
    passageBody.innerHTML = renderBatchPassageLines(state, state.rhymeAnalysis);
    passageBody.scrollTop = prevScrollTop;
    if (focusedOcc != null) {
        passageBody.querySelector(`.ruby-char[data-occ-idx="${focusedOcc}"]`)?.focus({ preventScroll: true });
    }
    return true;
}

function toggleBatchOcc(occIdx) {
    if (!_batchState) return;
    const nextOcc = _batchState.activeOcc === occIdx ? null : occIdx;
    _batchState.activeOcc = nextOcc;

    const slot = $('batchInspectorSlot');
    if (slot && updateBatchPassageDom(_batchState)) {
        setSlotHtml(slot, renderBatchInspector(_batchState), Boolean(slot.firstElementChild));
        if (nextOcc != null) revealInspector();
    } else {
        renderBatchResults(_batchState.text);
    }
}

function applyBatchReading(occIdx, rIdx, allChar = null) {
    if (!_batchState) return;
    if (allChar) {
        _batchState.rows.forEach(row => {
            if (row.char === allChar) _batchState.selections.set(row.occIdx, rIdx);
        });
    } else if (Number.isFinite(occIdx)) {
        _batchState.selections.set(occIdx, rIdx);
    }

    const rhymeSlot = $('batchRhymeSlot');
    const inspSlot = $('batchInspectorSlot');
    if (rhymeSlot && inspSlot && document.querySelector('.batch-passage-body')) {
        const rhymeAnalysis = analyzeBatchRhymes(_batchState);
        if (batchActiveRhymeKey && !rhymeAnalysis?.groups.some(g => g.key === batchActiveRhymeKey)) {
            batchActiveRhymeKey = null;
        }
        _batchState.rhymeAnalysis = rhymeAnalysis;
        setSlotHtml(rhymeSlot, renderBatchRhymeSummary(rhymeAnalysis), true);
        setSlotHtml(inspSlot, renderBatchInspector(_batchState), true);
        updateBatchPassageDom(_batchState);
    } else {
        const prevScrollY = window.scrollY;
        renderBatchResults(_batchState.text);
        window.scrollTo(0, prevScrollY);
    }

    if (Number.isFinite(occIdx)) {
        document.querySelector(`.batch-reading-item[data-select-occ="${occIdx}"][data-select-reading="${rIdx}"]`)?.focus({ preventScroll: true });
    }
}

function syncBatchRubyFieldInPlace() {
    document.querySelectorAll('[data-batch-ruby]').forEach(btn => {
        btn.classList.toggle('is-active', btn.dataset.batchRuby === batchRubyField);
    });
    updateBatchPassageDom(_batchState);
}

function syncBatchRhymeFilterInPlace() {
    const activeKey = batchActiveRhymeKey;
    document.querySelectorAll('.rhyme-group-row[data-rhyme-key]').forEach(row => {
        row.classList.toggle('is-focused', activeKey != null && row.dataset.rhymeKey === activeKey);
    });
    const resetBtn = document.querySelector('[data-rhyme-group-reset]');
    if (resetBtn) resetBtn.hidden = !activeKey;
    updateBatchPassageDom(_batchState);
}

function copyBatchOutput(format, btn) {
    if (!_batchState?.rows) return;
    const { rows, tokens, selections } = _batchState;
    if (format === 'tsv') {
        const lines = ['字\t拼音\t擬音\t諧聲域', ...rows.flatMap(row => {
            if (!row.items.length) return [`${row.char}\t\t\t未收錄`];
            const customIdx = selections.get(row.occIdx);
            const chosen = customIdx != null && row.items[customIdx] ? [row.items[customIdx]] : row.items;
            return chosen.map(it => `${row.char}\t${it.p || ''}\t${it.y || ''}\t${it.a || ''}`);
        })];
        copyText(lines.join('\n'), btn);
    } else if (format === 'text') {
        const field = batchRubyField;
        const annotated = tokens.map(tok => {
            if (tok.type !== 'char') return tok.raw;
            const row = rows[tok.occIdx];
            if (!row?.items.length) return `${row.char}（?）`;
            const selIdx = selections.get(row.occIdx);
            if (selIdx != null && row.items[selIdx]) {
                return `${row.char}（${row.items[selIdx][field] || '?'}）`;
            }
            const vals = Array.from(new Set(row.items.map(it => it[field] || '?')));
            return `${row.char}（${vals.join(' / ')}）`;
        }).join('');
        copyText(annotated, btn);
    }
}

function handleResultsClick(event) {
    if (!(event.target instanceof Element)) return;
    const hit = sel => event.target.closest(sel);

    const copyBtn = hit('.copy-btn');
    if (copyBtn) return copyText(copyBtn.dataset.copyText || '', copyBtn);

    const searchBtn = hit('[data-exact-search], [data-char-search]');
    if (searchBtn) {
        const isExact = 'exactSearch' in searchBtn.dataset;
        applySearch((isExact ? searchBtn.dataset.exactSearch : searchBtn.dataset.charSearch) || '', isExact ? 'exact' : 'default', true);
        return;
    }

    if (hit('[data-clear-all-filters]')) return clearAllFilters(true);
    if (hit('[data-retry-extra]')) return initDictionary();

    // Syllable Master Table interactions
    const sylVGroup = hit('[data-syl-vgroup]');
    if (sylVGroup) return updateSyllableState({ vGroup: sylVGroup.dataset.sylVgroup || 'all', activeCellKey: null });
    const sylMed = hit('[data-syl-med]');
    if (sylMed) return updateSyllableState({ medial: sylMed.dataset.sylMed || 'all', activeCellKey: null });
    const sylMode = hit('[data-syl-mode]');
    if (sylMode) return updateSyllableState({ displayMode: sylMode.dataset.sylMode === 'ipa' ? 'ipa' : 'char' });
    if (hit('[data-syl-empty]')) return updateSyllableState({ hideEmpty: !syllableTableState.hideEmpty });
    const sylCell = hit('[data-syl-cell]');
    if (sylCell) return selectSyllableCell(sylCell.dataset.sylCell, { scrollInspector: true });
    if (hit('[data-close-syl-inspector]')) return selectSyllableCell(syllableTableState.activeCellKey);

    const exportBtn = hit('.export-btn');
    if (exportBtn) return exportCard(exportBtn.closest('.result-card'));
    const batchExportBtn = hit('[data-batch-export]');
    if (batchExportBtn) return exportCard(document.querySelector('.batch-passage-card'), batchExportBtn);

    const resultViewBtn = hit('[data-result-view]');
    if (resultViewBtn) {
        const nextView = resultViewBtn.dataset.resultView === 'table' ? 'table' : 'card';
        if (nextView !== resultView) {
            resultView = nextView;
            writeStorage(VIEW_STORAGE_KEY, resultView);
            renderPaginatedResults(false, false, { animate: false });
            document.querySelector(`[data-result-view="${resultView}"]`)?.focus({ preventScroll: true });
        }
        return;
    }

    const compactExpandBtn = hit('[data-compact-expand]');
    if (compactExpandBtn) return toggleCompactDetail(compactExpandBtn.closest('[data-compact-toggle]'));
    const compactRow = hit('[data-compact-toggle]');
    if (compactRow && !hit('button, a')) return toggleCompactDetail(compactRow);

    if (!_batchState) return;

    const batchRubyBtn = hit('[data-batch-ruby]');
    if (batchRubyBtn) {
        const nextField = batchRubyBtn.dataset.batchRuby === 'p' ? 'p' : 'y';
        if (nextField !== batchRubyField) {
            batchRubyField = nextField;
            syncBatchRubyFieldInPlace();
        }
        return;
    }
    const batchRhymeBtn = hit('[data-batch-rhyme]');
    if (batchRhymeBtn) {
        const nextMode = batchRhymeBtn.dataset.batchRhyme || 'off';
        if (nextMode !== batchRhymeMode) {
            batchRhymeMode = nextMode;
            batchActiveRhymeKey = null;
            renderBatchResults(_batchState.text);
        }
        return;
    }
    if (hit('[data-batch-particles]')) {
        batchIgnoreParticles = !batchIgnoreParticles;
        batchActiveRhymeKey = null;
        return renderBatchResults(_batchState.text);
    }
    if (hit('[data-rhyme-group-reset]')) {
        batchActiveRhymeKey = null;
        return syncBatchRhymeFilterInPlace();
    }
    const rhymeGroupChip = hit('[data-rhyme-group-filter]');
    if (rhymeGroupChip) {
        const key = rhymeGroupChip.dataset.rhymeGroupFilter || null;
        batchActiveRhymeKey = batchActiveRhymeKey === key ? null : key;
        return syncBatchRhymeFilterInPlace();
    }
    const rubyChar = hit('.ruby-char[data-occ-idx]');
    if (rubyChar) return toggleBatchOcc(parseInt(rubyChar.dataset.occIdx, 10));
    if (hit('[data-close-inspector]')) return toggleBatchOcc(_batchState.activeOcc);

    const selectReadingEl = hit('[data-select-reading]');
    if (selectReadingEl) {
        return applyBatchReading(
            parseInt(selectReadingEl.dataset.selectOcc, 10),
            parseInt(selectReadingEl.dataset.selectReading, 10) || 0,
            selectReadingEl.dataset.selectAllChar || null
        );
    }

    const batchCopyBtn = hit('[data-batch-copy]');
    if (batchCopyBtn) copyBatchOutput(batchCopyBtn.dataset.batchCopy, batchCopyBtn);
}

function toggleCompactDetail(rowEl) {
    if (!rowEl) return;
    const idx = rowEl.dataset.compactToggle;
    const detailRow = rowEl.parentElement?.querySelector(`[data-compact-detail="${idx}"]`);
    if (!detailRow) return;
    const expanding = detailRow.hidden;
    detailRow.hidden = !expanding;
    rowEl.classList.toggle('is-expanded', expanding);
    const btn = rowEl.querySelector('.compact-expand-btn');
    if (btn) btn.textContent = expanding ? '收起 ▴' : '展開 ▾';
}

function updateDataUpdatedAt(timestamps) {
    const element = $('dataUpdatedAt');
    if (!element) return;

    const latest = timestamps.filter(Number.isFinite).reduce((a, b) => Math.max(a, b), 0);
    element.textContent = latest
        ? `資料最後更新：${new Intl.DateTimeFormat(undefined, {
            year: 'numeric', month: 'long', day: 'numeric', hour: 'numeric', minute: 'numeric'
        }).format(new Date(latest))}`
        : '資料最後更新：無法取得';
}

function renderWelcomePage(withHistory = false) {
    const resultsDiv = $('results');
    const template = $('welcomeTemplate');
    if (!resultsDiv || !template) return;

    syncLayoutWidth(false);
    resultsDiv.replaceChildren(template.content.cloneNode(true));
    if (withHistory) renderSearchHistory();
}

async function initDictionary() {
    if (dictionaryLoading) return;
    dictionaryLoading = true;
    extraLoadFailed = false;
    const input  = $('searchInput');
    const btn    = $('searchBtn');
    const status = $('extraStatus');
    let source;
    let baseUpdatedAt = null;
    const onBaseProgress = (loaded, total) => {
        input.placeholder = `下載基礎字庫… ${formatProgress(loaded, total)}`;
        setLoadProgress(total ? Math.round((loaded / total) * 100) : null);
    };

    try {
        if (!dictionaryReady) {
            btn.dataset.action = 'loading';
            btn.disabled = false;
            btn.textContent = pendingUserSearch ? '待查詢…' : '加載中…';
            input.placeholder = '讀取本地字庫…';
            setLoadProgress(null);
        }
        source = await getDictionarySource();
        if (!source.fromCache) prefetchGzResponse('extra.json.gz', source);

        if (!dictionaryReady) {
            input.placeholder = source.fromCache ? '讀取本地基礎字庫…' : '下載基礎字庫…';
            let baseResult;
            try {
                baseResult = await loadGzJson('base.json.gz', source, onBaseProgress);
                if (!Array.isArray(baseResult.data) || !baseResult.data.length) throw new Error('基礎字庫無效');
            } catch (cacheErr) {
                if (!source.fromCache) throw cacheErr;
                console.warn('本地基礎字庫無效，重新下載:', cacheErr);
                source = createDictionarySource(await fetchDictionaryVersion());
                prefetchGzResponse('extra.json.gz', source);
                input.placeholder = '重新下載基礎字庫…';
                baseResult = await loadGzJson('base.json.gz', source, onBaseProgress);
                if (!Array.isArray(baseResult.data) || !baseResult.data.length) throw new Error('基礎字庫無效');
            }
            baseUpdatedAt = baseResult.updatedAt;
            updateDataUpdatedAt([baseUpdatedAt]);
            dictData = baseResult.data;
            buildBaseIndexes();
            dictionaryReady = true;
            setLoadProgress(false);
            btn.disabled = false;
            btn.dataset.action = 'search';
            btn.textContent = '查詢';
            syncSearchModeUI();

            const userTyped = getSearchInputValue().trim();
            if (pendingUserSearch) {
                pendingUserSearch = false;
                searchDict(true, { recordHistory: true });
            } else if (!userTyped) {
                loadFromUrl();
            }
        }
    } catch (error) {
        console.error('基礎字典加載錯誤:', error);
        setLoadProgress(false);
        updateDataUpdatedAt([]);
        input.placeholder = '加載字典失敗，請檢查網絡';
        btn.textContent = '重試';
        btn.dataset.action = 'retry';
        btn.disabled = false;
        dictionaryLoading = false;
        return;
    }

    const scheduleHideExtraStatus = delay => {
        if (extraStatusTimer) clearTimeout(extraStatusTimer);
        extraStatusTimer = setTimeout(() => {
            status.hidden = true;
            extraStatusTimer = null;
        }, delay);
    };
    const setStatus = (text, isError = false) => {
        status.textContent = text;
        status.classList.toggle('is-error', isError);
    };
    const onExtraProgress = (loaded, total) => setStatus(`下載釋義與注釋… ${formatProgress(loaded, total)}`);
    const extraOpts = { inWorker: true, onDecodeStart: () => setStatus('正在解析釋義與注釋…') };

    try {
        if (extraStatusTimer) { clearTimeout(extraStatusTimer); extraStatusTimer = null; }
        status.hidden = false;
        setStatus(source.fromCache ? '讀取本地釋義與注釋…' : '下載釋義與注釋…');
        let extraResult;
        try {
            extraResult = await loadGzJson('extra.json.gz', source, onExtraProgress, extraOpts);
            validateDictionaryPair(dictData, extraResult.data);
        } catch (cacheErr) {
            if (!source.fromCache) throw cacheErr;
            console.warn('本地擴展字庫無效，重新下載:', cacheErr);
            source.responses.delete('extra.json.gz');
            source.fromCache = false;
            setStatus('重新下載釋義與注釋…');
            extraResult = await loadGzJson('extra.json.gz', source, onExtraProgress, extraOpts);
            validateDictionaryPair(dictData, extraResult.data);
        }

        const { data: extraData, updatedAt: extraUpdatedAt } = extraResult;
        updateDataUpdatedAt([baseUpdatedAt, extraUpdatedAt]);

        extraData.forEach((ext, i) => { Object.assign(dictData[i], ext); });
        exactIndexes.m.clear();
        dictData.forEach(item => addToIndex(exactIndexes.m, item.m, item));
        extraLoaded = true;
        extraLoadFailed = false;

        setStatus('擴展數據加載完成！');
        if (activePageView === 'syllable') renderSyllableTable();
        else if (currentMode === 'batch' && _batchState) renderBatchResults(_batchState.text);
        else if ((currentQuery || hasActiveFilters()) &&
                 getSearchInputValue().trim() === currentQuery &&
                 getSelectedMode() === currentMode) {
            searchDict(false, { animate: false, keepPage: true });
        }

        if (source.fromCache) {
            scheduleDictionaryCacheRefresh(source);
        } else if (!await saveDictionarySource(source, dictData, extraData)) {
            setStatus('字庫已載入，但無法保存至本地；下次開啟可能需要重新下載', true);
            scheduleHideExtraStatus(4500);
            dictionaryLoading = false;
            return;
        }
        requestDictionaryPersistence();
        scheduleHideExtraStatus(source.fromCache ? 800 : 1400);
    } catch (error) {
        console.error('擴充字典加載錯誤:', error);
        extraLoadFailed = true;
        if (baseUpdatedAt) updateDataUpdatedAt([baseUpdatedAt]);
        setStatus('釋義加載失敗，目前僅提供基礎查詢', true);
        if (currentMode === 'meaning' && currentQuery) searchDict(false);
        scheduleHideExtraStatus(4500);
    }

    dictionaryLoading = false;
}

function loadFromUrl() {
    const params = new URLSearchParams(window.location.search);
    const q = params.get('q') || '';
    const view = params.get('view');
    isSampleQuery = false;
    currentSort = 'default';
    clearAllFilters(false, true);
    setSearchMode(params.get('mode') || 'default');

    if (view === 'syllable') {
        if (q) setSearchInputValue(q);
        openSyllableTableView(false);
        return;
    }

    activePageView = 'dict';
    if (q) {
        setSearchInputValue(q);
        searchDict(false);
    } else {
        setSearchInputValue('', { all: true });
        currentQuery = '';
        currentResults = [];
        _batchState = null;
        syncNavButtons();
        renderWelcomePage(true);
    }
}

function safeRegex(str, flags = '') {
    if (str.length > REGEX_MAX_LEN) return { ok: false, msg: `正則表達式過長（${str.length}/${REGEX_MAX_LEN}）` };
    if (REDOS_PATTERN.test(str)) return { ok: false, msg: '正則表達式含有可能造成卡頓的模式，已拒絕執行' };
    try {
        const safeFlags = Array.from(new Set(flags.replace(/g/g, ''))).join('');
        return { ok: true, regex: new RegExp(str, safeFlags) };
    } catch (e) {
        return { ok: false, msg: `正則語法錯誤：${e.message}` };
    }
}

function replaceSegments(text, regex, onMatch, onPlain = escapeHtml) {
    regex.lastIndex = 0;
    const str = String(text);
    let html = '';
    let lastIndex = 0;
    for (const match of str.matchAll(regex)) {
        html += onPlain(str.slice(lastIndex, match.index));
        html += onMatch(match);
        lastIndex = match.index + match[0].length;
    }
    return html + onPlain(str.slice(lastIndex));
}

function parseLinks(text, formatText = escapeHtml) {
    if (!text) return text;
    return replaceSegments(text, URL_RE, ([url]) => {
        if (url.length < 7) return formatText(url);
        const cleanUrl = url.replace(/[.,?!)\]]+$/, '');
        const href = cleanUrl.startsWith('http') ? cleanUrl : `https://${cleanUrl}`;
        return `<a href="${escapeHtml(href)}" target="_blank" rel="noopener" class="annotation-link">${escapeHtml(cleanUrl)}</a>${formatText(url.slice(cleanUrl.length))}`;
    }, formatText);
}

function renderAnnotation(text) {
    const lines = String(text).split(/\r?\n|\r/).filter(line => line.trim());
    if (!lines.length) return '';
    return `<ul class="annotation-list">${lines.map(line =>
        `<li>${parseLinks(line, formatRichText)}</li>`
    ).join('')}</ul>`;
}

function parseMeaningTerms(query) {
    if (!query) return [];
    return Array.from(new Set(String(query).trim().split(/\s+/).filter(Boolean)));
}

function searchMeaningItems(terms) {
    if (!terms.length) return [];
    return dictData.filter(item => {
        const senses = item.d?.[1] || [];
        const note = item.n || '';
        return terms.every(t => senses.some(m => m.includes(t)) || note.includes(t));
    });
}

function getHighlightMeaningRegex(query) {
    if (query === cachedHighlightQuery) return cachedHighlightRe;
    cachedHighlightQuery = query;
    const terms = parseMeaningTerms(query).sort((a, b) => b.length - a.length);
    cachedHighlightRe = terms.length
        ? new RegExp(terms.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'g')
        : null;
    return cachedHighlightRe;
}

function highlightMeaningSearchTerm(text) {
    if (currentMode !== 'meaning' || !currentQuery) return escapeHtml(text);
    const re = getHighlightMeaningRegex(currentQuery);
    return re ? replaceSegments(text, re, ([hit]) => `<mark class="meaning-search-hit">${escapeHtml(hit)}</mark>`) : escapeHtml(text);
}

function formatRichText(text, { highlight = true, linkBraces = true } = {}) {
    if (!text) return '';
    const renderSeg = highlight ? highlightMeaningSearchTerm : escapeHtml;
    return replaceSegments(text, RICH_TOKEN_RE, ([token]) => {
        if (token.startsWith('【')) return `<span class="gloss-tag">${renderSeg(token)}</span>`;
        const inner = token.slice(1, -1).trim();
        if (linkBraces && exactIndexes.z.has(inner)) {
            const safeInner = escapeHtml(inner);
            return `<button type="button" class="brace-link" data-char-search="${safeInner}" title="點擊查詢“${safeInner}”">${renderSeg(token)}</button>`;
        }
        return `<span class="brace-ref">${renderSeg(token)}</span>`;
    }, renderSeg);
}

function normalizePageSize(value) {
    const parsed = parseInt(value, 10);
    return PAGE_SIZE_OPTIONS.includes(parsed) ? parsed : DEFAULT_PAGE_SIZE;
}

function readSearchHistory() {
    try { return JSON.parse(readStorage(HISTORY_STORAGE_KEY, '[]')); } catch (_e) { return []; }
}

function updateSearchHistory(mutator, rerender = false) {
    writeStorage(HISTORY_STORAGE_KEY, JSON.stringify(mutator(readSearchHistory())));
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
            <button class="btn-outline is-danger history-clear-btn" type="button">清空歷史</button>
        </div>
        <ul class="search-history-list">${history.map(h => {
            const safeQ = escapeHtml(h.query);
            const modeLabel = MODE_LABELS[h.mode] || h.mode;
            return `<li class="history-item" tabindex="0" data-query="${safeQ}" data-mode="${escapeHtml(h.mode)}">
                <span class="history-item-query" title="${safeQ}">${safeQ}</span>
                ${h.mode !== 'default' ? `<span class="history-item-mode">${escapeHtml(modeLabel)}</span>` : ''}
                <button class="history-item-delete" type="button" title="刪除">&times;</button>
            </li>`;
        }).join('')}</ul>`;
}

function sortResults(results, sortKey) {
    const field = SORT_OPTIONS.find(o => o.value === sortKey)?.field;
    if (!field || !results.length) return results;
    if (cachedSortedSource === results && cachedSortedKey === sortKey && cachedSortedList) {
        return cachedSortedList;
    }
    const sorted = [...results].sort((a, b) => zhCollator.compare(a[field] || '', b[field] || ''));
    cachedSortedSource = results;
    cachedSortedKey = sortKey;
    cachedSortedList = sorted;
    return sorted;
}

function sliceAroundHit(text, terms, leadContext = 14) {
    const list = Array.isArray(terms) ? terms : (terms ? [terms] : []);
    if (!list.length) return text;
    let firstIdx = -1;
    for (const t of list) {
        const idx = text.indexOf(t);
        if (idx !== -1 && (firstIdx === -1 || idx < firstIdx)) firstIdx = idx;
    }
    if (firstIdx <= leadContext + 4) return text;
    return `…${text.slice(Math.max(0, firstIdx - leadContext))}`;
}

function pickBestTermMatch(texts, terms) {
    let bestIdx = -1;
    let bestScore = 0;
    texts.forEach((text, idx) => {
        const s = String(text);
        const score = terms.reduce((n, t) => n + (s.includes(t) ? 1 : 0), 0);
        if (score > bestScore) {
            bestScore = score;
            bestIdx = idx;
        }
    });
    return bestIdx;
}

function buildCompactSummary(item) {
    const senses = item.d?.[1] || [];
    const inlineOpts = { linkBraces: false };
    if (currentMode === 'meaning' && currentQuery) {
        const terms = parseMeaningTerms(currentQuery);
        const bestSenseIdx = pickBestTermMatch(senses, terms);
        if (bestSenseIdx !== -1) {
            const clean = cleanSpaces(senses[bestSenseIdx]);
            const prefix = senses.length > 1 ? `<span class="compact-sense-tag">${bestSenseIdx + 1}.</span>` : '';
            return {
                title: senses.length > 1 ? `(${bestSenseIdx + 1}) ${clean}` : clean,
                html: `${prefix}${formatRichText(sliceAroundHit(clean, terms), inlineOpts)}`,
            };
        }
        if (item.n) {
            const lines = String(item.n).split(/\r?\n|\r/).map(l => l.trim()).filter(Boolean);
            const bestLineIdx = pickBestTermMatch(lines, terms);
            if (bestLineIdx !== -1) {
                const clean = cleanSpaces(lines[bestLineIdx]);
                return {
                    title: `[注釋] ${clean}`,
                    html: `<span class="compact-note-tag">[注]</span>${formatRichText(sliceAroundHit(clean, terms), inlineOpts)}`,
                };
            }
        }
    }

    const fallback = senses[0]
        ? cleanSpaces(senses[0])
        : (item.n ? cleanSpaces(item.n) : '暫無釋義');
    return { title: fallback, html: formatRichText(fallback, inlineOpts) };
}

function updateSearchUrl({ replace = false } = {}) {
    const url = new URL(window.location);
    const isSyllable = activePageView === 'syllable';
    const q = (!isSyllable && currentQuery && !(currentMode === 'batch' && currentQuery.length > 300))
        ? currentQuery
        : null;
    const params = {
        view: isSyllable ? 'syllable' : null,
        q,
        mode: (q && currentMode !== 'default') ? currentMode : null,
    };

    for (const [k, v] of Object.entries(params)) {
        if (v == null) url.searchParams.delete(k);
        else url.searchParams.set(k, v);
    }
    if (window.location.search !== url.search) {
        window.history[replace ? 'replaceState' : 'pushState']({}, '', url);
    }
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
    if (current) btn.classList.add('is-active');
    btn.addEventListener('click', () => {
        if (!disabled && !current) goToPage(page);
    });
    return btn;
}

function createSelectControl(className, labelText, options, selectedValue, onChange) {
    const label = document.createElement('label');
    label.className = className;
    label.textContent = labelText;
    const select = document.createElement('select');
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
            viewSwitch.innerHTML = renderOptionButtons([
                { val: 'card', label: '卡片' },
                { val: 'table', label: '列表' },
            ], resultView, 'result-view');
            controls.appendChild(viewSwitch);
        }
        controls.appendChild(createSelectControl(
            'pagination-size', '每頁',
            PAGE_SIZE_OPTIONS.map(size => ({ value: size, label: `${size}條` })),
            pageSize, changePageSize
        ));
        controls.appendChild(createSelectControl(
            'sort-select', '排序',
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

function renderItemSectionsHtml(item) {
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
        <div class="section">
            <div class="section-header"><span class="section-label">釋義</span>${meaningNote}</div>
            ${meaningsHtml}
        </div>
        ${annotationHtml ? `
        <div class="section-divider"></div>
        <div class="section">
            <div class="section-header"><span class="section-label">注釋</span></div>
            <div class="text-block">${annotationHtml}</div>
        </div>` : ''}`;
}

function getItemUrls(z) {
    const enc = z ? encodeURIComponent(z) : '';
    return {
        ziUrl: `https://zi.tools/zi/${enc}`,
        rhymeUrl: `https://suzukish.sakura.ne.jp/search/xianqin/index.php?yunzi=${enc}`,
    };
}

function renderResultCard(item, idx, animate = true) {
    const card = document.createElement('div');
    card.className = 'result-card';
    card.lang = document.documentElement.lang;
    if (animate) card.style.animationDelay = `${Math.min(idx, 10) * 0.06}s`;
    else card.classList.add('no-anim');
    card.dataset.char = item.z || '';
    card.dataset.phonetic = item.y || '';
    const safeZ = escapeHtml(item.z) || '？';
    const safeA = escapeHtml(item.a);
    const safeY = escapeHtml(item.y) || '—';
    const safeP = escapeHtml(item.p) || '—';
    const safeM = escapeHtml(item.m);
    const { ziUrl, rhymeUrl } = getItemUrls(item.z);

    let tags = '';
    if (item.a) tags += `<button class="tag xiesheng-tag" type="button" data-exact-search="${safeA}" title="點擊查找同諧聲域字">諧聲域: ${safeA}</button>`;
    if (item.s === 1) tags += `<a class="tag rhyme-tag" href="${rhymeUrl}" target="_blank" rel="noopener noreferrer" title="在先秦兩漢韻部資料庫查閱詩經韻">見詩經韻</a>`;
    if (item.q === 1) tags += `<a class="tag rhyme-tag" href="${rhymeUrl}" target="_blank" rel="noopener noreferrer" title="在先秦兩漢韻部資料庫查閱戰國韻">見戰國韻</a>`;

    card.innerHTML = `
        <div class="char-banner">
            <div class="char-glyph-wrap">
                <div class="char-glyph">${safeZ}</div>
                ${item.z ? `<a class="zi-link" href="${ziUrl}" target="_blank" rel="noopener" title="在字統網查閱字源">字統↗</a>` : ''}
            </div>
            <div class="char-phonetics">
                <div class="phonetic-row">
                    <span class="phonetic-label">擬音</span>
                    <span class="phonetic-value">${safeY}</span>
                    ${item.y ? `<button class="copy-btn" type="button" data-copy-text="${safeY}" title="複製擬音">複製</button>` : ''}
                </div>
                <div class="phonetic-row">
                    <span class="phonetic-label">拼音</span>
                    <span class="pinyin-value">${safeP}</span>
                    ${item.p ? `<button class="copy-btn" type="button" data-copy-text="${safeP}" title="複製拼音">複製</button>` : ''}
                </div>
                ${item.m ? `
                <div class="phonetic-row">
                    <span class="phonetic-label">聲首</span>
                    <button class="initial-value initial-search" type="button" data-exact-search="${safeM}" title="點擊查找同聲首字">${safeM}</button>
                </div>` : ''}
                ${tags ? `<div class="char-tags">${tags}</div>` : ''}
            </div>
            <button class="export-btn" type="button" title="導出爲圖片">📷 導出</button>
        </div>
        <div class="card-body">${renderItemSectionsHtml(item)}</div>`;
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
        const { ziUrl, rhymeUrl } = getItemUrls(item.z);
        const rhymes = [item.s === 1 ? '詩' : '', item.q === 1 ? '戰' : ''].filter(Boolean).join('·') || '—';
        const summary = buildCompactSummary(item);

        return `
            <tr class="compact-row" data-compact-toggle="${idx}">
                <td class="compact-char">${safeZ}</td>
                <td class="compact-phonetic">${safeY}</td>
                <td class="compact-pinyin">${safeP}</td>
                <td>${item.m ? `<button type="button" class="compact-link-btn" data-exact-search="${safeM}" title="查詢同聲首字">${safeM}</button>` : '—'}</td>
                <td>${item.a ? `<button type="button" class="compact-link-btn compact-domain" data-exact-search="${safeA}" title="查詢同諧聲域字">${safeA}</button>` : '—'}</td>
                <td class="compact-rhyme">${rhymes}</td>
                <td class="compact-summary" title="${escapeHtml(summary.title)}">${summary.html}</td>
                <td class="compact-expand-cell"><button type="button" class="compact-expand-btn" data-compact-expand="${idx}">展開 ▾</button></td>
            </tr>
            <tr class="compact-detail-row" data-compact-detail="${idx}" hidden>
                <td colspan="8">
                    <div class="compact-detail-inner">
                        <div class="compact-detail-links">
                            ${item.z ? `<a href="${ziUrl}" target="_blank" rel="noopener">字統網字源↗</a>` : ''}
                            ${item.s === 1 ? `<a href="${rhymeUrl}" target="_blank" rel="noopener noreferrer">見詩經韻↗</a>` : ''}
                            ${item.q === 1 ? `<a href="${rhymeUrl}" target="_blank" rel="noopener noreferrer">見戰國韻↗</a>` : ''}
                        </div>
                        ${renderItemSectionsHtml(item)}
                    </div>
                </td>
            </tr>`;
    }).join('');

    wrap.innerHTML = `
        <table class="compact-table">
            <thead>
                <tr><th>字</th><th>擬音</th><th>拼音</th><th>聲首</th><th>諧聲域</th><th>韻例</th><th>釋義摘要</th><th></th></tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
        </table>`;
    return wrap;
}

function renderPaginatedResults(updateUrl = true, shouldScroll = false, { replaceUrl = false, animate = true } = {}) {
    const resultsDiv = $('results');
    resultsDiv.replaceChildren();
    if (!currentQuery && !hasActiveFilters()) return;

    if (!currentResults.length) {
        syncLayoutWidth(false);
        const filterHint = hasActiveFilters()
            ? `<br><button type="button" class="btn-outline is-danger no-result-reset-btn" data-clear-all-filters="true">清除音韻篩選條件 (${getActiveFilterCount()})</button>`
            : '';
        const queryTitle = currentQuery ? `未找到“${escapeHtml(currentQuery)}”的相關條目` : '未找到符合當前音韻篩選條件的條目';
        resultsDiv.innerHTML = `<div class="no-result">${queryTitle}<br><span>可嘗試調整關鍵字、切換搜索模式或放寬音韻篩選條件</span>${filterHint}</div>`;
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
        return;
    }

    const sortedResults = sortResults(currentResults, currentSort);
    const totalPages = Math.max(1, Math.ceil(sortedResults.length / pageSize));
    currentPage = Math.min(Math.max(1, currentPage), totalPages);
    const startIndex = (currentPage - 1) * pageSize;
    const displayResults = sortedResults.slice(startIndex, startIndex + pageSize);
    const isTableView = resultView === 'table' && displayResults.length > 1;
    syncLayoutWidth(isTableView);

    resultsDiv.appendChild(createPaginationBar(sortedResults.length, 'top'));

    if (isTableView) {
        resultsDiv.appendChild(renderCompactTable(displayResults));
    } else {
        const fragment = document.createDocumentFragment();
        displayResults.forEach((item, idx) => fragment.appendChild(renderResultCard(item, idx, animate)));
        resultsDiv.appendChild(fragment);
    }

    if (sortedResults.length > pageSize) {
        resultsDiv.appendChild(createPaginationBar(sortedResults.length, 'bottom', false));
    }

    if (updateUrl) updateSearchUrl({ replace: replaceUrl });
    if (shouldScroll) {
        document.querySelector('.search-container')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function goToPage(page) {
    const totalPages = Math.max(1, Math.ceil(currentResults.length / pageSize));
    const nextPage = Math.min(Math.max(1, parseInt(page, 10) || 1), totalPages);
    if (nextPage === currentPage) return;
    currentPage = nextPage;
    renderPaginatedResults(false, true, { animate: false });
    document.querySelector('.pagination-bar.top button.is-active')?.focus({ preventScroll: true });
}

function changePageSize(value) {
    pageSize = normalizePageSize(value);
    writeStorage(PAGE_SIZE_STORAGE_KEY, String(pageSize));
    currentPage = 1;
    renderPaginatedResults(false, true, { animate: false });
}

function changeSort(value) {
    if (currentSort === value) return;
    currentSort = value;
    currentPage = 1;
    renderPaginatedResults(false, false, { animate: false });
}

function finishSearchResults(results, { query, mode, updateUrl, replaceUrl, recordHistory, animate }) {
    currentResults = results;
    if (recordHistory && query && results.length && !isSampleQuery) {
        updateSearchHistory(history => [
            { query, mode },
            ...history.filter(h => !(h.query === query && h.mode === mode)),
        ].slice(0, HISTORY_MAX));
    }
    renderPaginatedResults(updateUrl, false, { replaceUrl, animate });
}

function searchDict(updateUrl = true, { replaceUrl = false, recordHistory = false, animate = true, keepPage = false } = {}) {
    activePageView = 'dict';
    const mode = getSelectedMode();
    const query = getSearchInputValue().trim();
    syncClearButton();
    const resultsDiv = $('results');
    const regexErrorDiv = $('regexError');

    currentQuery = query;
    currentMode = mode;
    currentResults = [];
    if (!keepPage) currentPage = 1;
    syncNavButtons();

    resultsDiv.replaceChildren();
    clearRegexError();

    const hasFilter = hasActiveFilters();
    if (!query && (!hasFilter || mode === 'batch')) {
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
        renderWelcomePage(true);
        return;
    }

    $('searchHistory')?.replaceChildren();

    if (mode === 'batch') {
        renderBatchResults(query);
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
        return;
    }

    _batchState = null;
    const finishOpts = { query, mode, updateUrl, replaceUrl, recordHistory, animate };
    let results = [];
    if (!query && hasFilter) {
        results = dictData.filter(itemMatchesPhonologyFilters);
    } else if (mode === 'meaning') {
        if (!extraLoaded) {
            syncLayoutWidth(false);
            resultsDiv.innerHTML = extraLoadFailed
                ? `<div class="no-result">釋義數據加載失敗，暫無法使用釋義反查<br><span>請檢查網絡連線後重試</span><br><button type="button" class="btn-outline is-danger no-result-reset-btn" data-retry-extra="true">重新加載釋義數據</button></div>`
                : `<div class="no-result">正在加載釋義與注釋索引，請稍候…<br><span>加載完成後將自動顯示“${escapeHtml(query)}”的反查結果</span></div>`;
            if (updateUrl) updateSearchUrl({ replace: replaceUrl });
            return;
        }
        results = searchMeaningItems(parseMeaningTerms(query));
        if (hasFilter) results = results.filter(itemMatchesPhonologyFilters);
    } else {
        const isRegexMode = mode === 'regex' || (query.startsWith('/') && query.endsWith('/') && query.length > 2);
        const isExactMode = mode === 'exact' || (query.startsWith('"') && query.endsWith('"') && query.length > 2);

        if (isRegexMode) {
            const match = query.match(/^\/(.+)\/([gimsuy]*)$/);
            const result = safeRegex(match ? match[1] : query, match ? match[2] : '');
            if (!result.ok) {
                regexErrorDiv.textContent = result.msg;
                regexErrorDiv.hidden = false;
                syncLayoutWidth(false);
                if (updateUrl) updateSearchUrl({ replace: true });
                return;
            }
            const testVal = v => { if (!v) return false; result.regex.lastIndex = 0; return result.regex.test(v); };
            results = dictData.filter(item => testVal(item.z) || testVal(item.y) || testVal(item.p) || testVal(item.a));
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
                const isHan = CJK_RE.test(val);
                const valUpper = val.toUpperCase();
                const valLower = val.toLowerCase();
                BASE_INDEX_KEYS.forEach(k => appendUnique(results, seen, exactIndexes[k].get(val)));
                if (valUpper !== val) appendUnique(results, seen, exactIndexes.a.get(valUpper));

                if (!isHan && /^[A-Z0-9]+$/.test(valUpper)) {
                    for (const [domain, items] of exactIndexes.a) {
                        if (domain.includes(valUpper)) appendUnique(results, seen, items);
                    }
                }
                if (!isHan) {
                    dictData.forEach(item => {
                        if (!seen.has(item) && item._lcYP?.includes(valLower)) {
                            seen.add(item);
                            results.push(item);
                        }
                    });
                }
            });
        }
        if (hasFilter) results = results.filter(itemMatchesPhonologyFilters);
    }

    finishSearchResults(results, finishOpts);
}

function buildSyllableGrid() {
    if (syllableGridCache) return syllableGridCache;
    const cells = new Map();
    const seenSyl = new Set();

    dictData.forEach(item => {
        const ph = item._ph;
        if (!ph || ph.initial === 'L') return;
        const key = `${ph.tableRow}|${ph.medKey}|${ph.initial}`;
        let cell = cells.get(key);
        if (!cell) {
            cell = {
                key, tableRow: ph.tableRow, medKey: ph.medKey, initial: ph.initial,
                items: [], byTone: { 平: [], 上: [], 去: [], 入: [] }, syllables: new Map(),
                sylByTone: { 平: [], 上: [], 去: [], 入: [] },
            };
            cells.set(key, cell);
        }
        cell.items.push(item);
        cell.byTone[ph.tone]?.push(item);
        let sylGroup = cell.syllables.get(item.y);
        if (!sylGroup) {
            sylGroup = { y: item.y, p: item.p || '', tone: ph.tone, items: [] };
            cell.syllables.set(item.y, sylGroup);
            cell.sylByTone[ph.tone]?.push(sylGroup);
        }
        sylGroup.items.push(item);
        seenSyl.add(item.y);
    });

    // htmlCache：按篩選狀態緩存整表 HTML，來回切換時免去重新拼接。
    return (syllableGridCache = { cells, totalSyllables: seenSyl.size, htmlCache: new Map(), gen: String(++syllableGridGen) });
}

function renderSyllableInspector(cell) {
    if (!cell) return '';
    const rowDef = SYLLABLE_RHYME_ROWS.find(r => r.key === cell.tableRow);
    const medDef = MEDIAL_DEFS.find(m => m.key === cell.medKey);
    const sylGroups = Array.from(cell.syllables.values());

    const groupsHtml = sylGroups.map(sg => {
        const toneCls = TONE_CLASSES[sg.tone] || 'tone-ping';
        const charsHtml = sg.items.map(it => {
            const safeZ = escapeHtml(it.z);
            const firstMeaning = clipText(cleanSpaces(it.d?.[1]?.[0] || it.n), 58);
            return `<button type="button" class="syl-insp-char-card" data-char-search="${safeZ}" title="查閱“${safeZ}”完整條目">
                <span class="syl-insp-char ${toneCls}">${safeZ}</span>
                <span class="syl-insp-meta">
                    ${it.a ? `<span class="syl-insp-domain">${escapeHtml(it.a)}</span>` : ''}
                    ${firstMeaning ? `<span class="syl-insp-meaning">${escapeHtml(firstMeaning)}</span>` : ''}
                </span>
            </button>`;
        }).join('');
        return `
            <div class="syl-insp-group">
                <div class="syl-insp-group-header">
                    <span class="syl-insp-tone-badge ${toneCls}">${escapeHtml(sg.tone)}聲</span>
                    <span class="insp-phonetic">${escapeHtml(sg.y)}</span>
                    <span class="insp-pinyin">${escapeHtml(sg.p)}</span>
                    <span class="syl-insp-count">共${sg.items.length}字</span>
                    <button type="button" class="btn-outline syl-insp-lookup-btn" data-exact-search="${escapeHtml(sg.y)}">在字典查看此小韻↗</button>
                </div>
                <div class="syl-insp-chars">${charsHtml}</div>
            </div>`;
    }).join('');

    return `
        <div class="inspector-panel">
            <div class="panel-header">
                <div class="inspector-title">
                    <span class="panel-badge">音節格詳情</span>
                    <strong>聲母${escapeHtml(cell.initial)} - 介音${escapeHtml(medDef?.short || '∅')} - 韻基 ${escapeHtml(rowDef?.label || cell.tableRow)}</strong>
                    <span class="inspector-sub">（共${sylGroups.length}小韻，${cell.items.length}條字音）</span>
                </div>
                <button type="button" class="btn-outline" data-close-syl-inspector="true">關閉</button>
            </div>
            <div class="syllable-inspector-body">${groupsHtml}</div>
        </div>`;
}

function syllableGridStateKey() {
    const { vGroup, medial, displayMode, hideEmpty } = syllableTableState;
    return `${vGroup}|${medial}|${displayMode}|${hideEmpty ? 1 : 0}`;
}

function buildSyllableGridHtml(cells) {
    const { vGroup, medial, displayMode, search, hideEmpty } = syllableTableState;
    const q = search.trim().toLowerCase();

    const filteredRows = SYLLABLE_RHYME_ROWS.filter(r => vGroup === 'all' || r.vGroup === vGroup);
    const filteredMeds = MEDIAL_DEFS.filter(m => medial === 'all' || m.key === medial);
    const itemMatchesQ = it => it.z?.toLowerCase().includes(q) || it.y?.toLowerCase().includes(q) || it.p?.toLowerCase().includes(q);
    const matchCache = new Map();
    const cellMatchesSearch = cell => {
        if (!q) return true;
        let hit = matchCache.get(cell);
        if (hit === undefined) {
            hit = cell.items.some(it => itemMatchesQ(it) || it.a?.toLowerCase().includes(q));
            matchCache.set(cell, hit);
        }
        return hit;
    };

    const activeSubRows = [];
    const activeInitialSet = new Set();
    filteredRows.forEach(r => {
        const medRows = filteredMeds.filter(m => {
            let hasAny = false;
            CANONICAL_INITIALS.forEach(init => {
                const cell = cells.get(`${r.key}|${m.key}|${init}`);
                if (cell && cellMatchesSearch(cell)) {
                    hasAny = true;
                    activeInitialSet.add(init);
                }
            });
            return hasAny || !hideEmpty;
        });
        if (medRows.length) activeSubRows.push({ rowDef: r, medRows });
    });

    const visibleGroups = INITIAL_GROUP_DEFS.map(g => ({
        ...g,
        visibleInitials: g.initials.filter(init => init !== 'L' && (!hideEmpty || activeInitialSet.has(init))),
    })).filter(g => g.visibleInitials.length > 0);
    const visibleInitials = visibleGroups.flatMap(g => g.visibleInitials);

    const renderCellInner = cell => TONE_LIST.map(([tone, cls]) => {
        if (displayMode === 'ipa') {
            const groups = cell.sylByTone[tone];
            if (!groups.length) return '';
            return `<div class="syl-tone-line">${groups.map(sg =>
                `<span class="syl-ipa-pill ${cls}">${escapeHtml(sg.y)}<small>(${sg.items.length})</small></span>`
            ).join('')}</div>`;
        }
        const list = cell.byTone[tone];
        if (!list.length) return '';
        const chars = list.map(it => {
            const ch = escapeHtml(it.z);
            return (q && itemMatchesQ(it)) ? `<mark class="syl-hit">${ch}</mark>` : ch;
        }).join('');
        return `<div class="syl-tone-span ${cls}" title="${tone}聲（${escapeHtml(list[0]?.y || '')}）">${chars}</div>`;
    }).join('');

    let tbodyHtml = '';
    activeSubRows.forEach(({ rowDef, medRows }) => {
        medRows.forEach((medDef, mIdx) => {
            const leadCell = mIdx === 0
                ? `<th scope="rowgroup" class="syl-row-rime" rowspan="${medRows.length}">
                    <div class="syl-rime-main">${escapeHtml(rowDef.label)}</div>
                    <div class="syl-rime-note">${escapeHtml(rowDef.enterNote)}</div>
                   </th>`
                : '';
            const medCell = `<th scope="row" class="syl-row-med">${escapeHtml(medDef.short)}</th>`;

            // 單元格本身即可點擊（不再內嵌 button），可減少約兩千個節點，加快解析與排版。
            const dataCells = visibleInitials.map(init => {
                const cellKey = `${rowDef.key}|${medDef.key}|${init}`;
                const cell = cells.get(cellKey);
                if (!cell || !cellMatchesSearch(cell)) return '<td class="syl-cell is-empty"></td>';
                return `<td class="syl-cell" data-syl-cell="${escapeHtml(cellKey)}" tabindex="0" role="button" title="點擊查看${escapeHtml(init)}-${escapeHtml(medDef.code)}${escapeHtml(rowDef.label)}的小韻與釋義">${renderCellInner(cell)}</td>`;
            }).join('');

            tbodyHtml += `<tr class="syl-tr${mIdx === 0 ? ' is-group-start' : ''}">${leadCell}${medCell}${dataCells}</tr>`;
        });
    });

    if (!visibleInitials.length || !tbodyHtml) return '<div class="no-result">當前篩選條件下無匹配音節</div>';

    const groupHeadersHtml = visibleGroups.map(g => `<th colspan="${g.visibleInitials.length}">${escapeHtml(g.label)}</th>`).join('');
    const initHeadersHtml = visibleInitials.map(init => `<th scope="col">${escapeHtml(init)}-</th>`).join('');
    return `
        <div class="syllable-grid-wrap">
            <table class="syllable-grid-table">
                <thead>
                    <tr>
                        <th rowspan="2" class="syl-corner-rime">韻基</th>
                        <th rowspan="2" class="syl-corner-med">等</th>
                        ${groupHeadersHtml}
                    </tr>
                    <tr>${initHeadersHtml}</tr>
                </thead>
                <tbody>${tbodyHtml}</tbody>
            </table>
        </div>`;
}

function markActiveSyllableCell(root) {
    const view = root?.classList.contains('syl-grid-view') ? root : root?.querySelector('.syl-grid-view:not(.is-cached)');
    if (!view) return;
    view.querySelectorAll('.syl-cell.is-active').forEach(el => el.classList.remove('is-active'));
    const key = syllableTableState.activeCellKey;
    if (key) view.querySelector(`.syl-cell[data-syl-cell="${CSS.escape(key)}"]`)?.classList.add('is-active');
}

function paintSyllableGrid() {
    syllableGridPaintPending = false;
    const gridSlot = $('syllableGridSlot');
    if (activePageView !== 'syllable' || !gridSlot || !dictData.length) return;

    const grid = buildSyllableGrid();
    const key = syllableTableState.search.trim() ? '' : syllableGridStateKey();
    const views = Array.from(gridSlot.children);
    const prevWrap = views.find(v => !v.classList.contains('is-cached'))?.querySelector('.syllable-grid-wrap');
    const prevScrollLeft = prevWrap ? prevWrap.scrollLeft : 0;
    const prevScrollTop = prevWrap ? prevWrap.scrollTop : 0;

    // 已排版過的視圖直接切回（保留排版結果），不再重新解析與排版。
    let next = key ? views.find(v => v.dataset.sylView === key && v.dataset.gen === grid.gen) : null;
    if (!next) {
        let html = key ? grid.htmlCache.get(key) : null;
        if (html == null) {
            html = buildSyllableGridHtml(grid.cells);
            if (key) {
                if (grid.htmlCache.size >= SYLLABLE_HTML_CACHE_MAX) grid.htmlCache.delete(grid.htmlCache.keys().next().value);
                grid.htmlCache.set(key, html);
            }
        }
        next = document.createElement('div');
        next.className = 'syl-grid-view';
        next.dataset.sylView = key;
        next.dataset.gen = grid.gen;
        next.innerHTML = html;
        gridSlot.appendChild(next);
    }
    next.classList.remove('is-cached');
    next.dataset.used = String(++syllableViewClock);

    // 其餘視圖：可緩存的保留最近用過的幾個，其餘（佔位、搜索結果、舊數據）移除。
    Array.from(gridSlot.children)
        .filter(v => v !== next)
        .sort((a, b) => (Number(b.dataset.used) || 0) - (Number(a.dataset.used) || 0))
        .forEach((v, idx) => {
            const keep = SYLLABLE_VIEW_CACHEABLE && v.dataset.sylView && v.dataset.gen === grid.gen &&
                idx < SYLLABLE_VIEW_CACHE_MAX - 1;
            if (keep) v.classList.add('is-cached');
            else v.remove();
        });

    markActiveSyllableCell(next);
    const nextWrap = next.querySelector('.syllable-grid-wrap');
    if (nextWrap) {
        nextWrap.scrollLeft = prevScrollLeft;
        nextWrap.scrollTop = prevScrollTop;
    }
}

// 整表重繪較重（數千單元格），延後到下一幀之後執行：按鈕狀態先即時更新，連續點擊只重繪一次。
function scheduleSyllableGridPaint() {
    if (syllableGridPaintPending) return;
    syllableGridPaintPending = true;
    requestAnimationFrame(() => setTimeout(paintSyllableGrid, 0));
}

function renderSyllableTable() {
    const resultsDiv = $('results');
    if (!resultsDiv) return;
    syncLayoutWidth(true);

    if (!dictData.length) {
        resultsDiv.innerHTML = '<div class="no-result">正在加載音節表數據…</div>';
        return;
    }

    const { cells, totalSyllables } = buildSyllableGrid();
    const { vGroup, medial, displayMode, search, hideEmpty, activeCellKey } = syllableTableState;

    if (!resultsDiv.querySelector('.syllable-table-container')) {
        resultsDiv.innerHTML = `
            <div class="syllable-table-container">
                <div class="syllable-header-card">
                    <div class="panel-header syllable-header-top">
                        <div>
                            <h2 class="syllable-title">上古漢語音節表</h2>
                            <p class="syllable-subtitle"></p>
                        </div>
                        <div class="syllable-legend">
                            <span class="legend-item"><i class="legend-dot tone-ping"></i>平聲</span>
                            <span class="legend-item"><i class="legend-dot tone-shang"></i>上聲 (-ʔ)</span>
                            <span class="legend-item"><i class="legend-dot tone-qu"></i>去聲 (-h)</span>
                            <span class="legend-item"><i class="legend-dot tone-ru"></i>入聲（韻尾見左側）</span>
                        </div>
                    </div>
                    <div class="syllable-controls">
                        <div class="view-switch">${renderOptionButtons(SYL_VGROUP_OPTIONS, vGroup, 'syl-vgroup')}</div>
                        <div class="view-switch">${renderOptionButtons(SYL_MED_OPTIONS, medial, 'syl-med')}</div>
                        <div class="syllable-controls-right">
                            <div class="view-switch">${renderOptionButtons([
                                { val: 'char', label: '漢字視圖' },
                                { val: 'ipa',  label: '擬音+字數' },
                            ], displayMode, 'syl-mode')}</div>
                            <button type="button" class="btn-outline syl-toggle-empty-btn" data-syl-empty="true">僅顯示有字行列</button>
                            <input type="search" id="syllableSearchInput" class="syl-search-input"
                                   placeholder="表內定位漢字/擬音/拼音…" value="${escapeHtml(search)}">
                        </div>
                    </div>
                </div>
                <div id="syllableInspectorSlot"></div>
                <div id="syllableGridSlot"><div class="no-result">正在排版音節表…</div></div>
            </div>`;
    }

    const container = resultsDiv.querySelector('.syllable-table-container');
    const subtitle = container.querySelector('.syllable-subtitle');
    if (subtitle) subtitle.innerHTML = `共<b>${totalSyllables}</b>個音節、<b>${dictData.length}</b>條字音`;
    for (const [attr, key, activeVal] of [['syl-vgroup', 'sylVgroup', vGroup], ['syl-med', 'sylMed', medial], ['syl-mode', 'sylMode', displayMode]]) {
        container.querySelectorAll(`[data-${attr}]`).forEach(btn => {
            btn.classList.toggle('is-active', btn.dataset[key] === activeVal);
        });
    }
    container.querySelector('[data-syl-empty]')?.classList.toggle('is-active', hideEmpty);
    const searchEl = $('syllableSearchInput');
    if (searchEl && document.activeElement !== searchEl && searchEl.value !== search) {
        searchEl.value = search;
    }

    const inspSlot = $('syllableInspectorSlot');
    if (inspSlot) inspSlot.innerHTML = renderSyllableInspector(activeCellKey ? cells.get(activeCellKey) : null);
    scheduleSyllableGridPaint();
}

function buildBatchState(text) {
    const allChars = Array.from(text);
    const tokens = [];
    const rows = [];
    allChars.slice(0, BATCH_MAX_LENGTH).forEach(ch => {
        if (CJK_RE.test(ch)) {
            const occIdx = rows.length;
            rows.push({ occIdx, char: ch, items: exactIndexes.z.get(ch) || [] });
            tokens.push({ type: 'char', occIdx, char: ch });
        } else {
            tokens.push({ type: 'punct', raw: ch });
        }
    });
    return { text, totalInputLen: allChars.length, tokens, rows, selections: new Map(), activeOcc: null, rhymeAnalysis: null };
}

function findTopLevelPeriods(text) {
    const stack = [];
    const dots = [];
    for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (BRACKET_PAIRS.has(ch)) {
            stack.push(BRACKET_PAIRS.get(ch));
        } else if (stack.length && ch === stack[stack.length - 1]) {
            stack.pop();
        } else if (BRACKET_CLOSERS.has(ch) && stack.includes(ch)) {
            while (stack.length && stack[stack.length - 1] !== ch) stack.pop();
            if (stack.length) stack.pop();
        } else if (!stack.length && ch === '。') {
            dots.push(i);
        }
    }
    return dots;
}

function extractSingleSenseGloss(raw) {
    const s = raw.replace(/[（(][^（）()]*《[^（）()]*》[^（）()]*[）)]/g, '').trim();
    if (!s) return '';

    const dots = findTopLevelPeriods(s);
    const quoteMatch = s.match(/：[“「]/);
    const quotePos = quoteMatch ? quoteMatch.index : s.length;
    const bookIdx = dots.length ? s.indexOf('《', dots[0] + 1) : s.indexOf('《');
    const bookPos = bookIdx > 0 ? bookIdx : s.length;

    const cutBoundary = Math.min(quotePos, bookPos);
    let core = s;
    if (cutBoundary < s.length) {
        const validDots = dots.filter(d => d < cutBoundary);
        core = validDots.length
            ? s.slice(0, validDots[validDots.length - 1] + 1).trim()
            : (s.length <= 45 ? s : (dots.length ? s.slice(0, dots[0] + 1).trim() : s));
    }

    const coreDots = dots.filter(d => d < core.length);
    if (core.length > 42 && coreDots.length) {
        const sents = [];
        let prev = 0;
        coreDots.forEach(d => {
            const seg = core.slice(prev, d + 1).trim();
            if (seg) sents.push(seg);
            prev = d + 1;
        });
        const tail = core.slice(prev).trim();
        if (tail) sents.push(tail);

        if (sents.length) {
            const kept = [sents[0]];
            let nextIdx = 1;
            if (sents[0].replace(/。$/, '').length <= 4 && sents.length > 1 && sents[1].length <= 22) {
                kept.push(sents[1]);
                nextIdx = 2;
            }
            for (let i = nextIdx; i < sents.length; i++) {
                const body = sents[i].replace(/。$/, '');
                if (body.length <= 16 && /^(?:或作|同“|亦作|通“|古作|今作|後作|用作)/.test(body)) {
                    kept.push(sents[i]);
                }
            }
            core = kept.join('');
        }
    }

    return clipText(core, 58);
}

function extractSenseGloss(rawSense) {
    const s = cleanSpaces(rawSense);
    if (!s) return '';

    const firstCircled = s.indexOf('①');
    if (firstCircled !== -1) {
        const head = s.slice(0, firstCircled).trim();
        const parts = s.slice(firstCircled).split(/([①②③④⑤⑥⑦⑧⑨⑩⑪⑫])/);
        const subItems = [];
        for (let i = 1; i < parts.length; i += 2) {
            const subCore = extractSingleSenseGloss(parts[i + 1] || '');
            if (subCore) subItems.push(`${parts[i]}${subCore}`);
        }
        const joined = subItems.join(' ');
        if (head && /^(?:地名|水名|山名|國名|邑名|縣名|鄉名|亭名|人名|氏族名)/.test(head) && joined.length > 45) {
            return `${head}（共${subItems.length}處）`;
        }
        return clipText(head ? `${head}${joined}` : joined, 68);
    }

    return extractSingleSenseGloss(s);
}

function renderBatchReadingMeanings(it) {
    const plainOpts = { highlight: false, linkBraces: false };
    const senses = it.d?.[1] || [];
    const meta = it.d?.[0] ? `<span class="batch-sense-meta">（${formatRichText(it.d[0], plainOpts)}）</span>` : '';
    if (senses.length) {
        const glosses = senses.map(extractSenseGloss).filter(Boolean);
        if (glosses.length === 1) {
            return `${meta}<span>${formatRichText(glosses[0], plainOpts)}</span>`;
        }
        if (glosses.length > 1) {
            return `${meta}${glosses.map((g, i) =>
                `<span class="batch-sense-item"><span class="batch-sense-num">${i + 1}</span><span>${formatRichText(g, plainOpts)}</span></span>`
            ).join('')}`;
        }
    }
    if (it.n) {
        const firstLine = String(it.n).split(/\r?\n|\r/).map(l => l.trim()).find(Boolean) || '';
        const dots = findTopLevelPeriods(firstLine);
        const clipped = clipText(dots.length ? firstLine.slice(0, dots[0] + 1).trim() : firstLine, 64);
        if (clipped) {
            return `<span class="compact-note-tag">[注]</span><span>${formatRichText(clipped, plainOpts)}</span>`;
        }
    }
    return `<span class="batch-sense-empty">${(!extraLoaded && !extraLoadFailed) ? '正在加載釋義…' : '暫無釋義'}</span>`;
}

function renderBatchInspector(state) {
    if (state.activeOcc == null) return '';
    const row = state.rows[state.activeOcc];
    if (!row || !row.items.length) return '';

    const selectedIdx = state.selections.get(row.occIdx) ?? 0;
    const sameCharCount = state.rows.filter(r => r.char === row.char).length;
    const safeChar = escapeHtml(row.char);

    const readingsHtml = row.items.map((it, idx) => `
        <li class="batch-reading-item${idx === selectedIdx ? ' is-active' : ''}"
            tabindex="0"
            data-select-occ="${row.occIdx}" data-select-reading="${idx}">
            <div class="batch-reading-head">
                <span class="insp-phonetic">${escapeHtml(it.y || '—')}</span>
                <span class="insp-pinyin">${escapeHtml(it.p || '—')}</span>
                ${it.a ? `<span class="batch-reading-domain">${escapeHtml(it.a)}</span>` : ''}
            </div>
            <div class="batch-reading-meaning">${renderBatchReadingMeanings(it)}</div>
            ${sameCharCount > 1 && row.items.length > 1 ? `<button type="button" class="btn-outline batch-apply-all-btn" data-select-reading="${idx}" data-select-all-char="${safeChar}" title="將全篇所有“${safeChar}”均設為此讀音">全篇適用</button>` : ''}
        </li>`).join('');

    return `
        <div class="inspector-panel">
            <div class="panel-header">
                <div class="inspector-title">
                    <span class="batch-inspector-char">${safeChar}</span>
                    <span class="inspector-sub">${row.items.length > 1 ? `共 ${row.items.length} 個讀音（點擊可切換此處標音）` : '單一讀音'}</span>
                </div>
                <div class="inspector-actions">
                    <button type="button" class="btn-outline" data-char-search="${safeChar}">查閱完整詞條</button>
                    <button type="button" class="btn-outline" data-close-inspector="true">關閉</button>
                </div>
            </div>
            <ul class="batch-reading-list">${readingsHtml}</ul>
        </div>`;
}

function extractBatchClauses(state) {
    const clauses = [];
    let current = [];
    state.tokens.forEach(tok => {
        if (tok.type === 'char') {
            current.push(tok.occIdx);
        } else if (/[，。！？；：、\n\r,.;!?]/.test(tok.raw) && current.length) {
            clauses.push(current);
            current = [];
        }
    });
    if (current.length) clauses.push(current);
    return clauses;
}

function pickClauseRhymeOcc(clause, rows, ignoreParticles, particleEndCounts) {
    if (!clause.length) return null;
    const lastOcc = clause[clause.length - 1];
    const lastChar = rows[lastOcc]?.char;
    if (ignoreParticles && clause.length >= 2 && VERSE_PARTICLES.has(lastChar) &&
        (ALWAYS_PARTICLES.has(lastChar) || (particleEndCounts.get(lastChar) || 0) >= 2)) {
        return clause[clause.length - 2];
    }
    return lastOcc;
}

function getChosenReadingItem(row, selections) {
    if (!row || !row.items.length) return null;
    const idx = selections.get(row.occIdx) ?? 0;
    return row.items[idx] || row.items[0];
}

function analyzeBatchRhymes(state) {
    if (batchRhymeMode === 'off') return null;
    const clauses = extractBatchClauses(state);
    const particleEndCounts = new Map();
    clauses.forEach(c => {
        const lastCh = state.rows[c[c.length - 1]]?.char;
        if (VERSE_PARTICLES.has(lastCh)) {
            particleEndCounts.set(lastCh, (particleEndCounts.get(lastCh) || 0) + 1);
        }
    });

    const candidateOccs = batchRhymeMode === 'all'
        ? state.rows.map(r => r.occIdx)
        : clauses.map(c => pickClauseRhymeOcc(c, state.rows, batchIgnoreParticles, particleEndCounts)).filter(x => x != null);

    const broadBuckets = new Map();
    candidateOccs.forEach(occIdx => {
        const row = state.rows[occIdx];
        const chosen = getChosenReadingItem(row, state.selections);
        const ph = chosen?._ph;
        if (!ph) return;
        let bucket = broadBuckets.get(ph.broadRhyme);
        if (!bucket) broadBuckets.set(ph.broadRhyme, (bucket = { key: ph.broadRhyme, rimeBases: new Set(), entries: [] }));
        bucket.rimeBases.add(ph.strictRhyme);
        bucket.entries.push({ occIdx, char: row.char, item: chosen, ph });
    });

    const groups = Array.from(broadBuckets.values())
        .filter(b => b.entries.length >= 2)
        .sort((a, b) => a.entries[0].occIdx - b.entries[0].occIdx);

    const occToGroup = new Map();
    const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
    groups.forEach((g, idx) => {
        g.tag = letters[idx] || `R${idx + 1}`;
        g.colorClass = RHYME_COLOR_CLASSES[idx % RHYME_COLOR_CLASSES.length];
        g.label = Array.from(g.rimeBases).join(' / ');
        g.entries.forEach(e => occToGroup.set(e.occIdx, g));
    });

    return { groups, occToGroup };
}

function renderBatchRhymeSummary(analysis) {
    if (!analysis) return '';
    if (!analysis.groups.length) {
        return `<div class="batch-rhyme-panel"><span class="batch-rhyme-empty">未檢出明顯重複韻群</span></div>`;
    }

    const groupsHtml = analysis.groups.map(g => {
        const isFiltered = batchActiveRhymeKey === g.key;
        const wordsHtml = g.entries.map(e => {
            const attest = [e.item.s === 1 ? '詩' : '', e.item.q === 1 ? '戰' : ''].filter(Boolean).join('');
            return `<span class="rhyme-word-item">${escapeHtml(e.char)}<small>(${escapeHtml(e.item.y)}${attest ? `·${attest}` : ''})</small></span>`;
        }).join('<span class="rhyme-word-sep">—</span>');

        return `
            <div class="rhyme-group-row ${g.colorClass}${isFiltered ? ' is-focused' : ''}" data-rhyme-key="${escapeHtml(g.key)}">
                <button type="button" class="rhyme-group-badge ${g.colorClass}"
                        data-rhyme-group-filter="${escapeHtml(g.key)}"
                        title="點擊在正文中單獨高亮此韻群">
                    韻 ${escapeHtml(g.tag)} <span class="rhyme-group-formula">${escapeHtml(g.label)}</span>
                </button>
                <div class="rhyme-group-words">${wordsHtml}</div>
            </div>`;
    }).join('');

    return `
        <div class="batch-rhyme-panel">
            <div class="panel-header">
                <span class="batch-rhyme-sub">檢出<b>${analysis.groups.length}</b>組押韻（“詩/戰”表示該字音見於《詩經》或戰國韻例）</span>
                <button type="button" class="btn-outline is-danger" data-rhyme-group-reset="true"${batchActiveRhymeKey ? '' : ' hidden'}>顯示全部韻群</button>
            </div>
            <div class="batch-rhyme-groups">${groupsHtml}</div>
        </div>`;
}

function renderBatchPassageLines(state, rhymeAnalysis) {
    const { rows, tokens, selections, activeOcc } = state;
    const activeItem = (batchRhymeMode !== 'off' && activeOcc != null)
        ? getChosenReadingItem(rows[activeOcc], selections)
        : null;
    const activeRhyme = activeItem?._ph?.broadRhyme || null;
    const activeDomain = activeItem?.a || null;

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
        const chosen = getChosenReadingItem(row, selections);
        const rhymeGroup = rhymeAnalysis?.occToGroup.get(row.occIdx);
        const isPeer = activeOcc !== row.occIdx;
        const classes = [
            'ruby-char',
            row.items.length > 1 && 'is-polyphone',
            selections.has(row.occIdx) && 'is-custom',
            activeOcc === row.occIdx && 'is-active',
            rhymeGroup && `is-rhyme ${rhymeGroup.colorClass}`,
            batchActiveRhymeKey && (!rhymeGroup || rhymeGroup.key !== batchActiveRhymeKey) && 'is-rhyme-dimmed',
            isPeer && activeRhyme && chosen._ph?.broadRhyme === activeRhyme && 'is-peer-rhyme',
            isPeer && activeDomain && chosen.a === activeDomain && 'is-peer-domain',
        ].filter(Boolean).join(' ');
        const badgeHtml = rhymeGroup ? `<sup class="rhyme-sup-tag">${escapeHtml(rhymeGroup.tag)}</sup>` : '';
        currentLine += `<ruby class="${classes}" data-occ-idx="${row.occIdx}" tabindex="0" title="${escapeHtml(formatBatchRubyTitle(row, chosen, rhymeGroup))}">${safeChar}${badgeHtml}<rt>${escapeHtml(chosen[batchRubyField] || '—')}</rt></ruby>`;
    });
    if (currentLine || !linesHtml.length) linesHtml.push(`<div class="batch-line">${currentLine}</div>`);
    return linesHtml.join('');
}

function renderBatchResults(text) {
    const resultsDiv = $('results');
    syncLayoutWidth(false);
    const samePassage = Boolean(_batchState && _batchState.text === text);
    const prevBodyScrollTop = samePassage ? (resultsDiv.querySelector('.batch-passage-body')?.scrollTop || 0) : 0;
    if (!samePassage) _batchState = buildBatchState(text);
    const state = _batchState;
    const { rows } = state;

    if (!rows.length) {
        resultsDiv.innerHTML = '<div class="no-result">未找到可標音的漢字<br><span>請輸入包含漢字的文本</span></div>';
        return;
    }

    const totalChars = rows.length;
    const foundChars = rows.filter(r => r.items.length > 0).length;
    const polyphoneChars = rows.filter(r => r.items.length > 1).length;
    const truncationNote = state.totalInputLen > BATCH_MAX_LENGTH ? `，已截取前${BATCH_MAX_LENGTH}字` : '';
    const rhymeAnalysis = analyzeBatchRhymes(state);
    state.rhymeAnalysis = rhymeAnalysis;

    const toolbarHtml = `
        <div class="batch-actions">
            <div class="batch-actions-group">
                <div class="view-switch">${renderOptionButtons([
                    { val: 'y', label: '擬音' },
                    { val: 'p', label: '拼音' },
                ], batchRubyField, 'batch-ruby')}</div>
                <div class="view-switch">${renderOptionButtons([
                    { val: 'clause', label: '句尾韻腳', title: '自動分析每句句尾韻腳並著色' },
                    { val: 'all',    label: '全篇同韻', title: '對全篇所有同韻部漢字著色' },
                    { val: 'off',    label: '押韻: 關' },
                ], batchRhymeMode, 'batch-rhyme')}</div>
                ${batchRhymeMode === 'clause' ? `
                <button type="button" class="batch-rhyme-opt-btn${batchIgnoreParticles ? ' is-active' : ''}" data-batch-particles="true" title="句尾遇到「兮、之、止、矣、也」等虛詞時，自動取前一字為韻腳">忽略句尾虛詞</button>
                ` : ''}
            </div>
            <div class="batch-actions-group">
                <button type="button" data-batch-copy="text" title="複製為標音文本">複製標音文本</button>
                <button type="button" data-batch-copy="tsv" title="複製為TSV格式">複製TSV</button>
                <button type="button" data-batch-export="true" title="導出段落注音為圖片">📷 導出</button>
            </div>
        </div>`;

    const bodyHtml = `
        <div id="batchRhymeSlot">${renderBatchRhymeSummary(rhymeAnalysis)}</div>
        <div id="batchInspectorSlot">${renderBatchInspector(state)}</div>
        <div class="batch-passage-card" data-char="批量標音">
            <div class="panel-header batch-passage-hint">
                <span>點擊漢字可預覽釋義並高亮全篇同韻/同諧聲域字${polyphoneChars > 0 ? `；虛線標記為多音字${polyphoneChars}處，點擊可切換讀音` : ''}</span>
            </div>
            <div class="batch-passage-body">${renderBatchPassageLines(state, rhymeAnalysis)}</div>
        </div>`;

    resultsDiv.innerHTML = `
        <div class="batch-container">
            ${toolbarHtml}
            ${bodyHtml}
            <p class="batch-summary">共${totalChars}字，${foundChars}字有擬音，${totalChars - foundChars}字未收錄${truncationNote}</p>
        </div>`;
    if (prevBodyScrollTop) {
        const nextBody = resultsDiv.querySelector('.batch-passage-body');
        if (nextBody) nextBody.scrollTop = prevBodyScrollTop;
    }
}

function setupEventListeners() {
    const resultsEl = $('results');

    document.addEventListener('keydown', e => {
        if (e.defaultPrevented) return;
        const t = e.target;
        const isTyping = t instanceof HTMLElement &&
            (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
        if (e.key === '/' && !e.metaKey && !e.ctrlKey && !e.altKey && !isTyping) {
            e.preventDefault();
            getActiveInput()?.focus();
        } else if (e.key === 'Escape' && !e.isComposing && (!isTyping || (t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement) && !t.value)) {
            if (activePageView === 'dict' && currentMode === 'batch' && _batchState?.activeOcc != null) {
                toggleBatchOcc(_batchState.activeOcc);
            } else if (activePageView === 'syllable' && syllableTableState.activeCellKey) {
                selectSyllableCell(syllableTableState.activeCellKey);
            } else if (filterPanelOpen) {
                toggleFilterPanel(false);
            }
        }
    });

    $('welcomeBtn')?.addEventListener('click', () => {
        if (activePageView !== 'dict' || currentQuery || hasActiveFilters()) resetToWelcome(false);
        else resultsEl?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    $('syllableTableBtn')?.addEventListener('click', () => {
        if (activePageView === 'syllable') {
            if (currentQuery || hasActiveFilters()) searchDict(true);
            else resetToWelcome(false);
        } else {
            openSyllableTableView(true);
        }
    });

    $('filterToggleBtn')?.addEventListener('click', () => toggleFilterPanel());

    $('phonologyFilterPanel')?.addEventListener('click', e => {
        if (!(e.target instanceof Element)) return;
        const actionBtn = e.target.closest('[data-filter-action]');
        if (actionBtn) {
            if (actionBtn.dataset.filterAction === 'reset') clearAllFilters(true, false);
            else if (actionBtn.dataset.filterAction === 'close') toggleFilterPanel(false);
            return;
        }
        const pill = e.target.closest('[data-filter-dim]');
        if (pill) {
            const set = activeFilters[pill.dataset.filterDim];
            const val = pill.dataset.filterVal;
            if (!set || !val) return;
            if (set.has(val)) set.delete(val);
            else set.add(val);
            renderPhonologyFilterPanel();
            searchDict(false);
        }
    });

    const isSylSearch = e => e.target instanceof HTMLInputElement && e.target.id === 'syllableSearchInput';
    const scheduleSyllableSearch = value => {
        if (syllableSearchTimer) clearTimeout(syllableSearchTimer);
        syllableSearchTimer = setTimeout(() => {
            syllableSearchTimer = null;
            syllableTableState.search = value;
            renderSyllableTable();
        }, 150);
    };
    resultsEl?.addEventListener('compositionstart', e => { if (isSylSearch(e)) syllableSearchComposing = true; });
    resultsEl?.addEventListener('compositionend', e => {
        if (isSylSearch(e)) {
            syllableSearchComposing = false;
            scheduleSyllableSearch(e.target.value);
        }
    });
    resultsEl?.addEventListener('input', e => {
        if (isSylSearch(e) && !syllableSearchComposing && !e.isComposing) scheduleSyllableSearch(e.target.value);
    });

    $('themeToggle')?.addEventListener('click', () => {
        applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark', true);
    });

    $('fillSampleBtn')?.addEventListener('click', () => applyModeSample());
    $('clearSearchBtn')?.addEventListener('click', () => clearSearchInputOnly(true));

    const searchInput = $('searchInput');
    const batchInput = $('batchInput');
    for (const [el, requireMod] of [[searchInput, false], [batchInput, true]]) {
        el?.addEventListener('input', () => {
            isSampleQuery = false;
            syncClearButton();
        });
        el?.addEventListener('keydown', e => {
            if (e.key === 'Enter' && !e.isComposing && (!requireMod || e.ctrlKey || e.metaKey)) {
                if (requireMod) e.preventDefault();
                triggerUserSearch();
            } else if (e.key === 'Escape' && !requireMod && el.value) {
                // 批量框內容可能很長，Esc 不清空，只能用 ✕ 按鈕清空。
                e.preventDefault();
                clearSearchInputOnly(true);
            }
        });
    }
    $('searchBtn')?.addEventListener('click', e => {
        if (e.currentTarget.dataset.action === 'retry') initDictionary();
        else triggerUserSearch();
    });
    document.querySelectorAll('input[name="searchMode"]').forEach(input => {
        input.addEventListener('change', () => {
            const prevMode = lastSelectedMode;
            const nextMode = getSelectedMode();
            lastSelectedMode = nextMode;
            if (isSampleQuery) {
                isSampleQuery = false;
                const prevInput = prevMode === 'batch' ? batchInput : searchInput;
                if (prevInput) prevInput.value = '';
                syncSearchModeUI();
                return;
            }
            if (prevMode !== nextMode) {
                if (nextMode === 'batch' && !batchInput?.value.trim() && searchInput?.value.trim()) {
                    if (batchInput) batchInput.value = searchInput.value;
                } else if (prevMode === 'batch' && !searchInput?.value.trim() && batchInput?.value.trim()) {
                    const singleLine = cleanSpaces(batchInput.value);
                    if (singleLine.length <= 100 && searchInput) searchInput.value = singleLine;
                }
            }
            syncSearchModeUI();
        });
    });
    syncSearchModeUI();

    $('reloadBtn')?.addEventListener('click', () => location.reload());
    $('dismissUpdateBtn')?.addEventListener('click', () => {
        const bar = $('updateBar');
        if (bar) bar.hidden = true;
    });

    resultsEl?.addEventListener('click', handleResultsClick);
    resultsEl?.addEventListener('keydown', e => {
        if ((e.key !== 'Enter' && e.key !== ' ') || !(e.target instanceof Element)) return;
        const sylCell = e.target.closest('.syl-cell[data-syl-cell]');
        if (sylCell) {
            e.preventDefault();
            return selectSyllableCell(sylCell.dataset.sylCell, { scrollInspector: true });
        }
        const rubyChar = e.target.closest('.ruby-char[data-occ-idx]');
        if (rubyChar && _batchState) {
            e.preventDefault();
            return toggleBatchOcc(parseInt(rubyChar.dataset.occIdx, 10));
        }
        const readingItem = e.target.closest('.batch-reading-item[data-select-reading]');
        if (readingItem && !e.target.closest('button') && _batchState) {
            e.preventDefault();
            applyBatchReading(
                parseInt(readingItem.dataset.selectOcc, 10),
                parseInt(readingItem.dataset.selectReading, 10) || 0
            );
        }
    });

    const historyEl = $('searchHistory');
    const applyHistoryItem = itemEl => applySearch(itemEl.dataset.query, itemEl.dataset.mode, false, { clearFilters: true });
    historyEl?.addEventListener('click', e => {
        if (!(e.target instanceof Element)) return;
        if (e.target.closest('.history-clear-btn')) return updateSearchHistory(() => [], true);
        const item = e.target.closest('.history-item');
        if (!item) return;
        if (e.target.closest('.history-item-delete')) {
            const { query, mode } = item.dataset;
            updateSearchHistory(h => h.filter(entry => !(entry.query === query && entry.mode === mode)), true);
        } else {
            applyHistoryItem(item);
        }
    });
    historyEl?.addEventListener('keydown', e => {
        if ((e.key !== 'Enter' && e.key !== ' ') || !(e.target instanceof Element)) return;
        const item = e.target.closest('.history-item');
        if (!item || e.target.closest('button')) return;
        e.preventDefault();
        applyHistoryItem(item);
    });

    window.addEventListener('popstate', () => {
        if (dictionaryReady) loadFromUrl();
    });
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
                if (hadController) showUpdateNotification('page');
                hadController = true;
            });
        });
    }
}
