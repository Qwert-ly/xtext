const $ = id => document.getElementById(id);

let dictData = [];
const exactIndexes = { z: new Map(), p: new Map(), y: new Map(), a: new Map(), m: new Map() };
const BASE_INDEX_KEYS = ['z', 'p', 'y', 'a'];
const ALL_INDEX_KEYS = ['z', 'p', 'y', 'a', 'm'];

const DICT_CACHE = 'pboc-dict-v1';
const DICT_URLS = ['base.json.gz', 'extra.json.gz'];
const DICT_VERSION_URL = 'data-version.json';
const DICT_RELEASE_PREFIX = `${DICT_CACHE}-release-`;
const LEGACY_CACHE_PREFIXES = ['nocm-', 'poc-'];
const DICT_CHECK_INTERVAL = 24 * 60 * 60 * 1000;
const IS_LOCALHOST = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);
const SHELL_FALLBACK_URLS = ['index.html', 'styles.css', 'script.js'];

const CANGJIE_CH1 = '蒼頡作書，以教後嗣。幼子承詔，謹慎敬戒。勉力諷誦，晝夜勿置。苟務成史，計會辯治。超等軼群，出尤別異。初雖勞苦，卒必有憙。愨愿忠信，微密瘱㥶。';
const MODE_DEFAULTS = {
    default: {
        label: '默認',
        text: '風雅頌',
        placeholder: '示例：風雅頌（繁體字頭、擬音、拼音、諧聲域分詞檢索）',
        short: '示例：風雅頌',
        tip: '填入默認模式示例“風雅頌”並查詢',
    },
    exact: {
        label: '精確',
        text: 'JANG',
        placeholder: '示例：JANG（精確匹配單一繁體字頭、擬音、拼音、聲首或諧聲域）',
        short: '示例：JANG（精確匹配）',
        tip: '填入精確模式示例“JANG”並查詢',
    },
    regex: {
        label: '正則',
        text: '^C\\.r',
        placeholder: '示例：^C\\.r（正則匹配繁體字頭、擬音、拼音或諧聲域）',
        short: '示例：^C\\.r（正則）',
        tip: '填入正則模式示例“^C\\.r”（特殊來母）並查詢',
    },
    meaning: {
        label: '釋義',
        text: '楚簡',
        placeholder: '示例：楚簡 或 楚簡 通假（從釋義與注釋反查，空格分隔）',
        short: '示例：楚簡 通假（空格分隔）',
        tip: '填入釋義反查示例“楚簡”並查詢',
    },
    batch: {
        label: '批量',
        text: CANGJIE_CH1,
        placeholder: `示例（《蒼頡篇》第一章）：\n${CANGJIE_CH1}`,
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

const IMAGE_EXPORT_URL = 'vendor/html-to-image.min.js?v=7d2f04e6d1d7fae9';
const IMAGE_EXPORT_TIMEOUT = 12000;
const EXPORT_FONT_WAIT_MS = 4000;
const EXPORT_FONT_STAGE_TIMEOUT = 20000;
const EXPORT_SLICE_TIMEOUT = 8000;
const EXPORT_SLICE_CONCURRENCY = 6;
const EXPORT_EXCLUDED_CLASSES = ['copy-btn', 'export-btn', 'batch-passage-hint', 'box-resize-grip', 'box-resize-edge'];

const NARROW_MQ = window.matchMedia?.('(max-width: 640px)') || null;
const BASE_DOC_TITLE = document.title;
const RESULT_INDEX_MIN = 6;

const DEFAULT_PAGE_SIZE = 50;
const PAGE_SIZE_OPTIONS = [20, 50, 100, 200];
const PAGE_SIZE_STORAGE_KEY = 'pboc-page-size';
const HISTORY_STORAGE_KEY = 'pboc-search-history';
const THEME_STORAGE_KEY = 'pboc-theme';
const HISTORY_MAX = 20;
const SORT_OPTIONS = [
    { value: 'default',  label: '默認順序', field: null },
    { value: 'pinyin',   label: '按拼音',   field: 'p' },
    { value: 'phonetic', label: '按擬音',   field: 'y' },
    { value: 'domain',   label: '按諧聲域', field: 'a' },
];
const zhCollator = new Intl.Collator('en', { numeric: true, sensitivity: 'variant' });

const TONE_CLASSES = { 平: 'tone-ping', 上: 'tone-shang', 去: 'tone-qu', 入: 'tone-ru' };
const TONE_LIST = Object.entries(TONE_CLASSES);

const INITIAL_GROUP_DEFS = [
    { key: 'labial',     label: 'P,M',       initials: ['p', 'pʰ', 'b', 'm', 'm̥'] },
    { key: 'dental',     label: 'T,N',  initials: ['t', 'st', 'tʰ', 'd', 'n', 'n̥'] },
    { key: 'sibilant',   label: 'TS',       initials: ['ts', 'tsʰ', 'dz', 's'] },
    { key: 'lateral',     label: 'L',    initials: ['l', 'l̥', 'sl', 'ml'] },
    { key: 'liquid',     label: 'R',    initials: ['r', 'r̥', 'C.r'] },
    { key: 'palatal',    label: 'J',       initials: ['j', 'j̊', 'kj', 'kʰj', 'sj', 'mj'] },
    { key: 'velar',      label: 'K',  initials: ['k', 'kʰ', 'g', 'ŋ', 'ŋ̊', 'h', 'ʔ'] },
    { key: 'labiovelar', label: 'W', initials: ['kw', 'kʰw', 'gw', 'ŋw', 'w', 'ẘ', 'ʔw'] },
];
const INITIAL_TO_GROUP = new Map();
const CANONICAL_INITIALS = [];
INITIAL_GROUP_DEFS.forEach(g => {
    g.initials.forEach(init => {
        INITIAL_TO_GROUP.set(init, g.key);
        CANONICAL_INITIALS.push(init);
    });
});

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
        label: b ? `-${a}/-${b}` : (key === 'a' ? '-a/-ia' : `-${key}`),
        enterNote: b ? `入:-${b}` : (key.endsWith('r') ? '乾尾 -r' : '陰/去'),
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
    ...['a', 'e', 'i', 'ə', 'o', 'u'].map(val => ({ val, label: val === 'a' ? '-a/-ia' : `-${val}` })),
];
const MEDIAL_DEFS = [
    { key: 'none', code: '',   label: '∅' },
    { key: 'r',    code: 'r',  label: 'r' },
    { key: 'phr',  code: 'ˤ',  label: 'ˤ' },
    { key: 'phrr', code: 'ˤr', label: 'ˤr' },
];
const MEDIAL_CODE_TO_KEY = new Map(MEDIAL_DEFS.map(m => [m.code, m.key]));
const SYL_MED_OPTIONS = [{ val: 'all', label: '全部介音' }, ...MEDIAL_DEFS.map(m => ({ val: m.key, label: m.label }))];

const FILTER_GROUPS = [
    {
        dim: 'ig',
        label: '聲母組',
        options: INITIAL_GROUP_DEFS.map(g => ({
            value: g.key,
            label: g.label,
            sub: g.initials.join(' '),
        })),
    },
    {
        dim: 'med',
        label: '介音',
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
        options: ['open', 'j', 'w', 'r', 'm', 'n', 'ŋ', 'p', 't', 'k', 'wk', 's', 'ps']
            .map(value => ({ value, label: `-${value === 'open' ? '∅' : value}` })),
    },
    {
        dim: 'tone',
        label: '聲調',
        options: [
            { value: '平', label: '平聲' },
            { value: '上', label: '上聲 (-ʔ)' },
            { value: '去', label: '去聲 (-h/-s)' },
            { value: '入', label: '入聲 (-p/-t/-k)' },
        ],
    },
    {
        dim: 'att',
        label: '韻例',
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
const RHYME_COLOR_COUNT = 8;
const BRACKET_PAIRS = new Map([
    ['“', '”'], ['「', '」'], ['『', '』'],
    ['（', '）'], ['(', ')'], ['《', '》'], ['〈', '〉'],
]);
const BRACKET_CLOSERS = new Set(BRACKET_PAIRS.values());

let dictionaryLoading = false;
let dictionaryReady = false;
let extraLoaded = false;
let extraLoadFailed = false;
let extraLoadPromise = null;
let pendingUserSearch = false;
let isSampleQuery = false;
let dictionaryRefreshPromise = null;
let currentDictionarySource = null;
let stagedDictionaryRelease = null;
let swRegistration = null;
let manualUpdateBusy = false;
const pendingUpdateKinds = new Set();
let extraStatusTimer = null;
let lastSelectedMode = 'default';
let cachedHighlightQuery = '';
let cachedHighlightRe = null;
let _batchState = null;
let batchRubyField = 'y';
let batchRhymeMode = 'clause';
let batchIgnoreParticles = true;
let batchActiveRhymeKey = null;
const batchBoxHeights = {
    rhyme: null,
    passage: null,
    inspector: null,
};
let imageExportLoader = null;
const fontSliceDataCache = new Map();
const parsedSheetFontRules = new WeakMap();

let activePageView = 'dict';
let filterPanelOpen = false;
const activeFilters = {
    ig: new Set(), med: new Set(), vow: new Set(), coda: new Set(), tone: new Set(), att: new Set(),
};
let syllableGridCache = null;
let syllableGridPaintPending = false;
let syllableGridGen = 0;
let syllableViewClock = 0;
const SYLLABLE_HTML_CACHE_MAX = 6;
const SYLLABLE_VIEW_CACHE_MAX = 1;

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

const cleanSpaces = s => String(s || '').replace(/\s+/g, ' ').trim();
const clipText = (s, max) => s.length > max ? `${s.slice(0, max - 2).replace(/[，、；：\s]+$/, '')}…` : s;
const escapeRegex = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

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

let themePreference = readStorage(THEME_STORAGE_KEY);
if (themePreference !== 'dark' && themePreference !== 'light') themePreference = null;

function applyTheme(theme, persist = false) {
    const isDark = theme === 'dark';
    const nextTheme = isDark ? 'dark' : 'light';
    // Record the explicit choice before changing color-scheme can fire media events.
    // Keep it in memory as well, so unavailable localStorage cannot undo a click.
    if (persist) {
        themePreference = nextTheme;
        writeStorage(THEME_STORAGE_KEY, nextTheme);
    }
    document.documentElement.dataset.theme = nextTheme;
    document.querySelectorAll('meta[name="color-scheme"]').forEach(meta => {
        meta.setAttribute('content', isDark ? 'dark' : 'only light');
    });
    $('themeIconMoon')?.toggleAttribute('hidden', isDark);
    $('themeIconSun')?.toggleAttribute('hidden', !isDark);
    const themeAction = isDark ? '切換淺色' : '切換深色';
    if ($('themeLabel')) $('themeLabel').textContent = themeAction;
    $('themeToggle')?.setAttribute('aria-label', `目前為${isDark ? '深色' : '淺色'}主題，點擊${themeAction}`);
    document.querySelectorAll('meta[name="theme-color"]').forEach(meta => {
        meta.setAttribute('content', isDark ? '#1c1a17' : '#f7f3ee');
    });
}

applyTheme(themePreference || document.documentElement.dataset.theme || getSystemTheme());
window.matchMedia?.('(prefers-color-scheme: dark)')?.addEventListener?.('change', e => {
    if (!themePreference) applyTheme(e.matches ? 'dark' : 'light');
});

function formatReleaseShort(release) {
    if (!release?.version) return '未知';
    const ts = Date.parse(release.updatedAt);
    if (!Number.isFinite(ts)) return release.version;
    const time = new Intl.DateTimeFormat(undefined, {
        month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false,
    }).format(new Date(ts));
    return `${release.version} - ${time}`;
}

function syncUpdateButton() {
    const hasUpdate = pendingUpdateKinds.size > 0;
    const btn = $('checkUpdateBtn');
    const dot = $('updateDot');
    if (btn) {
        btn.disabled = manualUpdateBusy;
        btn.classList.toggle('is-busy', manualUpdateBusy);
        btn.classList.toggle('has-update', hasUpdate);
    }
    if (dot) dot.hidden = !hasUpdate;
}

function showUpdateNotification(kind = 'dict', { forceShow = false } = {}) {
    const beforeSize = pendingUpdateKinds.size;
    pendingUpdateKinds.add(kind);
    const hasPage = pendingUpdateKinds.has('page');
    const hasDict = pendingUpdateKinds.has('dict');
    const text = $('updateBarText');
    if (text) {
        text.textContent = hasPage && hasDict
            ? '頁面與字庫均有新版本已就緒，重新載入即可使用'
            : hasPage
                ? '頁面有新版本已就緒，重新載入即可使用'
                : '字庫有新版本已下載至本地，重新載入即可使用';
    }
    const bar = $('updateBar');
    if (bar && (pendingUpdateKinds.size !== beforeSize || forceShow)) bar.hidden = false;
    syncUpdateButton();
}

function showFloatingNotice(text, { isError = false, duration = 3200 } = {}) {
    const status = $('extraStatus');
    if (!status) return;
    if (extraStatusTimer) {
        clearTimeout(extraStatusTimer);
        extraStatusTimer = null;
    }
    if (text != null) {
        status.textContent = text;
        status.classList.toggle('is-error', isError);
    }
    status.hidden = false;
    if (duration > 0) {
        extraStatusTimer = setTimeout(() => {
            status.hidden = true;
            extraStatusTimer = null;
        }, duration);
    }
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

const INITIAL_TO_XSY = new Map([
    ['p', 'P'], ['pʰ', 'P'], ['b', 'P'],
    ['m', 'M'], ['m̥', 'M'],
    ['t', 'T'], ['st', 'T'], ['tʰ', 'T'], ['d', 'T'],
    ['n', 'N'], ['n̥', 'N'],
    ['ts', 'TS'], ['tsʰ', 'TS'], ['dz', 'TS'], ['s', 'TS'],
    ['l', 'L'], ['l̥', 'L'], ['sl', 'L'], ['ml', 'L'],
    ['r', 'R'], ['r̥', 'R'], ['C.r', 'R'],
    ['j', 'J'], ['j̊', 'J'], ['kj', 'J'], ['kʰj', 'J'], ['mj', 'J'], ['sj', 'J'], ['hj', 'J'],
    ['k', 'K'], ['kʰ', 'K'], ['g', 'K'],
    ['ŋ', 'NG'], ['ŋ̊', 'NG'],
    ['h', 'H'],
    ['ʔ', 'Q'],
    ['w', 'W'], ['ẘ', 'W'], ['kw', 'W'], ['kʰw', 'W'], ['gw', 'W'], ['ŋw', 'W'], ['ŋ̊w', 'W'], ['ʔw', 'W'],
]);
const VOWEL_TO_XSY = { a: 'A', ia: 'A', e: 'E', i: 'I', ə: 'Y', u: 'U', o: 'O' };
const CODA_TO_XSY = {
    open: '', w: 'W', wk: 'W', p: 'P', ps: 'P',
    ŋ: 'NG', k: 'K', n: 'N', r: 'R', s: 'T', t: 'T', j: 'J', m: 'M',
};
const IPA_TO_PINYIN_RE = /[ŋẘəʔˤʰ\u030a\u0325]/g;
const IPA_TO_PINYIN_MAP = {
    'ŋ': 'ng', 'ẘ': 'wh', 'ə': 'y', 'ʔ': 'q', 'ˤ': "'",
    'ʰ': 'h', '\u030a': 'h', '\u0325': 'h',
};

function parsePhonology(y) {
    if (!y || typeof y !== 'string') return null;
    const m = y.trim().match(/^([^aeiouə]+)(ia|[aeiouə])(.*)$/);
    if (!m) return null;
    const [, onset, vowel, rawTail] = m;
    const tail = rawTail.replace(/\?$/, '');

    let initial = onset;
    let medCode = '';
    const rPrefix = ['C.r', 'r̥', 'r'].find(p => onset.startsWith(p));
    if (rPrefix) {
        initial = rPrefix;
        medCode = onset.slice(rPrefix.length);
    } else {
        const m2 = onset.match(/^(.+?)(ˤ?r?)$/);
        if (m2) [, initial, medCode] = m2;
    }

    const medKey = MEDIAL_CODE_TO_KEY.get(medCode) || 'none';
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
        _validMedial: MEDIAL_CODE_TO_KEY.has(medCode),
    };
}

function derivePinyinAndDomain(y, ph) {
    if (!y || !ph || y.endsWith('?')) return { p: '', a: '' };
    const xsyInit = INITIAL_TO_XSY.get(ph.initial);
    const xsyVowel = VOWEL_TO_XSY[ph.vowel];
    const xsyCoda = CODA_TO_XSY[ph.coda];
    if (!xsyInit || !xsyVowel || xsyCoda === undefined || !ph._validMedial) return { p: '', a: '' };
    const p = y.replace(IPA_TO_PINYIN_RE, ch => IPA_TO_PINYIN_MAP[ch]);
    return { p, a: xsyInit + xsyVowel + xsyCoda };
}

function unpackBaseData(raw) {
    if (!Array.isArray(raw)) return raw;
    if (!raw.length) return [];

    const readingCache = new Map();
    const getMeta = rawY => {
        const y = typeof rawY === 'string' ? rawY : '';
        let meta = readingCache.get(y);
        if (!meta) {
            const trimmed = y.trim();
            const ph = trimmed ? parsePhonology(trimmed) : null;
            const { p, a } = derivePinyinAndDomain(trimmed, ph);
            meta = { y, p, a, ph, lcYP: `${y}\0${p}`.toLowerCase(), };
            readingCache.set(y, meta);
        }
        return meta;
    };
    const makeItem = (z, meta) => {
        const item = { z };
        if (meta.y) item.y = meta.y;
        if (meta.p) item.p = meta.p;
        if (meta.a) item.a = meta.a;
        item._ph = meta.ph;
        item._lcYP = meta.lcYP;
        return item;
    };

    if (Array.isArray(raw[0])) {
        const out = [];
        for (const entry of raw) {
            if (!Array.isArray(entry) || entry.length < 2) {
                throw makeMismatchError('基礎字庫壓縮格式無效');
            }
            const [rawY, chars] = entry;
            const meta = getMeta(rawY);
            if (typeof chars === 'string') {
                for (const z of chars) out.push(makeItem(z, meta));
            } else if (Array.isArray(chars)) {
                for (const z of chars) {
                    if (typeof z === 'string' && z) out.push(makeItem(z, meta));
                }
            } else {
                throw makeMismatchError('基礎字庫字頭格式無效');
            }
        }
        return out;
    }

    return raw.map(r => {
        if (!r || typeof r !== 'object') return r;
        const meta = getMeta(r.y);
        const item = { z: r.z };
        if (meta.y) item.y = meta.y;
        const p = r.p || meta.p;
        const a = r.a || meta.a;
        if (p) item.p = p;
        if (a) item.a = a;
        item._ph = meta.ph;
        item._lcYP = r.p && r.p !== meta.p ? `${meta.y}\0${r.p}`.toLowerCase() : meta.lcYP;
        return item;
    });
}

function fnv1aUpdate(h, str) {
    for (const ch of str) {
        const cp = ch.codePointAt(0);
        h = Math.imul(h ^ (cp & 0xffff), 0x01000193) >>> 0;
        if (cp > 0xffff) h = Math.imul(h ^ (cp >>> 16), 0x01000193) >>> 0;
    }
    return Math.imul(h ^ 10, 0x01000193) >>> 0;
}

function computeBaseSig(records) {
    let h = 0x811c9dc5;
    for (const r of records) {
        h = fnv1aUpdate(h, `${r.z || ''}\t${r.y || ''}\t${r.p || ''}\t${r.a || ''}`);
    }
    return h.toString(16).padStart(8, '0');
}

function extraSigLine(r) {
    const d = Array.isArray(r?.d) ? r.d : null;
    const dm = d && typeof d[0] === 'string' ? d[0] : '';
    const dl = d && Array.isArray(d[1]) ? d[1].length : 0;
    const d0 = dl > 0 && typeof d[1][0] === 'string' && d[1][0] ? d[1][0].codePointAt(0) : 0;
    const n0 = typeof r?.n === 'string' && r.n ? r.n.codePointAt(0) : 0;
    return `${r?.m || ''}\t${r?.s ?? ''}\t${r?.q ?? ''}\t${dm}\t${dl}\t${d0}\t${n0}`;
}

function computeExtraSig(records) {
    let h = 0x811c9dc5;
    for (const r of records) h = fnv1aUpdate(h, extraSigLine(r));
    return h.toString(16).padStart(8, '0');
}

function slimExtraEntry(r) {
    const out = {};
    if (r) {
        if (r.m) out.m = r.m;
        if (r.s === 1) out.s = 1;
        if (r.q === 1) out.q = 1;
        if (r.d) out.d = r.d;
        if (r.n) out.n = r.n;
    }
    return out;
}

function buildBaseIndexes() {
    ALL_INDEX_KEYS.forEach(k => exactIndexes[k].clear());
    syllableGridCache = null;
    cachedSortedSource = null;
    cachedSortedList = null;

    dictData.forEach(item => {
        if (item._ph === undefined && item.y) item._ph = parsePhonology(item.y);
        if (item._lcYP === undefined) item._lcYP = `${item.y || ''}\0${item.p || ''}`.toLowerCase();
        ALL_INDEX_KEYS.forEach(k => addToIndex(exactIndexes[k], item[k], item));
    });
}

async function sha256Hex(buffer) {
    if (!crypto.subtle) throw new Error('瀏覽器不支持字庫完整性校驗，請使用 HTTPS 開啟網頁');
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
}

async function parseDictionaryPayload(buffer, compressed, expectedHash) {
    let stream = new Response(buffer).body;
    if (compressed) stream = stream.pipeThrough(new DecompressionStream('gzip'));
    const bytes = await new Response(stream).arrayBuffer();
    if (expectedHash && await sha256Hex(bytes) !== expectedHash.toLowerCase()) {
        throw makeMismatchError('字庫完整內容校驗失敗');
    }
    return JSON.parse(new TextDecoder().decode(bytes));
}

function decodeExtraInWorker(buffer, compressed, expectedHash) {
    const workerSrc = `${fnv1aUpdate}\n${slimExtraEntry}\n${extraSigLine}\n${sha256Hex}\n${makeMismatchError}\n${parseDictionaryPayload}\n` +
        `self.onmessage = async ({ data: { buffer, compressed, expectedHash } }) => {
        try {
            const raw = await parseDictionaryPayload(buffer, compressed, expectedHash);
            if (!Array.isArray(raw)) throw new Error('擴展字庫格式無效');
            let h = 0x811c9dc5;
            const data = raw.map(r => {
                const out = slimExtraEntry(r);
                h = fnv1aUpdate(h, extraSigLine(out));
                return out;
            });
            self.postMessage({ ok: true, data, extraSig: h.toString(16).padStart(8, '0') });
        } catch (err) {
            const code = err?.code || ((err instanceof SyntaxError || err instanceof TypeError) ? 'DICT_MISMATCH' : null);
            self.postMessage({ ok: false, message: err && err.message ? err.message : String(err), code });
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
            if (data?.ok) resolve({ data: data.data, extraSig: data.extraSig });
            else {
                const err = new Error(data?.message || 'Worker 解析失敗');
                if (data?.code) err.code = data.code;
                reject(err);
            }
        };
        worker.onerror = err => {
            cleanup();
            reject(err);
        };
        worker.postMessage({ buffer, compressed, expectedHash }, [buffer]);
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

function makeMismatchError(message) {
    const err = new Error(message);
    err.code = 'DICT_MISMATCH';
    return err;
}

function validateBaseData(base, source = null) {
    if (!Array.isArray(base) || !base.length) {
        throw makeMismatchError('基礎字庫無效');
    }
    if (Number.isInteger(source?.count) && base.length !== source.count) {
        throw makeMismatchError(`基礎字庫條目數不匹配（${base.length}/${source.count}）`);
    }
    const sig = computeBaseSig(base);
    if (source?.baseSig && sig !== source.baseSig) {
        throw makeMismatchError('基礎字庫校驗摘要不匹配');
    }
    if (source) source._verifiedBaseSig = sig;
    return sig;
}

function validateDictionaryPair(base, extra, source = null, precomputedExtraSig = null) {
    if (!Array.isArray(base) || !Array.isArray(extra) || !base.length || base.length !== extra.length) {
        throw makeMismatchError('基礎字庫與擴展字庫不完整或條目數不一致');
    }
    if (Number.isInteger(source?.count) && extra.length !== source.count) {
        throw makeMismatchError('擴展字庫與當前版本條目數不一致');
    }
    const bSig = source?._verifiedBaseSig || computeBaseSig(base);
    if (source?.baseSig && bSig !== source.baseSig) {
        throw makeMismatchError('基礎字庫與當前版本校驗不一致');
    }
    const eSig = precomputedExtraSig || computeExtraSig(extra);
    if (source?.extraSig && eSig !== source.extraSig) {
        throw makeMismatchError('擴展字庫與當前基礎字庫版本不一致');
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

async function fetchDictionaryVersion({ bypassCache = false } = {}) {
    const requestUrl = new URL(DICT_VERSION_URL, document.baseURI);
    if (bypassCache) requestUrl.searchParams.set('_t', String(Date.now()));
    const response = await fetchWithTimeout(requestUrl.href, { cache: 'no-store' });
    if (!response.ok) throw new Error(`字庫版本檢查失敗：${response.status}`);
    const release = await response.json();
    if (!release || typeof release.version !== 'string' || !/^[\w.-]{1,80}$/.test(release.version) ||
        !Number.isFinite(Date.parse(release.updatedAt)) ||
        !Number.isInteger(release.count) || release.count <= 0 ||
        !/^[\da-f]{8}$/i.test(release.baseSig || '') || !/^[\da-f]{8}$/i.test(release.extraSig || '') ||
        (release.files && !DICT_URLS.every(url => /^[\da-f]{64}$/i.test(release.files[url]?.sha256 || '')))) {
        throw new Error('字庫版本資訊無效');
    }
    return {
        version: release.version,
        updatedAt: release.updatedAt,
        count: Number.isInteger(release.count) && release.count > 0 ? release.count : null,
        baseSig: typeof release.baseSig === 'string' && /^[\da-f]{8}$/i.test(release.baseSig) ? release.baseSig.toLowerCase() : null,
        extraSig: typeof release.extraSig === 'string' && /^[\da-f]{8}$/i.test(release.extraSig) ? release.extraSig.toLowerCase() : null,
        files: release.files || null,
    };
}

function isSameDictionaryRelease(a, b) {
    if (!a || !b || a.version !== b.version) return false;
    const ta = Date.parse(a.updatedAt);
    const tb = Date.parse(b.updatedAt);
    if (Number.isFinite(ta) && Number.isFinite(tb) ? ta !== tb : a.updatedAt !== b.updatedAt) return false;
    if (a.baseSig && b.baseSig && a.baseSig !== b.baseSig) return false;
    if (a.extraSig && b.extraSig && a.extraSig !== b.extraSig) return false;
    if (DICT_URLS.some(url => a.files?.[url]?.sha256 && b.files?.[url]?.sha256 &&
        a.files[url].sha256 !== b.files[url].sha256)) return false;
    return true;
}

function isNewerDictionaryRelease(local, remote) {
    return !local || (Date.parse(remote.updatedAt) >= Date.parse(local.updatedAt) &&
        !isSameDictionaryRelease(local, remote));
}

function toDictionaryMeta(source, checkedAt = source?.checkedAt) {
    if (!source) return null;
    return {
        version: source.version,
        updatedAt: source.updatedAt,
        cacheName: source.cacheName,
        count: source.count ?? null,
        baseSig: source.baseSig ?? null,
        extraSig: source.extraSig ?? null,
        files: source.files || null,
        verifiedFiles: source.verifiedFiles || {},
        hasExtra: Boolean(source.hasExtra),
        pairVerified: Boolean(source.pairVerified),
        checkedAt: Number.isFinite(checkedAt) ? checkedAt : 0,
        networkVerifiedAt: source.networkVerifiedAt || 0,
        _verifiedBaseSig: source._verifiedBaseSig || null,
    };
}

async function openExistingCache(name) {
    if (!('caches' in window) || !name) return null;
    try {
        return (await caches.has(name)) ? await caches.open(name) : null;
    } catch (_e) {
        return null;
    }
}

async function readCachedDictionarySource() {
    if (!('caches' in window)) return null;
    try {
        const stateCache = await openExistingCache(DICT_CACHE);
        const stateResponse = await stateCache?.match(DICT_VERSION_URL);
        let state = null;
        try { state = stateResponse ? await stateResponse.json() : null; } catch (_error) {}
        const validState = value => value && typeof value.version === 'string' &&
            Number.isFinite(Date.parse(value.updatedAt)) && typeof value.cacheName === 'string' &&
            value.cacheName.startsWith(DICT_RELEASE_PREFIX);
        const candidates = validState(state) ? [state] : [];
        // Recover completed or interrupted saves even if the active pointer was lost.
        for (const name of await caches.keys()) {
            if (!name.startsWith(DICT_RELEASE_PREFIX) || name === state?.cacheName) continue;
            try {
                const meta = await (await (await caches.open(name)).match(DICT_VERSION_URL))?.json();
                if (validState(meta) && meta.cacheName === name) candidates.push(meta);
            } catch (_error) {}
        }
        candidates.sort((a, b) => Number(Boolean(b.pairVerified)) - Number(Boolean(a.pairVerified)) ||
            Date.parse(b.updatedAt) - Date.parse(a.updatedAt));
        for (const candidate of candidates) {
            const cache = await openExistingCache(candidate.cacheName);
            if (!cache) continue;
            const [baseResp, extraResp] = await Promise.all(DICT_URLS.map(url => cache.match(url)));
            if (!baseResp) continue;
            const responses = new Map([['base.json.gz', baseResp]]);
            if (extraResp) responses.set('extra.json.gz', extraResp);
            return { ...candidate, fromCache: true, hasExtra: Boolean(extraResp), responses,
                cachedUrls: new Set(responses.keys()) };
        }
        return null;
    } catch (error) {
        console.warn('瀏覽器無法開啟字庫緩存:', error);
        return null;
    }
}

function makeUniqueToken() {
    if (typeof crypto?.randomUUID === 'function') return crypto.randomUUID();
    if (typeof crypto?.getRandomValues === 'function') {
        const bytes = new Uint8Array(16);
        crypto.getRandomValues(bytes);
        return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
    }
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function createDictionarySource(release) {
    const ts = Date.parse(release.updatedAt);
    return {
        ...release,
        cacheName: (Number.isFinite(ts)
            ? `${DICT_RELEASE_PREFIX}${release.version}-${ts}`
            : `${DICT_RELEASE_PREFIX}${release.version}`) + `-${makeUniqueToken()}`,
        fromCache: false,
        hasExtra: false,
        networkVerifiedAt: Date.now(),
        checkedAt: Date.now(),
        responses: new Map(),
    };
}

function fetchVersioned(url, source) {
    const requestUrl = new URL(url, document.baseURI);
    const ts = Date.parse(source.updatedAt);
    requestUrl.searchParams.set('v', Number.isFinite(ts) ? `${source.version}-${ts}` : source.version);
    return fetchWithTimeout(requestUrl.href, {}, DICT_STALL_TIMEOUT);
}

async function getDictionarySource() {
    return (await readCachedDictionarySource()) || createDictionarySource(await fetchDictionaryVersion());
}

async function getGzResponse(url, source) {
    const cached = source.responses?.get(url);
    if (cached) return cached.clone();
    const diskCached = !source.skipCacheUrls?.has(url) && await (await openExistingCache(source.cacheName))?.match(url);
    if (diskCached) {
        source.responses?.set(url, diskCached.clone());
        (source.cachedUrls ||= new Set()).add(url);
        return diskCached;
    }
    if (source.localOnly) throw makeMismatchError(`本地字庫缺少 ${url}`);
    const response = await fetchVersioned(url, source);
    if (!response.ok) throw new Error(`請求${url}失敗：${response.status}`);
    source.responses?.set(url, response.clone());
    source.cachedUrls?.delete(url);
    return response;
}

function getSourceUpdatedAt(url, source) {
    return Date.parse(source.updatedAt) || Date.parse(source.responses?.get(url)?.headers.get('last-modified') || '') || null;
}

async function loadGzJson(url, source, progressCallback = null, { inWorker = false, onDecodeStart = null } = {}) {
    const response = await getGzResponse(url, source);
    const compressed = isCompressed(response);
    if (compressed && !('DecompressionStream' in window)) throw new Error('瀏覽器不支持字庫解壓縮');
    try {
        const buffer = await new Response(bodyWithProgress(response, progressCallback)).arrayBuffer();
        const rawHash = crypto.subtle ? await sha256Hex(buffer) : null;
        const previous = source.verifiedFiles?.[url];
        if (source.cachedUrls?.has(url) && previous &&
            (!rawHash || rawHash !== previous.sha256 || compressed !== previous.compressed)) {
            throw makeMismatchError(`${url} 完整內容校驗失敗（本地字節摘要不符）`);
        }
        const expectedHash = source.files?.[url]?.sha256;
        if (onDecodeStart) onDecodeStart();
        let data;
        let extraSig = null;
        if (inWorker && typeof Worker === 'function' && typeof Blob === 'function') {
            try {
                const result = await decodeExtraInWorker(buffer, compressed, expectedHash);
                data = result.data;
                extraSig = result.extraSig;
            } catch (error) {
                if (error?.code === 'DICT_MISMATCH') throw error;
                console.warn('Worker 解析失敗，回退主線程解析:', error);
                const retry = source.responses?.get(url)?.clone();
                if (!retry) throw error;
                const raw = await parseDictionaryPayload(await retry.arrayBuffer(), compressed, expectedHash);
                data = Array.isArray(raw) ? raw.map(slimExtraEntry) : raw;
            }
        } else {
            const raw = await parseDictionaryPayload(buffer, compressed, expectedHash);
            data = url === 'base.json.gz' ? unpackBaseData(raw)
                : (Array.isArray(raw) ? raw.map(slimExtraEntry) : raw);
        }
        if (rawHash) source.verifiedFiles = { ...source.verifiedFiles, [url]: { sha256: rawHash, compressed } };
        return { data, extraSig, updatedAt: getSourceUpdatedAt(url, source) };
    } catch (error) {
        if (error instanceof SyntaxError || error instanceof TypeError) error.code = 'DICT_MISMATCH';
        throw error;
    }
}

async function cleanupOldDictCaches(keepNames) {
    if (!('caches' in window)) return;
    const keepSet = new Set(Array.isArray(keepNames) ? keepNames.filter(Boolean) : [keepNames].filter(Boolean));
    const pruneCache = async (name, shouldKeepPath) => {
        const cache = await caches.open(name);
        const reqs = await cache.keys();
        await Promise.all(reqs.filter(req => !shouldKeepPath(new URL(req.url).pathname)).map(req => cache.delete(req)));
    };
    try {
        const keys = await caches.keys();
        await Promise.all(
            keys.filter(k => k.startsWith(DICT_RELEASE_PREFIX) && !keepSet.has(k)).map(k => caches.delete(k))
        );
        if (keys.includes(DICT_CACHE)) {
            await pruneCache(DICT_CACHE, p => p.endsWith(`/${DICT_VERSION_URL}`));
        }
        for (const name of keepSet) {
            if (keys.includes(name)) await pruneCache(name, p =>
                [...DICT_URLS, DICT_VERSION_URL].some(u => p.endsWith(`/${u}`)));
        }
    } catch (_e) {}
}

async function saveDictionaryState(source, { hasExtra = source?.hasExtra } = {}) {
    if (!('caches' in window) || !source) return false;
    const cache = await caches.open(DICT_CACHE);
    let current;
    try { current = await (await cache.match(DICT_VERSION_URL))?.json(); } catch (_error) {}
    if (Date.parse(current?.updatedAt) > Date.parse(source.updatedAt)) return false;
    const sameCache = current?.cacheName === source.cacheName;
    const meta = toDictionaryMeta({
        ...source,
        files: source.files || (sameCache ? current.files : null),
        verifiedFiles: { ...(sameCache ? current.verifiedFiles : {}), ...source.verifiedFiles },
        hasExtra: Boolean(hasExtra || (sameCache && current.hasExtra)),
        pairVerified: Boolean(source.pairVerified || (sameCache && current.pairVerified)),
        checkedAt: Math.max(source.checkedAt || 0, sameCache ? current.checkedAt || 0 : 0),
    });
    const response = new Response(JSON.stringify(meta), { headers: { 'Content-Type': 'application/json' } });
    const releaseCache = await caches.open(source.cacheName);
    await releaseCache.put(DICT_VERSION_URL, response.clone());
    // An incomplete download never replaces an already complete release.
    if (current?.pairVerified && !source.pairVerified && current.cacheName !== source.cacheName) return true;
    await cache.put(DICT_VERSION_URL, response);
    return true;
}

function withDictionaryCacheLock(action) {
    return navigator.locks?.request ? navigator.locks.request('pboc-dictionary-cache', action) : action();
}

async function saveDictionaryCache(source, baseData, extraData = null, precomputedExtraSig = null) {
    if (!('caches' in window) || !crypto.subtle) return false;
    if (extraData) validateDictionaryPair(baseData, extraData, source, precomputedExtraSig);
    else validateBaseData(baseData, source);
    const urls = extraData ? DICT_URLS : ['base.json.gz'];
    return withDictionaryCacheLock(async () => {
        try {
            const cache = await caches.open(source.cacheName);
            if (!source.files) {
                const storedMeta = await (await cache.match(DICT_VERSION_URL))?.json();
                source.files = storedMeta?.files || null;
            }
            for (const url of urls) {
                const input = source.responses?.get(url) || await cache.match(url);
                if (!input) return false;
                // Older metadata has no byte digest. Verify its original response once.
                if (!source.verifiedFiles?.[url]) {
                    const decoded = await loadGzJson(url, source);
                    if (url === 'base.json.gz') validateBaseData(decoded.data, source);
                    else validateDictionaryPair(baseData, decoded.data, source, decoded.extraSig);
                }
                const verified = source.verifiedFiles[url];
                if (await sha256Hex(await input.clone().arrayBuffer()) !== verified.sha256 ||
                    isCompressed(input) !== verified.compressed) throw makeMismatchError('待保存字庫字節校驗失敗');
                await cache.put(url, input.clone());
                const stored = await cache.match(url);
                if (!stored || isCompressed(stored) !== verified.compressed ||
                    await sha256Hex(await stored.arrayBuffer()) !== verified.sha256) {
                    throw makeMismatchError('字庫緩存回讀字節校驗失敗');
                }
            }
            if (extraData) {
                source.pairVerified = true;
                source.hasExtra = true;
            }
            const saved = await saveDictionaryState(source, { hasExtra: source.hasExtra });
            if (saved && source.pairVerified) await cleanupOldDictCaches([source.cacheName]);
            return saved;
        } catch (error) {
            console.warn(extraData ? '字庫已載入，但本地保存失敗:' : '基礎字庫本地保存失敗:', error);
            return false;
        }
    });
}

async function fetchDictionaryPair(release, { onProgress = null, downloadLabel = '下載新版字庫…', decodeLabel = '正在解析並驗證新版字庫…', forceNetwork = false } = {}) {
    const cached = forceNetwork ? null : await readCachedDictionarySource();
    const next = cached && isSameDictionaryRelease(cached, release)
        ? { ...cached, ...release, responses: cached.responses }
        : createDictionarySource(release);
    const prog = { base: [0, 0], extra: [0, 0], decoding: false };
    const onProg = onProgress ? key => (loaded, total) => {
        prog[key] = [loaded, total];
        if (prog.decoding) return;
        const tot = prog.base[1] && prog.extra[1] ? prog.base[1] + prog.extra[1] : 0;
        onProgress(`${downloadLabel} ${formatProgress(prog.base[0] + prog.extra[0], tot)}`);
    } : () => null;

    try {
        const [baseRes, extraRes] = await Promise.all([
            loadGzJson('base.json.gz', next, onProg('base')),
            loadGzJson('extra.json.gz', next, onProg('extra'), {
                inWorker: true,
                onDecodeStart: onProgress ? () => { prog.decoding = true; onProgress(decodeLabel); } : null,
            }),
        ]);
        validateBaseData(baseRes.data, next);
        validateDictionaryPair(baseRes.data, extraRes.data, next, extraRes.extraSig);
        return { next, baseRes, extraRes };
    } catch (error) {
        if (!forceNetwork && next.fromCache && error?.code === 'DICT_MISMATCH') {
            return fetchDictionaryPair(release, { onProgress, downloadLabel, decodeLabel, forceNetwork: true });
        }
        throw error;
    }
}

async function downloadAndStageDictionary(release, onProgress = null) {
    const { next, baseRes, extraRes } = await fetchDictionaryPair(release, { onProgress });
    if (onProgress) onProgress('正在保存新版字庫至本地緩存…');
    if (!(await saveDictionaryCache(next, baseRes.data, extraRes.data, extraRes.extraSig))) {
        throw new Error('字庫已下載，但寫入本地緩存失敗（儲存空間不足或已有更新版本）');
    }
    stagedDictionaryRelease = toDictionaryMeta({ ...next, hasExtra: true }, Date.now());
    return stagedDictionaryRelease;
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
    if (!isNewerDictionaryRelease(source, release)) {
        source.checkedAt = Date.now();
        if (isSameDictionaryRelease(source, release)) source.files ||= release.files;
        await withDictionaryCacheLock(() => saveDictionaryState(source));
        if (currentDictionarySource?.cacheName === source.cacheName) {
            currentDictionarySource.checkedAt = Date.now();
        }
        return;
    }
    await downloadAndStageDictionary(release);
    showUpdateNotification('dict');
}

function formatUpdateError(error) {
    if (!error) return '未知錯誤';
    if (error.name === 'AbortError') return '請求超時，請檢查網絡連接';
    if (error instanceof TypeError) {
        return navigator.onLine === false
            ? '目前處於離線狀態，請連網後重試'
            : '網絡連接失敗，請確認已連網後重試';
    }
    return error.message || String(error);
}

function sendSwMessage(worker, payload, timeoutMs = 15000) {
    if (!worker) return Promise.reject(new Error('Service Worker尚未就緒'));
    return new Promise((resolve, reject) => {
        const channel = new MessageChannel();
        const timer = setTimeout(() => {
            channel.port1.onmessage = null;
            reject(new Error('頁面緩存服務回應超時'));
        }, timeoutMs);
        channel.port1.onmessage = event => {
            clearTimeout(timer);
            resolve(event.data);
        };
        try {
            worker.postMessage(payload, [channel.port2]);
        } catch (err) {
            clearTimeout(timer);
            reject(err);
        }
    });
}

function waitForSwActivation(worker, timeoutMs = 20000) {
    if (!worker) return Promise.resolve(false);
    if (worker.state === 'activated') return Promise.resolve(true);
    if (worker.state === 'redundant') return Promise.reject(new Error('新版頁面安裝失敗，請檢查網絡連線'));

    return new Promise((resolve, reject) => {
        const cleanup = () => {
            clearTimeout(timer);
            worker.removeEventListener('statechange', onStateChange);
        };
        const timer = setTimeout(() => {
            cleanup();
            reject(new Error('新版頁面安裝超時，請檢查網絡連線'));
        }, timeoutMs);
        const onStateChange = () => {
            if (worker.state === 'installed') {
                sendSwMessage(worker, { type: 'SKIP_WAITING' }, 1500).catch(() => {});
            } else if (worker.state === 'activated') {
                cleanup();
                resolve(true);
            } else if (worker.state === 'redundant') {
                cleanup();
                reject(new Error('新版頁面安裝失敗，請檢查網絡連線'));
            }
        };
        worker.addEventListener('statechange', onStateChange);
        if (worker.state === 'installed') onStateChange();
    });
}

async function reloadWithPageUpdate() {
    const waiting = swRegistration?.waiting;
    if (waiting) {
        try {
            await waitForSwActivation(waiting);
        } catch (error) {
            showFloatingNotice(error.message, { isError: true });
            return;
        }
    }
    location.reload();
}

async function pullShellUpdate(onProgress = () => {}) {
    const markPageUpdated = message => {
        showUpdateNotification('page', { forceShow: true });
        return { updated: true, message };
    };
    const fetchShellFallback = async (progressMsg, message) => {
        onProgress(progressMsg);
        await Promise.all(SHELL_FALLBACK_URLS.map(async url => {
            const resp = await fetchWithTimeout(url, { cache: 'reload' }, DICT_STALL_TIMEOUT);
            if (!resp.ok) throw new Error(`拉取${url}失敗：${resp.status}`);
            await resp.arrayBuffer();
        }));
        return { updated: false, fallbackReload: true, message };
    };

    if (IS_LOCALHOST || !('serviceWorker' in navigator)) {
        return fetchShellFallback(
            '正在重新請求頁面資源…',
            IS_LOCALHOST ? '本機模式未啟用離線緩存，已重新拉取頁面資源' : '瀏覽器未啟用離線緩存，已重新拉取頁面資源'
        );
    }

    onProgress('正在檢查頁面更新…');
    let reg = swRegistration || await navigator.serviceWorker.getRegistration('./');
    if (!reg) {
        reg = await navigator.serviceWorker.register('sw.js', { scope: './', updateViaCache: 'none' });
        swRegistration = reg;
    }

    const prevActive = reg.active;
    let discoveredWorker = null;
    const onUpdateFound = () => { discoveredWorker = reg.installing; };
    reg.addEventListener('updatefound', onUpdateFound);
    try {
        await reg.update();
    } finally {
        reg.removeEventListener('updatefound', onUpdateFound);
    }

    const incoming = discoveredWorker || reg.installing || reg.waiting ||
        (reg.active && prevActive && reg.active !== prevActive ? reg.active : null);

    if (incoming) {
        onProgress('發現新版頁面，正在下載…');
        await waitForSwActivation(incoming);
        if (!prevActive) return { updated: false, message: '頁面離線緩存已就緒，目前為最新版本' };
        return markPageUpdated('頁面已更新，重新載入即可使用');
    }

    const activeWorker = reg.active || navigator.serviceWorker.controller;
    if (activeWorker && await sendSwMessage(activeWorker, { type: 'GET_APP_INFO' }, 1500).then(r => Boolean(r?.ok), () => false)) {
        onProgress('正在校驗並拉取頁面資源…');
        const res = await sendSwMessage(activeWorker, { type: 'REFRESH_SHELL' }, 25000);
        if (!res?.ok) throw new Error(res?.error || '頁面緩存更新失敗');
        if (res.changed || pendingUpdateKinds.has('page')) {
            return markPageUpdated('頁面已拉取最新版本，重新載入即可使用');
        }
        return { updated: false, message: '頁面已是最新' };
    }

    return fetchShellFallback('正在重新拉取頁面核心資源…', '已重新拉取頁面資源，重新載入即可生效');
}

async function pullDictionaryUpdate(onProgress = () => {}) {
    if (dictionaryLoading) throw new Error('字庫正在初始化加載中，請稍候再試');

    if (!dictionaryReady) {
        onProgress('正在重新加載基礎字庫…');
        await initDictionary();
        if (!dictionaryReady) throw new Error('基礎字庫加載失敗，請檢查網絡後重試');
    }

    const notifyStaged = (message = `新版字庫（${formatReleaseShort(stagedDictionaryRelease)}）已下載至本地，重新載入即可使用`) => {
        showUpdateNotification('dict', { forceShow: true });
        return { updated: true, message };
    };

    if (dictionaryRefreshPromise) {
        onProgress('正在等待背景字庫檢查完成…');
        await dictionaryRefreshPromise;
        if (stagedDictionaryRelease) return notifyStaged();
    }

    const run = async () => {
        onProgress('正在檢查字庫版本…');
        const release = await fetchDictionaryVersion({ bypassCache: true });
        const baseline = stagedDictionaryRelease || currentDictionarySource;

        if (!isNewerDictionaryRelease(baseline, release)) {
            if (!extraLoaded && !stagedDictionaryRelease) {
                onProgress('正在補齊擴展釋義數據…');
                await ensureExtraLoaded({ forceRetry: true, silent: true });
                if (!extraLoaded) throw new Error('擴展釋義數據加載失敗，請檢查網絡後重試');
                return { updated: false, message: `擴展釋義已加載完成（${formatReleaseShort(release)}）` };
            }
            if (currentDictionarySource && 'caches' in window && !stagedDictionaryRelease) {
                currentDictionarySource.checkedAt = Date.now();
                if (isSameDictionaryRelease(currentDictionarySource, release)) currentDictionarySource.files ||= release.files;
                await withDictionaryCacheLock(() => saveDictionaryState(currentDictionarySource));
            }
            if (stagedDictionaryRelease) return notifyStaged();
            return { updated: false, message: `字庫已是最新（${formatReleaseShort(release)}）` };
        }

        if (!('caches' in window)) {
            return notifyStaged(`偵測到新版字庫（${formatReleaseShort(release)}），重新載入即可取得`);
        }

        onProgress(`發現新版字庫（${formatReleaseShort(release)}），正在下載…`);
        const staged = await downloadAndStageDictionary(release, onProgress);
        return notifyStaged(`字庫已更新至${formatReleaseShort(staged)}，重新載入即可使用`);
    };

    const promise = run();
    dictionaryRefreshPromise = promise.catch(() => {});
    try {
        return await promise;
    } finally {
        dictionaryRefreshPromise = null;
    }
}

async function checkForUpdates() {
    if (manualUpdateBusy) return;
    manualUpdateBusy = true;
    syncUpdateButton();

    const progress = msg => showFloatingNotice(msg, { duration: 0 });
    const tryRun = fn => fn().then(res => ({ res }), err => ({ err }));

    try {
        const { res: shellRes, err: shellErr } = await tryRun(() => pullShellUpdate(msg => progress(`頁面：${msg}`)));
        const { res: dictRes, err: dictErr } = await tryRun(() => pullDictionaryUpdate(msg => progress(`字庫：${msg}`)));

        const hasUpdated = Boolean(shellRes?.updated || dictRes?.updated);
        const hasError = Boolean(shellErr || dictErr);
        let msg;
        if (shellErr && dictErr) {
            msg = `檢查失敗：頁面（${formatUpdateError(shellErr)}）；字庫（${formatUpdateError(dictErr)}）`;
        } else if (shellErr) {
            msg = `頁面拉取失敗（${formatUpdateError(shellErr)}）；${dictRes.message}`;
        } else if (dictErr) {
            msg = `${shellRes.message}；字庫拉取失敗（${formatUpdateError(dictErr)}）`;
        } else if (shellRes.updated && dictRes.updated) {
            msg = '頁面與字庫均已更新，請重新載入以套用';
        } else if (shellRes.updated || dictRes.updated || shellRes.fallbackReload) {
            msg = `${shellRes.message}；${dictRes.message}`;
        } else {
            msg = `頁面與字庫均爲最新（字庫 ${formatReleaseShort(currentDictionarySource)}）`;
        }
        showFloatingNotice(msg, { isError: hasError && !hasUpdated, duration: hasError ? 4500 : 3200 });
    } finally {
        manualUpdateBusy = false;
        syncUpdateButton();
    }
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

const ICON_COPY = '<svg class="icon-inline copy-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5.5" y="5.5" width="8" height="8" rx="1.2"/><path d="M10.5 5.5V3.7a1.2 1.2 0 0 0-1.2-1.2H3.7A1.2 1.2 0 0 0 2.5 3.7v5.6a1.2 1.2 0 0 0 1.2 1.2h1.8"/></svg>';
const ICON_COPY_OK = '<svg class="icon-inline copy-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.2 8.4l3.1 3.1L12.8 4.9"/></svg>';
const ICON_CLOSE = '<svg class="icon-inline" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>';
const ICON_BACK = '<svg class="icon-inline" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13 8H3.5M7.5 4L3.5 8l4 4"/></svg>';
const ICON_COPY_FAIL = '<svg class="icon-inline copy-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>';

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

    // 反饋只換圖標與顏色，文字保持不變，按鈕寬度因此恆定，不會推動旁邊的元素。
    if (!('origAria' in btnElement.dataset)) btnElement.dataset.origAria = btnElement.getAttribute('aria-label') || '';
    if (btnElement._copyTimer) clearTimeout(btnElement._copyTimer);
    btnElement.classList.remove('is-copied', 'is-copy-failed');
    btnElement.classList.add(copied ? 'is-copied' : 'is-copy-failed');
    btnElement.setAttribute('aria-label', copied ? '已複製' : '複製失敗');
    const feedbackIcon = btnElement.querySelector('.copy-ico');
    if (feedbackIcon) feedbackIcon.outerHTML = copied ? ICON_COPY_OK : ICON_COPY_FAIL;
    btnElement._copyTimer = setTimeout(() => {
        btnElement.classList.remove('is-copied', 'is-copy-failed');
        const restoreIcon = btnElement.querySelector('.copy-ico');
        if (restoreIcon) restoreIcon.outerHTML = ICON_COPY;
        if (btnElement.dataset.origAria) btnElement.setAttribute('aria-label', btnElement.dataset.origAria);
        else btnElement.removeAttribute('aria-label');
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

function isExportIncludedNode(node) {
    return !(node instanceof Element) || (
        !node.hidden &&
        !EXPORT_EXCLUDED_CLASSES.some(cls => node.classList.contains(cls))
    );
}

// SVG 經 <img> 渲染時，<button> 的內容不跟隨 CSS 行內布局繪製，會被單獨畫到別處，
// 使行內按鈕（如注釋中的 .brace-link）各自佔據一行、段落間距被撐大。導出期間改用 <span> 頂替。
function swapExportButtons(card, keepBtn = null) {
    const swapped = [];
    card.querySelectorAll('button').forEach(btn => {
        if (btn === keepBtn || !isExportIncludedNode(btn)) return;
        const span = document.createElement('span');
        for (const { name, value } of btn.attributes) {
            if (name !== 'type') span.setAttribute(name, value);
        }
        span.innerHTML = btn.innerHTML;
        btn.replaceWith(span);
        swapped.push([btn, span]);
    });
    return () => swapped.forEach(([btn, span]) => { if (span.isConnected) span.replaceWith(btn); });
}

function collectExportCodePoints(root) {
    const cps = new Set();
    const walk = node => {
        if (!node) return;
        if (node.nodeType === Node.TEXT_NODE) {
            const text = node.nodeValue || '';
            for (const ch of text) {
                const cp = ch.codePointAt(0);
                if (cp > 0x20) cps.add(cp);
            }
            return;
        }
        if (node.nodeType !== Node.ELEMENT_NODE || !isExportIncludedNode(node)) return;
        for (let child = node.firstChild; child; child = child.nextSibling) walk(child);
    };
    walk(root);
    return Uint32Array.from(cps).sort();
}

function parseUnicodeRangeList(rangeStr) {
    if (!rangeStr || !rangeStr.trim()) return [[0, 0x10ffff]];
    const ranges = [];
    for (const part of rangeStr.split(',')) {
        const tok = part.trim().replace(/^u\+/i, '');
        if (!tok) continue;
        if (tok.includes('?')) {
            const lo = parseInt(tok.replace(/\?/g, '0'), 16);
            const hi = parseInt(tok.replace(/\?/g, 'f'), 16);
            if (Number.isFinite(lo) && Number.isFinite(hi) && lo <= hi) ranges.push([lo, hi]);
        } else if (tok.includes('-')) {
            const [a, b] = tok.split('-');
            const lo = parseInt(a, 16);
            const hi = parseInt(b, 16);
            if (Number.isFinite(lo) && Number.isFinite(hi) && lo <= hi) ranges.push([lo, hi]);
        } else {
            const cp = parseInt(tok, 16);
            if (Number.isFinite(cp)) ranges.push([cp, cp]);
        }
    }
    return ranges.length ? ranges : [[0, 0x10ffff]];
}

function sortedCpsIntersectRanges(sortedCps, ranges) {
    if (!sortedCps.length) return false;
    for (let i = 0; i < ranges.length; i++) {
        const [lo, hi] = ranges[i];
        let l = 0;
        let r = sortedCps.length;
        while (l < r) {
            const mid = (l + r) >>> 1;
            if (sortedCps[mid] < lo) l = mid + 1;
            else r = mid;
        }
        if (l < sortedCps.length && sortedCps[l] <= hi) return true;
    }
    return false;
}

function parseFontFaceRulesFromSheet(sheet) {
    if (parsedSheetFontRules.has(sheet)) return parsedSheetFontRules.get(sheet);
    let cssRules;
    try {
        cssRules = sheet.cssRules;
    } catch (_e) {
        return null;
    }
    if (!cssRules) return null;

    const baseHref = sheet.href || document.baseURI;
    const urlRe = /url\(\s*(['"]?)([^'")]+)\1\s*\)/g;
    const parsed = [];
    for (let i = 0; i < cssRules.length; i++) {
        const rule = cssRules[i];
        if (rule.type !== CSSRule.FONT_FACE_RULE) continue;
        const srcProp = rule.style.getPropertyValue('src') || '';
        urlRe.lastIndex = 0;
        let chosenRaw = null;
        let match;
        while ((match = urlRe.exec(srcProp)) !== null) {
            if (!chosenRaw || /\.woff2(?:$|\?)/i.test(match[2])) chosenRaw = match[2];
        }
        if (!chosenRaw) continue;
        let resolvedUrl;
        try {
            resolvedUrl = new URL(chosenRaw, baseHref).href;
        } catch (_e) {
            continue;
        }
        parsed.push({
            cssText: rule.cssText,
            family: rule.style.fontFamily,
            weight: rule.style.getPropertyValue('font-weight') || 'normal',
            fontStyle: rule.style.getPropertyValue('font-style') || 'normal',
            stretch: rule.style.getPropertyValue('font-stretch') || 'normal',
            unicodeRange: rule.style.getPropertyValue('unicode-range') || 'U+0-10FFFF',
            rawUrl: chosenRaw,
            resolvedUrl,
            ranges: parseUnicodeRangeList(rule.style.getPropertyValue('unicode-range')),
        });
    }
    parsedSheetFontRules.set(sheet, parsed);
    return parsed;
}

function raceWithSignalAndTimeout(promise, timeoutMs, signal, timeoutMessage) {
    if (signal?.aborted) return Promise.reject(createAbortError(signal.reason));
    return new Promise((resolve, reject) => {
        const onAbort = () => {
            cleanup();
            reject(createAbortError(signal.reason));
        };
        const timer = timeoutMs > 0 ? window.setTimeout(() => {
            cleanup();
            const err = new Error(timeoutMessage || '操作超時');
            err.code = 'EXPORT_TIMEOUT';
            reject(err);
        }, timeoutMs) : null;
        const cleanup = () => {
            if (timer != null) window.clearTimeout(timer);
            signal?.removeEventListener('abort', onAbort);
        };
        signal?.addEventListener('abort', onAbort, { once: true });
        promise.then(
            val => { cleanup(); resolve(val); },
            err => { cleanup(); reject(err); }
        );
    });
}

function createAbortError(reason) {
    const err = new Error(reason === 'USER_CANCEL' ? '已取消導出' : '導出已中止');
    err.name = 'AbortError';
    err.reason = reason;
    return err;
}

function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onloadend = () => (typeof reader.result === 'string' ? resolve(reader.result) : reject(new Error('字體編碼失敗')));
        reader.onerror = () => reject(reader.error || new Error('字體讀取失敗'));
        reader.readAsDataURL(blob);
    });
}

async function fetchFontSliceDataUrl(url, signal, deadlineTs) {
    if (fontSliceDataCache.has(url)) return fontSliceDataCache.get(url);
    if (url.startsWith('data:')) return url;

    const candidates = [url];
    if (url.startsWith('https://cdn.jsdelivr.net/npm/')) {
        candidates.push(url.replace('https://cdn.jsdelivr.net/npm/', 'https://unpkg.com/'));
    }

    let lastErr = null;
    for (const targetUrl of candidates) {
        if (signal?.aborted) throw createAbortError(signal.reason);
        const remaining = deadlineTs - Date.now();
        if (remaining <= 150) break;
        const controller = new AbortController();
        const onParentAbort = () => controller.abort(signal.reason);
        signal?.addEventListener('abort', onParentAbort, { once: true });
        const timer = window.setTimeout(() => controller.abort('SLICE_TIMEOUT'), Math.min(EXPORT_SLICE_TIMEOUT, remaining));
        try {
            const resp = await fetch(targetUrl, { signal: controller.signal, credentials: 'omit', cache: 'force-cache' });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const blob = await resp.blob();
            const typedBlob = blob.type ? blob : new Blob([blob], { type: 'font/woff2' });
            const dataUrl = await blobToDataUrl(typedBlob);
            fontSliceDataCache.set(url, dataUrl);
            return dataUrl;
        } catch (err) {
            lastErr = err;
            if (signal?.aborted) throw createAbortError(signal.reason);
        } finally {
            window.clearTimeout(timer);
            signal?.removeEventListener('abort', onParentAbort);
        }
    }
    throw lastErr || new Error('字體分片加載超時');
}

async function buildSubsetFontEmbedCSS(card, signal) {
    const normalize = family => family.replace(/^["']|["']$/g, '');
    const usage = new Map();
    const charLocations = new Map();
    const collect = node => {
        if (node.nodeType === Node.TEXT_NODE && node.nodeValue.trim()) {
            const family = getComputedStyle(node.parentElement).fontFamily;
            const families = family.split(',').map(s => normalize(s.trim())).filter(Boolean);
            for (const name of families) {
                if (!usage.has(name)) {
                    usage.set(name, new Set());
                    charLocations.set(name, new Map());
                }
            }
            let offset = 0;
            for (const ch of node.nodeValue) {
                const cp = ch.codePointAt(0);
                const len = ch.length;
                const visible = cp > 0x20 && !/\s/.test(ch);
                for (const name of families) {
                    usage.get(name).add(cp);
                    if (visible && !charLocations.get(name).has(cp)) {
                        charLocations.get(name).set(cp, { node, offset, length: len });
                    }
                }
                offset += len;
            }
        } else if (node.nodeType === Node.ELEMENT_NODE && isExportIncludedNode(node)) {
            node.childNodes.forEach(collect);
        }
    };
    collect(card);

    const sortedUsage = new Map();
    for (const [name, cps] of usage) sortedUsage.set(name, Uint32Array.from(cps).sort());

    const allRules = [];
    for (const sheet of Array.from(document.styleSheets || [])) {
        const rules = parseFontFaceRulesFromSheet(sheet);
        if (rules?.length) allRules.push(...rules);
    }

    const loadedFaces = Array.from(document.fonts || []).filter(face => face.status === 'loaded');
    const matched = allRules.filter(rule => {
        const fam = normalize(rule.family);
        const cps = sortedUsage.get(fam);
        return cps && sortedCpsIntersectRanges(cps, rule.ranges) &&
            loadedFaces.some(face => normalize(face.family) === fam &&
                face.weight === rule.weight && face.style === rule.fontStyle &&
                face.unicodeRange.replace(/\s/g, '').toUpperCase() === rule.unicodeRange.replace(/\s/g, '').toUpperCase());
    });
    const requiredFaces = loadedFaces.filter(face => {
        const cps = sortedUsage.get(normalize(face.family));
        return cps && sortedCpsIntersectRanges(cps, parseUnicodeRangeList(face.unicodeRange));
    });
    if (requiredFaces.some(face => !matched.some(rule => normalize(face.family) === normalize(rule.family) &&
        face.weight === rule.weight && face.style === rule.fontStyle))) {
        throw new Error('無法讀取網頁正在使用的字體來源，請稍後重試');
    }
    if (!matched.length) return { css: '', probes: [] };

    const probes = [];
    for (const rule of matched) {
        const locs = charLocations.get(normalize(rule.family));
        if (!locs) continue;
        let fallback = null;
        let chosen = null;
        for (const [cp, loc] of locs) {
            if (!sortedCpsIntersectRanges([cp], rule.ranges)) continue;
            if (cp >= 0x3400 || (cp >= 0x30 && cp <= 0x39) || (cp >= 0x41 && cp <= 0x7a)) {
                chosen = loc;
                break;
            }
            if (!fallback) fallback = loc;
        }
        if (chosen || fallback) probes.push(chosen || fallback);
    }

    const deadlineTs = Date.now() + EXPORT_FONT_STAGE_TIMEOUT;
    const results = new Array(matched.length).fill('');
    let cursor = 0;

    const worker = async () => {
        while (cursor < matched.length) {
            if (signal?.aborted) throw createAbortError(signal.reason);
            const idx = cursor++;
            const rule = matched[idx];
            try {
                const dataUrl = await fetchFontSliceDataUrl(rule.resolvedUrl, signal, deadlineTs);
                const replaceRe = new RegExp(`url\\(\\s*(['"]?)(?:${escapeRegex(rule.rawUrl)}|${escapeRegex(rule.resolvedUrl)})\\1\\s*\\)`, 'g');
                const withData = rule.cssText.replace(replaceRe, `url("${dataUrl}")`);
                results[idx] = /font-display\s*:/i.test(withData)
                    ? withData.replace(/font-display:\s*[^;]+;/i, 'font-display: block;')
                    : withData.replace(/\}\s*$/, ' font-display: block; }');
            } catch (err) {
                if (signal?.aborted) throw err;
                throw new Error('無法準備網頁正在使用的字體，請檢查網絡後重試');
            }
        }
    };

    const workers = Array.from({ length: Math.min(EXPORT_SLICE_CONCURRENCY, matched.length) }, () => worker());
    const settled = await Promise.allSettled(workers);
    const failed = settled.find(result => result.status === 'rejected');
    if (failed) throw failed.reason;

    return {
        css: results.filter(Boolean).join('\n'),
        probes,
    };
}

function sleepWithSignal(ms, signal) {
    if (signal?.aborted) return Promise.reject(createAbortError(signal.reason));
    return new Promise((resolve, reject) => {
        const onAbort = () => {
            window.clearTimeout(timer);
            reject(createAbortError(signal.reason));
        };
        const timer = window.setTimeout(() => {
            signal?.removeEventListener('abort', onAbort);
            resolve();
        }, ms);
        signal?.addEventListener('abort', onAbort, { once: true });
    });
}

function measureExportProbeRects(card, probes, scaleX, scaleY, canvasWidth, canvasHeight) {
    if (!probes?.length) return [];
    const cardRect = card.getBoundingClientRect();
    if (!(cardRect.width > 0 && cardRect.height > 0)) return [];

    // Direct excluded flow children (e.g. .batch-passage-hint) are omitted from the cloned SVG,
    // shifting subsequent siblings upward by their height.
    const excludedDirectHeights = [];
    for (const child of card.children) {
        if (!isExportIncludedNode(child)) {
            const pos = getComputedStyle(child).position;
            if (pos !== 'absolute' && pos !== 'fixed') {
                const r = child.getBoundingClientRect();
                if (r.height > 0) excludedDirectHeights.push({ bottom: r.bottom, height: r.height });
            }
        }
    }

    const range = document.createRange();
    const rects = [];
    for (const probe of probes) {
        try {
            range.setStart(probe.node, probe.offset);
            range.setEnd(probe.node, probe.offset + probe.length);
            const r = range.getBoundingClientRect();
            if (!(r.width >= 2 && r.height >= 2)) continue;
            let shiftY = 0;
            for (const ex of excludedDirectHeights) {
                if (r.top >= ex.bottom - 1) shiftY += ex.height;
            }
            const x = Math.floor((r.left - cardRect.left) * scaleX);
            const y = Math.floor((r.top - cardRect.top - shiftY) * scaleY);
            const w = Math.ceil(r.width * scaleX);
            const h = Math.ceil(r.height * scaleY);
            if (x < 0 || y < 0 || x + w > canvasWidth || y + h > canvasHeight) continue;
            rects.push({ x, y, w, h });
        } catch (_e) {}
    }
    return rects;
}

function isExportProbeLit(ctx, rect) {
    const yPad = rect.h >= 12 ? Math.floor(rect.h * 0.15) : 0;
    const y0 = rect.y + yPad;
    const h = Math.max(1, rect.h - yPad * 2);
    const { data } = ctx.getImageData(rect.x, y0, rect.w, h);
    let minR = 255, maxR = 0, minG = 255, maxG = 0, minB = 255, maxB = 0;
    for (let i = 0; i < data.length; i += 4) {
        const r = data[i], g = data[i + 1], b = data[i + 2];
        if (r < minR) minR = r; if (r > maxR) maxR = r;
        if (g < minG) minG = g; if (g > maxG) maxG = g;
        if (b < minB) minB = b; if (b > maxB) maxB = b;
    }
    return (maxR - minR) + (maxG - minG) + (maxB - minB) > 45;
}

function hashCanvasPixels(data) {
    let h = 0x811c9dc5;
    for (let i = 0; i < data.length; i += 4) {
        h = Math.imul(h ^ (data[i] | (data[i + 1] << 8) | (data[i + 2] << 16)), 0x01000193) >>> 0;
    }
    return h;
}

async function renderExportPng(htmlToImage, card, options, fonts, signal) {
    if (!fonts.css) return htmlToImage.toPng(card, options);

    const uri = await htmlToImage.toSvg(card, options);
    if (signal?.aborted) throw createAbortError(signal.reason);

    const image = new Image();
    image.src = uri;
    await image.decode();
    if (signal?.aborted) throw createAbortError(signal.reason);

    const width = image.naturalWidth || Math.ceil(card.offsetWidth);
    const height = image.naturalHeight || Math.ceil(card.offsetHeight);
    const ratio = Math.min(options.pixelRatio, 16384 / width, 16384 / height);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width * ratio));
    canvas.height = Math.max(1, Math.round(height * ratio));
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    // Hash a compact downscaled thumbnail instead of reading back the full high-DPI canvas every poll.
    const thumbScale = Math.min(1, 256 / Math.max(canvas.width, canvas.height));
    const sampleCanvas = document.createElement('canvas');
    sampleCanvas.width = Math.max(1, Math.round(canvas.width * thumbScale));
    sampleCanvas.height = Math.max(1, Math.round(canvas.height * thumbScale));
    const sampleCtx = sampleCanvas.getContext('2d', { willReadFrequently: true });

    const cardRect = card.getBoundingClientRect();
    const probeRects = measureExportProbeRects(
        card,
        fonts.probes,
        cardRect.width > 0 ? canvas.width / cardRect.width : ratio,
        cardRect.height > 0 ? canvas.height / cardRect.height : ratio,
        canvas.width,
        canvas.height
    );
    let pendingProbes = probeRects;

    const drawAndInspect = () => {
        ctx.fillStyle = options.backgroundColor;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        if (pendingProbes.length) {
            pendingProbes = pendingProbes.filter(rect => !isExportProbeLit(ctx, rect));
        }
        const litCount = probeRects.length - pendingProbes.length;
        sampleCtx.drawImage(canvas, 0, 0, sampleCanvas.width, sampleCanvas.height);
        const { data } = sampleCtx.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height);
        return { litCount, hash: hashCanvasPixels(data) };
    };

    // An <img> SVG decodes embedded @font-face WOFF2 slices lazily on first paint.
    // Poll until every embedded slice renders and consecutive frames stabilize.
    let { litCount, hash: prevHash } = drawAndInspect();
    let stableSince = Date.now();
    const deadline = Date.now() + 4000;

    while (Date.now() < deadline) {
        await sleepWithSignal(32, signal);
        const curr = drawAndInspect();
        litCount = curr.litCount;
        if (curr.hash === prevHash) {
            if (probeRects.length > 0 && litCount === probeRects.length) break;
            if (litCount > 0 && Date.now() - stableSince >= 300) break;
            if (probeRects.length === 0 && Date.now() - stableSince >= 120) break;
        } else {
            prevHash = curr.hash;
            stableSince = Date.now();
        }
    }

    // Safety fallback: never export blank text if embedded block-display fonts failed to decode.
    if (probeRects.length > 0 && litCount === 0) {
        return htmlToImage.toPng(card, {
            ...options,
            fontEmbedCSS: options.fontEmbedCSS.replace(/font-display:\s*block;/gi, 'font-display: swap;'),
        });
    }

    return canvas.toDataURL('image/png');
}

async function exportCard(card, triggerBtn = null) {
    const btn = triggerBtn || card?.querySelector('.export-btn');
    if (!card || !btn) return;

    if (btn._exportController) {
        btn._exportController.abort('USER_CANCEL');
        return;
    }
    if (btn.disabled) return;

    const controller = new AbortController();
    const { signal } = controller;
    btn._exportController = controller;

    const labelEl = btn.querySelector('.btn-label') || btn;
    if (!('origExportText' in btn.dataset)) btn.dataset.origExportText = labelEl.textContent;
    if (!('origExportTitle' in btn.dataset)) btn.dataset.origExportTitle = btn.title || '';
    if (btn._exportRestoreTimer) {
        window.clearTimeout(btn._exportRestoreTimer);
        btn._exportRestoreTimer = null;
    }

    const originalText = btn.dataset.origExportText;
    const scrollBody = card.querySelector('.batch-passage-body');
    const prevScrollTop = scrollBody ? scrollBody.scrollTop : 0;
    btn.classList.add('is-busy');
    btn.title = '點擊取消導出';
    labelEl.textContent = '準備中 (取消)';

    let finalLabel = '導出失敗';
    let restoreExportButtons = null;
    try {
        const htmlToImage = await raceWithSignalAndTimeout(
            loadImageExportLibrary(),
            IMAGE_EXPORT_TIMEOUT,
            signal,
            '圖片導出組件加載超時'
        );
        if (document.fonts?.ready) {
            await raceWithSignalAndTimeout(document.fonts.ready, EXPORT_FONT_WAIT_MS, signal, '').catch(err => {
                if (err?.name === 'AbortError') throw err;
            });
        }
        if (signal.aborted) throw createAbortError(signal.reason);

        labelEl.textContent = '導出中 (取消)';
        restoreExportButtons = swapExportButtons(card, btn);
        const exportFonts = await buildSubsetFontEmbedCSS(card, signal);
        const fontEmbedCSS = exportFonts.css;
        if (signal.aborted) throw createAbortError(signal.reason);

        const options = {
            pixelRatio: Math.min(2, window.devicePixelRatio || 1),
            backgroundColor: window.getComputedStyle(card).backgroundColor,
            cacheBust: false,
            fontEmbedCSS,
            skipFonts: !fontEmbedCSS,
            filter: isExportIncludedNode,
            style: { margin: '0', animation: 'none', transform: 'none', opacity: '1' },
        };

        card.classList.add('is-exporting');
        const dataUrl = await raceWithSignalAndTimeout(
            renderExportPng(htmlToImage, card, options, exportFonts, signal),
            IMAGE_EXPORT_TIMEOUT,
            signal,
            '圖片渲染超時'
        );
        if (signal.aborted) throw createAbortError(signal.reason);

        const zi = safeFileName(card.dataset.char, 'result-card');
        const phonetic = safeFileName(card.dataset.phonetic, '');
        const link = document.createElement('a');
        link.download = phonetic ? `pboc-${zi}-${phonetic}.png` : `pboc-${zi}.png`;
        link.href = dataUrl;
        document.body.appendChild(link);
        link.click();
        link.remove();

        finalLabel = '已儲存';
    } catch (error) {
        if (error?.name === 'AbortError' && error.reason === 'USER_CANCEL') {
            finalLabel = '已取消';
        } else {
            console.error('圖片導出失敗:', error);
            finalLabel = '導出失敗';
            if (error?.message) showFloatingNotice(`導出失敗：${error.message}`, { isError: true, duration: 3500 });
        }
    } finally {
        restoreExportButtons?.();
        restoreExportButtons = null;
        btn._exportController = null;
        btn.classList.remove('is-busy');
        btn.title = btn.dataset.origExportTitle || '';
        card.classList.remove('is-exporting');
        if (scrollBody) scrollBody.scrollTop = prevScrollTop;
        labelEl.textContent = finalLabel;
        btn.disabled = true;
        btn._exportRestoreTimer = window.setTimeout(() => {
            labelEl.textContent = originalText;
            btn.disabled = false;
            btn._exportRestoreTimer = null;
        }, finalLabel === '已取消' ? 900 : 1500);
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
    const assign = el => { if (el && el.value !== str) el.value = str; };
    if (all) {
        assign($('searchInput'));
        assign($('batchInput'));
    } else {
        assign(getActiveInput());
    }
    syncClearButton();
}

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
        wrap.removeAttribute('aria-valuenow');
        return;
    }
    wrap.hidden = false;
    const bar = wrap.firstElementChild;
    if (percent == null || !Number.isFinite(percent)) {
        wrap.classList.add('is-indeterminate');
        wrap.removeAttribute('aria-valuenow');
        if (bar) bar.style.width = '';
    } else {
        wrap.classList.remove('is-indeterminate');
        const value = Math.max(0, Math.min(100, percent));
        wrap.setAttribute('aria-valuenow', String(Math.round(value)));
        if (bar) bar.style.width = `${value}%`;
    }
}

function syncBatchCharCount() {
    const meta = $('batchInputMeta');
    const countEl = $('batchCharCount');
    const notice = $('batchLimitNotice');
    const isBatch = getSelectedMode() === 'batch';
    if (meta) meta.hidden = !isBatch;
    if (notice) notice.hidden = true;
    if (!isBatch || !countEl) return;
    const len = Array.from($('batchInput')?.value || '').length;
    countEl.textContent = `${len} / ${BATCH_MAX_LENGTH} 字`;
    countEl.classList.toggle('is-over-limit', len > BATCH_MAX_LENGTH);
    if (notice && len > BATCH_MAX_LENGTH) {
        notice.textContent = `超出字數限制，超出部分不會標音或導出`;
        notice.hidden = false;
    }
}

function syncClearButton() {
    const hasText = Boolean(getSearchInputValue().length);
    const clearBtn = $('clearSearchBtn');
    if (clearBtn) {
        clearBtn.hidden = !hasText;
        clearBtn.title = getSelectedMode() === 'batch' ? '清空輸入（可用Ctrl+Z恢復）' : '清空輸入(Esc)';
    }
    const sampleBtn = $('fillSampleBtn');
    const sampleWrap = $('fillSampleWrap');
    if (sampleBtn) {
        const def = MODE_DEFAULTS[getSelectedMode()] || MODE_DEFAULTS.default;
        sampleBtn.hidden = hasText;
        sampleBtn.disabled = !dictionaryReady;
        sampleBtn.title = def.tip;
        if (sampleWrap) {
            sampleWrap.hidden = hasText;
            // 禁用態按鈕不派發滑鼠事件，提示掛在外層容器上才顯示得出來。
            sampleWrap.title = dictionaryReady ? def.tip : '字庫加載完成後可用';
        }
    }
    const searchBtn = $('searchBtn');
    if (searchBtn) searchBtn.title = getSelectedMode() === 'batch' ? '查詢（Ctrl+Enter）' : '查詢（Enter）';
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

let searchInFlight = false;

function triggerUserSearch() {
    if (searchInFlight) return;
    if (!dictionaryReady) {
        if (getSearchInputValue().trim() || hasActiveFilters()) {
            pendingUserSearch = true;
            const btn = $('searchBtn');
            if (btn && btn.dataset.action === 'loading') btn.textContent = '待查詢…';
        }
        return;
    }
    if (extraLoadFailed && !extraLoaded) extraLoadFailed = false;
    pendingUserSearch = false;
    searchInFlight = true;
    try {
        searchDict(true, { recordHistory: true });
    } finally {
        searchInFlight = false;
    }
}

const getActiveFilterCount = () => Object.values(activeFilters).reduce((n, s) => n + s.size, 0);
const hasActiveFilters = () => getActiveFilterCount() > 0;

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
        return !PH_SCALAR_FILTERS.some(([dim]) => activeFilters[dim].size);
    }
    for (const [dim, prop] of PH_SCALAR_FILTERS) {
        if (activeFilters[dim].size && !activeFilters[dim].has(ph[prop])) return false;
    }
    return true;
}

function renderPhonologyFilterPanel() {
    const panel = $('phonologyFilterPanel');
    if (!panel) return;
    const hideFilter = getSelectedMode() === 'batch' || activePageView === 'syllable';
    const count = getActiveFilterCount();
    const btn = $('filterToggleBtn');
    const badge = $('filterCountBadge');
    if (btn) {
        btn.hidden = hideFilter;
        btn.classList.toggle('is-active', filterPanelOpen || count > 0);
        btn.classList.toggle('is-open', !hideFilter && filterPanelOpen);
        btn.setAttribute('aria-expanded', String(!hideFilter && filterPanelOpen));
    }
    if (badge) {
        badge.textContent = String(count);
        badge.hidden = count === 0;
    }

    panel.hidden = hideFilter || !filterPanelOpen;
    if (hideFilter || !filterPanelOpen) return;

    if (!panel.firstElementChild) {
        const rowsHtml = FILTER_GROUPS.map(group => `
            <div class="filter-group-row">
                <span class="filter-group-label">${escapeHtml(group.label)}</span>
                <div class="filter-pills-wrap">${group.options.map(opt =>
                    `<button type="button" class="filter-pill${opt.sub ? ' has-sub' : ''}" data-filter-dim="${escapeHtml(group.dim)}" data-filter-val="${escapeHtml(opt.value)}"><span class="filter-pill-main">${escapeHtml(opt.label)}</span>${opt.sub ? `<span class="filter-pill-sub">${escapeHtml(opt.sub)}</span>` : ''}</button>`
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
    const isWelcome = !isSyllable && !currentQuery && !_batchState && (!hasActiveFilters() || getSelectedMode() === 'batch');
    document.body.classList.toggle('is-syllable-view', isSyllable);
    for (const [id, active] of [['welcomeBtn', isWelcome], ['syllableTableBtn', isSyllable]]) {
        const el = $(id);
        if (!el) continue;
        el.classList.toggle('is-active', active);
        el.setAttribute('aria-pressed', String(active));
    }
    renderPhonologyFilterPanel();
    syncDocumentTitle();
}

function syncDocumentTitle() {
    let prefix = '';
    if (activePageView === 'syllable') prefix = '音節表';
    else if (currentQuery) prefix = currentMode === 'batch' ? '批量標音' : clipText(currentQuery, 24);
    else if (hasActiveFilters()) prefix = '音韻篩選';
    document.title = prefix ? `${prefix}｜PBOC 上古漢語查詢` : BASE_DOC_TITLE;
}

function resetPendingSearch() {
    isSampleQuery = false;
    pendingUserSearch = false;
    const btn = $('searchBtn');
    if (!dictionaryReady && btn?.dataset.action === 'loading') btn.textContent = '加載中…';
}

function showWelcomeState({ updateUrl = true, replaceUrl = false } = {}) {
    currentQuery = '';
    currentResults = [];
    _batchState = null;
    batchActiveRhymeKey = null;
    clearRegexError();
    if (updateUrl) updateSearchUrl({ replace: replaceUrl });
    syncNavButtons();
    renderWelcomePage(true);
}

function clearStaleSearchResults() {
    if (activePageView !== 'dict') return;
    const hadOutput = Boolean(currentQuery || _batchState || currentResults.length || !$('regexError')?.hidden);
    if (!hadOutput) return;
    if (!currentQuery && !_batchState && hasActiveFilters() && getSelectedMode() !== 'batch') return;
    resetPendingSearch();
    showWelcomeState({ updateUrl: false });
}

function resetToWelcome(focusInput = false) {
    activePageView = 'dict';
    resetPendingSearch();
    setSearchInputValue('', { all: true });
    clearAllFilters(false, true);
    showWelcomeState();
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

let savedDictScrollY = 0;

function openSyllableTableView(updateUrl = true) {
    if (activePageView === 'dict') savedDictScrollY = window.scrollY;
    activePageView = 'syllable';
    const historySection = $('searchHistory');
    if (historySection) { historySection.replaceChildren(); historySection.hidden = true; }
    clearRegexError();
    syncNavButtons();
    renderSyllableTable();
    if (updateUrl) updateSearchUrl();
    window.scrollTo(0, 0);
}

function returnToDictionaryView() {
    activePageView = 'dict';
    if (currentQuery || hasActiveFilters()) {
        searchDict(true, { keepPage: true, animate: false });
        if (savedDictScrollY > 0) window.scrollTo(0, savedDictScrollY);
    } else {
        showWelcomeState();
        getActiveInput()?.focus();
    }
}

function setSearchMode(mode) {
    const nextMode = Object.hasOwn(MODE_DEFAULTS, mode) ? mode : 'default';
    const radio = document.querySelector(`input[name="searchMode"][value="${nextMode}"]`);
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

function syncSearchModeUI() {
    const searchInput = $('searchInput');
    const batchInput = $('batchInput');
    const mode = getSelectedMode();
    if (!searchInput) return;
    const def = MODE_DEFAULTS[mode] || MODE_DEFAULTS.default;

    const isBatch = mode === 'batch';
    if (batchInput) {
        batchInput.hidden = !isBatch;
        searchInput.hidden = isBatch;
    }
    $('searchBox')?.classList.toggle('is-batch', isBatch);
    document.querySelector('.search-container')?.classList.toggle('is-batch', isBatch);

    if (dictionaryReady) {
        if (!isBatch) searchInput.placeholder = (NARROW_MQ?.matches && def.short) || def.placeholder;
        if (batchInput) batchInput.placeholder = MODE_DEFAULTS.batch.placeholder;
    }
    renderPhonologyFilterPanel();
    syncClearButton();
}

function updateSyllableState(patch) {
    Object.assign(syllableTableState, patch);
    renderSyllableTable();
}

function selectSyllableCell(key, { scrollInspector = false } = {}) {
    const nextKey = syllableTableState.activeCellKey === key ? null : key;
    syllableTableState.activeCellKey = nextKey;
    if (nextKey && !extraLoaded && !extraLoadFailed) {
        ensureExtraLoaded({ silent: true });
    }

    const resultsDiv = $('results');
    const slot = $('syllableInspectorSlot');
    if (resultsDiv && slot) {
        markActiveSyllableCell(resultsDiv);
        const { cells } = buildSyllableGrid();
        slot.innerHTML = renderSyllableInspector(nextKey ? cells.get(nextKey) : null);
    } else {
        renderSyllableTable();
    }
    if (scrollInspector && nextKey) {
        document.querySelector('.inspector-panel')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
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

function ensureBatchOccVisible(occIdx) {
    const charEl = document.querySelector(`.batch-passage-body .ruby-char[data-occ-idx="${occIdx}"]`);
    const drawerPanel = $('batchInspectorSlot')?.querySelector('.inspector-panel');
    if (!charEl || !drawerPanel) return;
    const charRect = charEl.getBoundingClientRect();
    const drawerTop = drawerPanel.getBoundingClientRect().top;
    const overlap = charRect.bottom - (drawerTop - 16);
    if (overlap <= 0) return;
    const body = charEl.closest('.batch-passage-body');
    if (body && body.scrollHeight > body.clientHeight) {
        const availScroll = body.scrollHeight - body.clientHeight - body.scrollTop;
        const bodyDelta = Math.min(overlap, Math.max(0, availScroll));
        if (bodyDelta > 0) body.scrollBy({ top: bodyDelta, behavior: 'smooth' });
        const remain = overlap - bodyDelta;
        if (remain > 0) window.scrollBy({ top: remain, behavior: 'smooth' });
    } else {
        window.scrollBy({ top: overlap, behavior: 'smooth' });
    }
}

function buildResizableBoxAttrs(key) {
    const h = batchBoxHeights[key];
    return Number.isFinite(h)
        ? { cls: ' is-user-sized', style: ` style="height:${Math.round(h)}px"` }
        : { cls: '', style: '' };
}

function renderResizeHandlesHtml(key, { bottomAnchored = false } = {}) {
    const vDir = bottomAnchored ? 'n' : 's';
    const cornerDir = bottomAnchored ? 'ne' : 'se';
    return `<span class="box-resize-edge is-v is-${vDir}" data-resize-box="${key}" title="上下拖動調整高度（雙擊恢復默認）" aria-hidden="true"></span>` +
        `<span class="box-resize-grip is-${cornerDir}" data-resize-box="${key}" title="上下拖動調整高度（雙擊恢復默認）" aria-hidden="true"></span>`;
}

function syncBatchInspectorPadding() {
    const container = document.querySelector('.batch-container');
    if (!container) return;
    const panel = $('batchInspectorSlot')?.hidden ? null : $('batchInspectorSlot')?.querySelector('.inspector-panel');
    if (panel) {
        container.classList.add('has-inspector');
        container.style.setProperty('--batch-insp-pad', `${Math.ceil(panel.getBoundingClientRect().height) + 24}px`);
    } else {
        container.classList.remove('has-inspector');
        container.style.removeProperty('--batch-insp-pad');
    }
}

function updateBatchInspectorSlot(slot, html, noAnim = false) {
    if (!slot) return;
    slot.hidden = !html;
    setSlotHtml(slot, html, noAnim);
    syncBatchInspectorPadding();
}

function toggleBatchOcc(occIdx) {
    if (!_batchState) return;
    const nextOcc = _batchState.activeOcc === occIdx ? null : occIdx;
    _batchState.activeOcc = nextOcc;
    if (nextOcc != null && !extraLoaded && !extraLoadFailed) {
        ensureExtraLoaded({ silent: true });
    }

    const slot = $('batchInspectorSlot');
    if (slot && updateBatchPassageDom(_batchState)) {
        const wasOpen = !slot.hidden && Boolean(slot.firstElementChild);
        const html = renderBatchInspector(_batchState);
        updateBatchInspectorSlot(slot, html, wasOpen);
        if (nextOcc != null && html) ensureBatchOccVisible(nextOcc);
    } else {
        renderBatchResults(_batchState.text);
    }
}

function refreshBatchSlotsInPlace({ updatePassage = false } = {}) {
    const rhymeSlot = $('batchRhymeSlot');
    const inspSlot = $('batchInspectorSlot');
    if (!rhymeSlot || !inspSlot || !document.querySelector('.batch-passage-body')) return false;
    const rhymeAnalysis = analyzeBatchRhymes(_batchState);
    if (batchActiveRhymeKey && !rhymeAnalysis?.groups.some(g => g.key === batchActiveRhymeKey)) {
        batchActiveRhymeKey = null;
    }
    _batchState.rhymeAnalysis = rhymeAnalysis;
    setSlotHtml(rhymeSlot, renderBatchRhymeSummary(rhymeAnalysis), true);
    if (updatePassage || _batchState.activeOcc != null) {
        updateBatchInspectorSlot(inspSlot, renderBatchInspector(_batchState), true);
    }
    if (updatePassage) updateBatchPassageDom(_batchState);
    return true;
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

    if (!refreshBatchSlotsInPlace({ updatePassage: true })) {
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
    if (hit('[data-return-to-search]')) return returnToDictionaryView();

    const copyBtn = hit('.copy-btn');
    if (copyBtn) return copyText(copyBtn.dataset.copyText || '', copyBtn);

    const searchBtn = hit('[data-exact-search], [data-char-search]');
    if (searchBtn) {
        const isExact = 'exactSearch' in searchBtn.dataset;
        applySearch((isExact ? searchBtn.dataset.exactSearch : searchBtn.dataset.charSearch) || '', isExact ? 'exact' : 'default', true);
        return;
    }

    if (hit('[data-clear-all-filters]')) return clearAllFilters(true);
    const retryModeBtn = hit('[data-retry-mode]');
    if (retryModeBtn) return applySearch(currentQuery, retryModeBtn.dataset.retryMode || 'default');
    const jumpBtn = hit('[data-jump-result]');
    if (jumpBtn) return jumpToResult(jumpBtn.dataset.jumpResult);
    if (hit('[data-retry-extra]')) {
        if (!dictionaryReady) return initDictionary();
        return ensureExtraLoaded({ forceRetry: true, silent: false });
    }

    const sylVGroup = hit('[data-syl-vgroup]');
    if (sylVGroup) return updateSyllableState({ vGroup: sylVGroup.dataset.sylVgroup || 'all', activeCellKey: null });
    const sylMed = hit('[data-syl-med]');
    if (sylMed) return updateSyllableState({ medial: sylMed.dataset.sylMed || 'all', activeCellKey: null });
    const sylMode = hit('[data-syl-mode]');
    if (sylMode) return updateSyllableState({ displayMode: sylMode.dataset.sylMode === 'ipa' ? 'ipa' : 'char' });
    if (hit('[data-syl-empty]')) return updateSyllableState({ hideEmpty: !syllableTableState.hideEmpty });
    const sylJump = hit('[data-syl-jump]');
    if (sylJump) return jumpToSyllableGroup(sylJump.dataset.sylJump);
    const sylCell = hit('[data-syl-cell]');
    if (sylCell) return selectSyllableCell(sylCell.dataset.sylCell, { scrollInspector: true });
    if (hit('[data-close-syl-inspector]')) return selectSyllableCell(syllableTableState.activeCellKey);

    const exportBtn = hit('.export-btn');
    if (exportBtn) return exportCard(exportBtn.closest('.result-card'));
    const batchExportBtn = hit('[data-batch-export]');
    if (batchExportBtn) return exportCard(document.querySelector('.batch-passage-card'), batchExportBtn);

    const pageBtn = hit('.pagination-pages button[data-page]');
    if (pageBtn && !pageBtn.disabled) return goToPage(pageBtn.dataset.page);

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

const welcomePage = $('welcomePage');

function renderWelcomePage(withHistory = false) {
    const resultsDiv = $('results');
    if (!resultsDiv || !welcomePage) return;

    welcomePage.hidden = false;
    resultsDiv.replaceChildren(welcomePage);
    announceResults('');
    if (withHistory) renderSearchHistory();
}

function scheduleIdleTask(fn, timeout = 800) {
    if (typeof window.requestIdleCallback === 'function') {
        window.requestIdleCallback(() => fn(), { timeout });
    } else {
        window.setTimeout(fn, 60);
    }
}

function activeViewNeedsExtra() {
    if (!dictionaryReady || extraLoaded) return false;
    if (activePageView === 'syllable') return Boolean(syllableTableState.activeCellKey);
    if (currentMode === 'batch') return Boolean(_batchState && _batchState.activeOcc != null);
    if (activeFilters.att.size > 0) return true;
    if ((currentMode === 'meaning' || currentMode === 'exact') && currentQuery) return true;
    return Boolean((currentQuery || hasActiveFilters()) && currentResults.length > 0);
}

function refreshViewAfterExtraStateChange() {
    if (activePageView === 'syllable') {
        const slot = $('syllableInspectorSlot');
        if (slot && syllableTableState.activeCellKey) {
            const { cells } = buildSyllableGrid();
            slot.innerHTML = renderSyllableInspector(cells.get(syllableTableState.activeCellKey) || null);
        }
        return;
    }
    if (currentMode === 'batch' && _batchState) {
        if (!refreshBatchSlotsInPlace()) renderBatchResults(_batchState.text);
        return;
    }
    if ((currentQuery || hasActiveFilters()) &&
        getSearchInputValue().trim() === currentQuery &&
        getSelectedMode() === currentMode) {
        const prevScrollY = window.scrollY;
        searchDict(false, { animate: false, keepPage: true });
        if (prevScrollY > 0) window.scrollTo(0, prevScrollY);
    }
}

async function reloadDictionaryPair(release, { silent = false } = {}) {
    if (!silent) showFloatingNotice(`偵測到字庫版本更新（${formatReleaseShort(release)}），正在同步整包…`, { duration: 0 });
    const { next, baseRes, extraRes } = await fetchDictionaryPair(release, {
        onProgress: silent ? null : msg => showFloatingNotice(msg, { duration: 0 }),
        downloadLabel: '同步最新字庫…',
        decodeLabel: '正在解析並校驗最新字庫…',
    });

    const merged = baseRes.data;
    extraRes.data.forEach((ext, i) => { Object.assign(merged[i], ext); });
    dictData = merged;
    buildBaseIndexes();
    extraLoaded = true;
    extraLoadFailed = false;
    updateDataUpdatedAt([baseRes.updatedAt, extraRes.updatedAt]);

    const saved = await saveDictionaryCache(next, merged, extraRes.data, extraRes.extraSig);
    currentDictionarySource = toDictionaryMeta({ ...next, hasExtra: true }, Date.now());
    stagedDictionaryRelease = null;
    if (pendingUpdateKinds.delete('dict')) {
        syncUpdateButton();
        if (!pendingUpdateKinds.size && $('updateBar')) $('updateBar').hidden = true;
    }
    next.responses.clear();

    if (activePageView === 'syllable') renderSyllableTable();
    else if (currentMode === 'batch' && _batchState) renderBatchResults(_batchState.text);
    else refreshViewAfterExtraStateChange();

    if (saved) {
        requestDictionaryPersistence();
        if (!silent) showFloatingNotice('字庫已同步至最新版本！', { duration: 1600 });
    } else if (!silent) {
        showFloatingNotice('字庫已載入，但無法保存至本地緩存', { isError: true, duration: 4000 });
    }
    return true;
}

function ensureExtraLoaded({ forceRetry = false, silent = false } = {}) {
    if (extraLoaded) return Promise.resolve(true);
    if (!dictionaryReady || !currentDictionarySource) return Promise.resolve(false);
    if (extraLoadPromise) return extraLoadPromise;
    if (extraLoadFailed && !forceRetry) return Promise.resolve(false);

    extraLoadFailed = false;
    const source = {
        ...currentDictionarySource,
        responses: new Map(),
    };
    const loadExtra = toast => loadGzJson(
        'extra.json.gz',
        source,
        toast ? (loaded, total) => showFloatingNotice(`下載釋義與注釋… ${formatProgress(loaded, total)}`, { duration: 0 }) : null,
        {
            inWorker: true,
            onDecodeStart: toast ? () => showFloatingNotice('正在解析釋義與注釋…', { duration: 0 }) : null,
        }
    );

    const run = async () => {
        try {
            if (stagedDictionaryRelease && !isSameDictionaryRelease(source, stagedDictionaryRelease)) {
                return await reloadDictionaryPair(stagedDictionaryRelease, { silent });
            }

            const cachedExtraResp = await (await openExistingCache(source.cacheName))?.match('extra.json.gz');
            if (cachedExtraResp) {
                source.responses.set('extra.json.gz', cachedExtraResp);
                (source.cachedUrls ||= new Set()).add('extra.json.gz');
            }

            if (!cachedExtraResp) {
                const latestCached = await readCachedDictionarySource();
                if (latestCached?.hasExtra && !isSameDictionaryRelease(source, latestCached)) {
                    latestCached.responses.clear();
                    return await reloadDictionaryPair(latestCached, { silent });
                }
            }

            const fromLocalCache = Boolean(cachedExtraResp);
            const showToast = !silent || !fromLocalCache;

            if (!fromLocalCache && (forceRetry || Date.now() - (source.networkVerifiedAt || 0) > 5000)) {
                const latest = await fetchDictionaryVersion({ bypassCache: true }).catch(() => null);
                if (latest) {
                    if (isNewerDictionaryRelease(source, latest)) {
                        return await reloadDictionaryPair(latest, { silent: false });
                    }
                    source.networkVerifiedAt = Date.now();
                    if (currentDictionarySource?.cacheName === source.cacheName) {
                        currentDictionarySource.networkVerifiedAt = source.networkVerifiedAt;
                    }
                }
            }

            if (showToast) {
                showFloatingNotice(fromLocalCache ? '讀取本地釋義與注釋…' : '下載釋義與注釋…', { duration: 0 });
            }

            let extraResult;
            let loadedFromCache = fromLocalCache;
            try {
                extraResult = await loadExtra(showToast);
                validateDictionaryPair(dictData, extraResult.data, source, extraResult.extraSig);
            } catch (err) {
                if (loadedFromCache && err?.code === 'DICT_MISMATCH') {
                    console.warn('本地擴展字庫無效，重新拉取:', err);
                    source.responses.delete('extra.json.gz');
                    loadedFromCache = false;
                    source.skipCacheUrls = new Set(['extra.json.gz']);
                    const latest = await fetchDictionaryVersion({ bypassCache: true }).catch(() => null);
                    if (latest && isNewerDictionaryRelease(source, latest)) {
                        return await reloadDictionaryPair(latest, { silent: false });
                    }
                    showFloatingNotice('重新下載釋義與注釋…', { duration: 0 });
                    extraResult = await loadExtra(true);
                    validateDictionaryPair(dictData, extraResult.data, source, extraResult.extraSig);
                } else if (err?.code === 'DICT_MISMATCH' && !loadedFromCache) {
                    const latest = await fetchDictionaryVersion({ bypassCache: true });
                    if (!isNewerDictionaryRelease(source, latest)) throw err;
                    return await reloadDictionaryPair(latest, { silent: false });
                } else {
                    throw err;
                }
            }

            const { data: extraData, extraSig, updatedAt: extraUpdatedAt } = extraResult;
            extraData.forEach((ext, i) => { Object.assign(dictData[i], ext); });
            exactIndexes.m.clear();
            dictData.forEach(item => addToIndex(exactIndexes.m, item.m, item));
            extraLoaded = true;
            extraLoadFailed = false;
            updateDataUpdatedAt([Date.parse(source.updatedAt), extraUpdatedAt]);

            const saved = loadedFromCache && source.pairVerified
                ? true : await saveDictionaryCache(source, dictData, extraData, extraSig);
            if (loadedFromCache && source.pairVerified) {
                await withDictionaryCacheLock(async () => {
                    const active = await readCachedDictionarySource();
                    if (active?.cacheName === source.cacheName) await cleanupOldDictCaches([source.cacheName]);
                });
            }
            currentDictionarySource = toDictionaryMeta(
                { ...source, hasExtra: Boolean(saved || loadedFromCache) },
                loadedFromCache ? source.checkedAt : Date.now()
            );
            source.responses.clear();

            refreshViewAfterExtraStateChange();

            if (!loadedFromCache) {
                if (!saved) {
                    showFloatingNotice('釋義已載入，但無法保存至本地緩存', { isError: true, duration: 4000 });
                } else {
                    requestDictionaryPersistence();
                    if (showToast) showFloatingNotice('釋義與注釋加載完成', { duration: 1200 });
                }
            } else if (showToast) {
                showFloatingNotice(null, { duration: 400 });
            }
            return true;
        } catch (error) {
            console.error('擴充字典加載錯誤:', error);
            extraLoadFailed = true;
            showFloatingNotice('釋義加載失敗，基礎查音仍可正常使用', { isError: true, duration: 4200 });
            refreshViewAfterExtraStateChange();
            return false;
        } finally {
            extraLoadPromise = null;
        }
    };

    extraLoadPromise = run();
    return extraLoadPromise;
}

async function initDictionary() {
    if (dictionaryLoading) return;
    if (dictionaryReady) {
        if (!extraLoaded) await ensureExtraLoaded({ forceRetry: true, silent: false });
        return;
    }
    dictionaryLoading = true;
    extraLoadFailed = false;
    const input = $('searchInput');
    const btn = $('searchBtn');
    const onBaseProgress = (loaded, total) => {
        input.placeholder = `下載基礎字庫… ${formatProgress(loaded, total)}`;
        setLoadProgress(total ? Math.round((loaded / total) * 100) : null);
    };

    try {
        btn.dataset.action = 'loading';
        btn.disabled = false;
        btn.textContent = pendingUserSearch ? '待查詢…' : '加載中…';
        input.placeholder = '讀取本地字庫…';
        setLoadProgress(null);

        let source = await getDictionarySource();
        input.placeholder = source.fromCache ? '讀取本地基礎字庫…' : '下載基礎字庫…';
        let baseResult;
        let reusableExtra = null;
        try {
            baseResult = await loadGzJson('base.json.gz', source, onBaseProgress);
            validateBaseData(baseResult.data, source);
        } catch (cacheErr) {
            if (!source.fromCache || cacheErr?.code !== 'DICT_MISMATCH') throw cacheErr;
            console.warn('本地基礎字庫無效，重新下載:', cacheErr);
            const previousSource = source;
            const release = await fetchDictionaryVersion({ bypassCache: true }).catch(() => toDictionaryMeta(previousSource));
            source = createDictionarySource(release);
            input.placeholder = '重新下載基礎字庫…';
            baseResult = await loadGzJson('base.json.gz', source, onBaseProgress);
            validateBaseData(baseResult.data, source);
            const cachedExtra = previousSource.responses.get('extra.json.gz');
            if (cachedExtra && isSameDictionaryRelease(previousSource, source)) {
                source.responses.set('extra.json.gz', cachedExtra);
                (source.cachedUrls ||= new Set()).add('extra.json.gz');
                const verified = previousSource.verifiedFiles?.['extra.json.gz'];
                if (verified) source.verifiedFiles['extra.json.gz'] = verified;
                try {
                    reusableExtra = await loadGzJson('extra.json.gz', source, null, { inWorker: true });
                    validateDictionaryPair(baseResult.data, reusableExtra.data, source, reusableExtra.extraSig);
                } catch (_error) {
                    reusableExtra = null;
                    source.responses.delete('extra.json.gz');
                }
            }
        }

        updateDataUpdatedAt([baseResult.updatedAt]);
        dictData = baseResult.data;
        buildBaseIndexes();
        dictionaryReady = true;

        const baseSaved = source.fromCache ? true : await saveDictionaryCache(
            source, dictData, reusableExtra?.data, reusableExtra?.extraSig
        );
        currentDictionarySource = toDictionaryMeta(
            { ...source, hasExtra: Boolean(source.hasExtra) },
            source.fromCache ? source.checkedAt : Date.now()
        );
        source.responses.clear();
        if (baseSaved) requestDictionaryPersistence();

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

        if (source.fromCache) {
            scheduleDictionaryCacheRefresh(currentDictionarySource);
        }

        if (source.hasExtra && activeViewNeedsExtra()) {
            scheduleIdleTask(() => ensureExtraLoaded({ silent: true }));
        } else if (!source.hasExtra) {
            // Persist both files after first use, even when no entry has been opened yet.
            scheduleIdleTask(() => ensureExtraLoaded({ silent: !activeViewNeedsExtra() }));
        }
    } catch (error) {
        console.error('基礎字典加載錯誤:', error);
        setLoadProgress(false);
        updateDataUpdatedAt([]);
        input.placeholder = '加載字典失敗，請檢查網絡';
        btn.textContent = '重試';
        btn.dataset.action = 'retry';
        btn.disabled = false;
    } finally {
        dictionaryLoading = false;
    }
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
        showWelcomeState({ updateUrl: false });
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
    cachedHighlightRe = terms.length ? new RegExp(terms.map(escapeRegex).join('|'), 'g') : null;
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
    try {
        const history = JSON.parse(readStorage(HISTORY_STORAGE_KEY, '[]'));
        return Array.isArray(history) ? history.filter(h =>
            h && typeof h.query === 'string' && h.query.trim() && Object.hasOwn(MODE_DEFAULTS, h.mode)
        ).slice(0, HISTORY_MAX) : [];
    } catch (_e) { return []; }
}

function updateSearchHistory(mutator, rerender = false) {
    writeStorage(HISTORY_STORAGE_KEY, JSON.stringify(mutator(readSearchHistory())));
    if (rerender) renderSearchHistory();
}

function renderSearchHistory() {
    const container = $('searchHistory');
    if (!container) return;
    const history = readSearchHistory();
    container.hidden = !history.length;
    if (!history.length) { container.replaceChildren(); return; }

    container.innerHTML = `
        <div class="search-history-header">
            <span class="search-history-title">最近查詢</span>
            <button class="btn-outline is-danger history-clear-btn" type="button">清空歷史</button>
        </div>
        <ul class="search-history-list">${history.map(h => {
            const safeQ = escapeHtml(h.query);
            const modeLabel = MODE_DEFAULTS[h.mode]?.label || h.mode;
            return `<li class="history-item" tabindex="0" data-query="${safeQ}" data-mode="${escapeHtml(h.mode)}">
                <span class="history-item-query" title="${safeQ}">${safeQ}</span>
                ${h.mode !== 'default' ? `<span class="history-item-mode">${escapeHtml(modeLabel)}</span>` : ''}
                <button class="history-item-delete" type="button" title="刪除" aria-label="刪除此條歷史"><svg class="icon-inline" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg></button>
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

function renderSelectControl(className, labelText, options, selectedValue, attr) {
    return `<label class="${className}">${labelText}<select data-${attr}>${options.map(({ value, label }) =>
        `<option value="${escapeHtml(String(value))}"${value === selectedValue ? ' selected' : ''}>${escapeHtml(label)}</option>`
    ).join('')}</select></label>`;
}

function createPaginationBar(total, position = 'top', includeOptions = position === 'top') {
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    const start = (currentPage - 1) * pageSize + 1;
    const end = Math.min(total, currentPage * pageSize);
    const bar = document.createElement('nav');
    bar.className = `pagination-bar ${position}`;
    bar.setAttribute('aria-label', '分頁導覽');

    const showSize = total > PAGE_SIZE_OPTIONS[0];
    const showSort = total > 1;
    const optionsHtml = includeOptions && (showSize || showSort)
        ? `<div class="pagination-options">${showSize ? renderSelectControl(
            'pagination-size', '每頁', PAGE_SIZE_OPTIONS.map(s => ({ value: s, label: `${s}條` })), pageSize, 'page-size'
        ) : ''}${showSort ? renderSelectControl('sort-select', '排序', SORT_OPTIONS, currentSort, 'sort-select') : ''}</div>`
        : '';

    let pagesHtml = '';
    if (totalPages > 1) {
        const pageBtn = (label, page, disabled = false, active = false, cls = '') =>
            `<button type="button"${cls ? ` class="${cls}"` : ''}${disabled ? ' disabled' : ''}${active ? ' aria-current="page"' : ` data-page="${page}"`}>${label}</button>`;
        let last = 0;
        const nums = pageWindow(currentPage, totalPages).map(page => {
            const gap = page - last > 1 ? '<span class="pagination-ellipsis">…</span>' : '';
            last = page;
            return gap + pageBtn(String(page), page, false, page === currentPage, page === currentPage ? 'is-active' : '');
        }).join('');
        pagesHtml = `<div class="pagination-pages">${
            pageBtn('首頁', 1, currentPage === 1, false, 'page-edge-btn') +
            pageBtn('上一頁', currentPage - 1, currentPage === 1) +
            nums +
            pageBtn('下一頁', currentPage + 1, currentPage === totalPages) +
            pageBtn('末頁', totalPages, currentPage === totalPages, false, 'page-edge-btn')
        }</div>`;
    }

    const summary = totalPages > 1
        ? `共<b>${total}</b>條<span class="pagination-sep" aria-hidden="true">·</span>第<b>${start}–${end}</b>條`
        : `共<b>${total}</b>條`;
    bar.innerHTML = `<div class="pagination-summary">${summary}</div>${optionsHtml}${pagesHtml}`;
    if (!optionsHtml && !pagesHtml) bar.classList.add('is-plain');
    if (pagesHtml) bar.classList.add('has-pages');
    return bar;
}

function createResultIndex(items, startIndex) {
    const nav = document.createElement('nav');
    nav.className = 'result-index';
    nav.setAttribute('aria-label', '本頁字頭索引');
    nav.innerHTML = `<span class="result-index-label" aria-hidden="true">本頁</span><div class="result-index-list">${items.map((it, i) => {
        const reading = [it.y, it.p].filter(Boolean).join(' / ');
        return `<button type="button" class="result-index-btn" data-jump-result="${startIndex + i}" title="${escapeHtml(reading ? `${it.z} ${reading}` : it.z || '')}">${escapeHtml(it.z || '？')}</button>`;
    }).join('')}</div>`;
    return nav;
}

function jumpToResult(index) {
    const card = document.getElementById(`result-${index}`);
    if (!card) return;
    const sticky = document.querySelector('.search-container');
    const stickyH = sticky && getComputedStyle(sticky).position === 'sticky' ? sticky.getBoundingClientRect().height : 0;
    card.style.scrollMarginTop = `${Math.ceil(stickyH) + 10}px`;
    const smooth = !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    card.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'start' });
    card.focus({ preventScroll: true });
    card.classList.remove('is-jump-target');
    void card.offsetWidth;
    card.classList.add('is-jump-target');
    card.addEventListener('animationend', () => card.classList.remove('is-jump-target'), { once: true });
}

function renderItemSectionsHtml(item) {
    let meaningsHtml;
    let meaningNote = '';
    if (item.d?.[1]?.length > 0) {
        meaningNote = item.d[0] ? `<span class="section-note">（${escapeHtml(item.d[0])}）</span>` : '';
        meaningsHtml = `<ol class="meanings-list">${item.d[1].map((m, i) =>
            `<li><span class="sense-num">${i + 1}</span><span class="meaning-text">${parseLinks(m, formatRichText)}</span></li>`
        ).join('')}</ol>`;
    } else if (!extraLoaded) {
        meaningsHtml = extraLoadFailed
            ? `<div class="empty-meaning is-failed"><span>釋義與注釋加載失敗</span><button type="button" class="btn-outline" data-retry-extra="true">重新加載</button></div>`
            : `<p class="empty-meaning is-loading">正在加載釋義與注釋…</p>`;
    } else {
        meaningsHtml = `<p class="empty-meaning">${item.n ? '暫無獨立義項（參見下方注釋）' : '暫無釋義'}</p>`;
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
    const enc = item.z ? encodeURIComponent(item.z) : '';
    const ziUrl = `https://zi.tools/zi/${enc}`;
    const rhymeUrl = `https://suzukish.sakura.ne.jp/search/xianqin/index.php?yunzi=${enc}`;

    let tags = '';
    if (item.a) tags += `<button class="tag xiesheng-tag" type="button" data-exact-search="${safeA}" title="點擊查找同諧聲域字">諧聲域：${safeA}</button>`;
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
                    ${item.y ? `<button class="copy-btn" type="button" data-copy-text="${safeY}" title="複製擬音">${ICON_COPY}<span class="btn-label">複製</span></button>` : ''}
                </div>
                <div class="phonetic-row">
                    <span class="phonetic-label">拼音</span>
                    <span class="pinyin-value">${safeP}</span>
                    ${item.p ? `<button class="copy-btn" type="button" data-copy-text="${safeP}" title="複製拼音">${ICON_COPY}<span class="btn-label">複製</span></button>` : ''}
                </div>
                ${item.m ? `
                <div class="phonetic-row">
                    <span class="phonetic-label">聲首</span>
                    <button class="initial-value initial-search" type="button" data-exact-search="${safeM}" title="點擊查找同聲首字">${safeM}</button>
                </div>` : ''}
            </div>
            <div class="char-banner-footer">
                ${tags ? `<div class="char-tags">${tags}</div>` : ''}
                <button class="export-btn" type="button" title="導出爲圖片"><svg class="icon-inline" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2"/><path d="M8 2.5v7.5M5 7l3 3 3-3"/></svg><span class="btn-label">導出</span></button>
            </div>
        </div>
        <div class="card-body">${renderItemSectionsHtml(item)}</div>`;
    return card;
}

function announceResults(text) {
    const el = $('resultsStatus');
    if (el) el.textContent = text;
}

function renderPaginatedResults(...args) {
    const resultsDiv = $('results');
    if (resultsDiv) resultsDiv.setAttribute('aria-busy', 'true');
    try {
        renderPaginatedResultsInner(...args);
    } finally {
        if (resultsDiv) resultsDiv.setAttribute('aria-busy', 'false');
    }
}

function renderPaginatedResultsInner(updateUrl = true, shouldScroll = false, { replaceUrl = false, animate = true } = {}) {
    const resultsDiv = $('results');
    resultsDiv.replaceChildren();
    if (!currentQuery && !hasActiveFilters()) {
        announceResults('');
        return;
    }

    if (!currentResults.length) {
        const queryTitle = currentQuery ? `未找到“${escapeHtml(currentQuery)}”的相關條目` : '未找到符合當前音韻篩選條件的條目';
        const subHint = currentQuery && CJK_RE.test(currentQuery)
            ? '本表按傳世繁體字頭收錄，若輸入簡體字請改用對應繁體重試；亦可切換搜索模式或放寬篩選條件'
            : '可嘗試調整關鍵字、切換搜索模式或放寬音韻篩選條件';
        const retryModes = !currentQuery ? []
            : currentMode === 'meaning' ? ['default']
                : [currentMode !== 'default' && 'default', CJK_RE.test(currentQuery) && 'meaning'].filter(Boolean);
        const retryLabels = { default: '改用默認模式查字頭', meaning: '在釋義與注釋中反查' };
        const actionsHtml = retryModes.map(m =>
            `<button type="button" class="btn-outline" data-retry-mode="${m}">${retryLabels[m]}</button>`
        ).join('') + (hasActiveFilters()
            ? `<button type="button" class="btn-outline is-danger" data-clear-all-filters="true">清除音韻篩選條件 (${getActiveFilterCount()})</button>`
            : '');
        resultsDiv.innerHTML = `<div class="no-result"><p class="no-result-title">${queryTitle}</p><p class="no-result-hint">${subHint}</p>${actionsHtml ? `<div class="no-result-actions">${actionsHtml}</div>` : ''}</div>`;
        announceResults(currentQuery ? `未找到“${currentQuery}”的相關條目` : '未找到符合當前音韻篩選條件的條目');
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
        return;
    }

    const sortedResults = sortResults(currentResults, currentSort);
    const totalPages = Math.max(1, Math.ceil(sortedResults.length / pageSize));
    currentPage = Math.min(Math.max(1, currentPage), totalPages);
    const startIndex = (currentPage - 1) * pageSize;
    const displayResults = sortedResults.slice(startIndex, startIndex + pageSize);

    resultsDiv.appendChild(createPaginationBar(sortedResults.length, 'top'));
    if (displayResults.length >= RESULT_INDEX_MIN) resultsDiv.appendChild(createResultIndex(displayResults, startIndex));
    const fragment = document.createDocumentFragment();
    displayResults.forEach((item, idx) => {
        const card = renderResultCard(item, idx, animate);
        card.id = `result-${startIndex + idx}`;
        card.tabIndex = -1;
        fragment.appendChild(card);
    });
    resultsDiv.appendChild(fragment);

    if (sortedResults.length > pageSize) {
        resultsDiv.appendChild(createPaginationBar(sortedResults.length, 'bottom', false));
    }

    announceResults(`找到${sortedResults.length}條，顯示第${startIndex + 1}–${startIndex + displayResults.length}條，第${currentPage}頁，共${totalPages}頁`);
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
    document.querySelector('.pagination-bar.top .pagination-pages button.is-active')?.focus({ preventScroll: true });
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
    currentMode = mode;
    if (!keepPage) currentPage = 1;

    const hasFilter = hasActiveFilters();
    if (!query && (!hasFilter || mode === 'batch')) {
        showWelcomeState({ updateUrl, replaceUrl });
        return;
    }

    const resultsDiv = $('results');
    const regexErrorDiv = $('regexError');
    currentQuery = query;
    currentResults = [];
    syncNavButtons();

    resultsDiv.replaceChildren();
    clearRegexError();

    const historySection = $('searchHistory');
    if (historySection) { historySection.replaceChildren(); historySection.hidden = true; }

    if (mode === 'batch') {
        renderBatchResults(query);
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
        return;
    }

    _batchState = null;
    batchActiveRhymeKey = null;
    const renderPendingExtra = (loadingHtml, failHtml = '') => {
        if (!extraLoadFailed) ensureExtraLoaded({ silent: false });
        resultsDiv.innerHTML = `<div class="no-result">${extraLoadFailed ? failHtml : loadingHtml}</div>`;
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
    };
    if (activeFilters.att.size > 0 && !extraLoaded) {
        return renderPendingExtra(
            '正在加載先秦韻例與釋義數據，請稍候…<br><span>加載完成後將自動顯示篩選結果</span>',
            '韻例與釋義數據加載失敗，暫無法篩選「先秦韻例」<br><span>請檢查網絡連線後重試，或先移除韻例篩選條件</span><br><button type="button" class="btn-outline is-danger no-result-reset-btn" data-retry-extra="true">重新加載擴展數據</button>'
        );
    }

    const finishOpts = { query, mode, updateUrl, replaceUrl, recordHistory, animate };
    let results = [];
    if (!query && hasFilter) {
        results = dictData.filter(itemMatchesPhonologyFilters);
    } else if (mode === 'meaning') {
        if (!extraLoaded) {
            return renderPendingExtra(
                `正在加載釋義與注釋索引，請稍候…<br><span>加載完成後將自動顯示“${escapeHtml(query)}”的反查結果</span>`,
                '釋義數據加載失敗，暫無法使用釋義反查<br><span>請檢查網絡連線後重試</span><br><button type="button" class="btn-outline is-danger no-result-reset-btn" data-retry-extra="true">重新加載釋義數據</button>'
            );
        }
        results = searchMeaningItems(parseMeaningTerms(query));
        if (hasFilter) results = results.filter(itemMatchesPhonologyFilters);
    } else {
        const regexMatch = query.match(/^\/(.+)\/([gimsuy]*)$/);
        const isRegexMode = mode === 'regex' || Boolean(regexMatch);
        const isExactMode = mode === 'exact' || (query.startsWith('"') && query.endsWith('"') && query.length > 2);

        if (isRegexMode) {
            const result = safeRegex(regexMatch ? regexMatch[1] : query, regexMatch ? regexMatch[2] : '');
            if (!result.ok) {
                regexErrorDiv.hidden = false;
                regexErrorDiv.textContent = result.msg;
                if (updateUrl) updateSearchUrl({ replace: true });
                return;
            }
            const testVal = v => { if (!v) return false; result.regex.lastIndex = 0; return result.regex.test(v); };
            results = dictData.filter(item => testVal(item.z) || testVal(item.y) || testVal(item.p) || testVal(item.a));
        } else if (isExactMode) {
            const exactStr = (query.startsWith('"') && query.endsWith('"')) ? query.slice(1, -1) : query;
            const seen = new Set();
            ALL_INDEX_KEYS.forEach(k => appendUnique(results, seen, exactIndexes[k].get(exactStr)));
            if (!extraLoaded && !extraLoadFailed) {
                if (!results.length) {
                    return renderPendingExtra(`正在加載擴展數據以檢索聲首與釋義，請稍候…<br><span>加載完成後將自動顯示“${escapeHtml(query)}”的精確匹配結果</span>`);
                }
                ensureExtraLoaded({ silent: false });
            }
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
    if (results.length > 0 && !extraLoaded && !extraLoadFailed) {
        ensureExtraLoaded({ silent: false });
    }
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
            return `<button type="button" class="syl-insp-char-card" data-char-search="${safeZ}" title="查閱“${safeZ}”完整條目">
                <span class="syl-insp-head">
                    <span class="syl-insp-char ${toneCls}">${safeZ}</span>
                    ${it.a ? `<span class="batch-reading-domain">${escapeHtml(it.a)}</span>` : ''}
                </span>
                <span class="batch-reading-meaning">${renderBatchReadingMeanings(it, { showRetryBtn: false })}</span>
            </button>`;
        }).join('');
        return `
            <div class="syl-insp-group">
                <div class="syl-insp-group-header">
                    <span class="syl-insp-tone-badge ${toneCls}">${escapeHtml(sg.tone)}聲</span>
                    <span class="insp-phonetic">${escapeHtml(sg.y)}</span>
                    <span class="insp-pinyin">${escapeHtml(sg.p)}</span>
                    <span class="syl-insp-count">共${sg.items.length}字</span>
                    <button type="button" class="btn-outline syl-insp-lookup-btn" data-exact-search="${escapeHtml(sg.y)}" title="在字典中查看擬音 ${escapeHtml(sg.y)} 的全部條目">在字典中查看</button>
                </div>
                <div class="syl-insp-chars">${charsHtml}</div>
            </div>`;
    }).join('');

    const extraStatusBtn = (!extraLoaded && extraLoadFailed)
        ? `<button type="button" class="btn-outline is-danger" data-retry-extra="true">重試加載釋義</button>`
        : (!extraLoaded ? `<span class="inspector-sub">正在加載釋義…</span>` : '');

    return `
        <div class="inspector-panel">
            <div class="panel-header">
                <div class="inspector-title">
                    <span class="panel-badge">音節格</span>
                    <strong class="syl-insp-coords">聲母 <span>${escapeHtml(cell.initial)}-</span><i aria-hidden="true">·</i>介音 <span>${escapeHtml(medDef?.label || '∅')}</span><i aria-hidden="true">·</i>韻基 <span>${escapeHtml(rowDef?.label || cell.tableRow)}</span></strong>
                    <span class="inspector-sub">共${sylGroups.length}小韻、${cell.items.length}條字音</span>
                </div>
                <div class="inspector-actions">
                    ${extraStatusBtn}
                    <button type="button" class="btn-outline inspector-close-btn" data-close-syl-inspector="true" title="關閉（Esc）" aria-label="關閉音節格詳情">${ICON_CLOSE}</button>
                </div>
            </div>
            <div class="syllable-inspector-body">${groupsHtml}</div>
        </div>`;
}

function syllableGridStateKey() {
    const { vGroup, medial, displayMode, hideEmpty } = syllableTableState;
    return `${vGroup}|${medial}|${displayMode}|${hideEmpty ? 1 : 0}`;
}

function updateSyllableSubtitle(totalSyllables, stats = null) {
    const subtitle = document.querySelector('.syllable-subtitle');
    if (!subtitle) return;
    const q = syllableTableState.search.trim();
    if (q && stats) {
        subtitle.innerHTML = stats.cellCount
            ? `匹配<b>${stats.cellCount}</b>格、<b>${stats.matchedItemCount}</b>條字音（全表共${totalSyllables}個音節）`
            : `未匹配到音節（全表共${totalSyllables}個音節）`;
    } else if ((syllableTableState.vGroup !== 'all' || syllableTableState.medial !== 'all') && stats) {
        subtitle.innerHTML = `當前顯示<b>${stats.cellCount}</b>格、<b>${stats.syllableCount}</b>個音節、<b>${stats.itemCount}</b>條字音（全表共${totalSyllables}個音節）`;
    } else {
        subtitle.innerHTML = `共<b>${totalSyllables}</b>個音節、<b>${dictData.length}</b>條字音`;
    }
}

function buildSyllableGridHtml(cells) {
    const { vGroup, medial, displayMode, search, hideEmpty } = syllableTableState;
    const q = search.trim().toLowerCase();

    const filteredRows = SYLLABLE_RHYME_ROWS.filter(r => vGroup === 'all' || r.vGroup === vGroup);
    const filteredMeds = MEDIAL_DEFS.filter(m => medial === 'all' || m.key === medial);
    const itemMatchesQ = it => Boolean(
        it._lcYP?.includes(q) || it.z?.toLowerCase().includes(q) || it.a?.toLowerCase().includes(q)
    );
    const matchCache = new Map();
    const cellMatchesSearch = cell => {
        if (!q) return true;
        let hit = matchCache.get(cell);
        if (hit === undefined) {
            hit = cell.items.some(itemMatchesQ);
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
        visibleInitials: g.initials.filter(init => !hideEmpty || activeInitialSet.has(init)),
    })).filter(g => g.visibleInitials.length > 0);
    const visibleInitials = visibleGroups.flatMap(g => g.visibleInitials);

    const renderCellInner = cell => TONE_LIST.map(([tone, cls]) => {
        if (displayMode === 'ipa') {
            const groups = cell.sylByTone[tone];
            if (!groups.length) return '';
            return `<div>${groups.map(sg => {
                const hit = q && sg.items.some(itemMatchesQ);
                return `<span class="syl-ipa-pill ${cls}${hit ? ' is-hit' : ''}">${escapeHtml(sg.y)}<small>(${sg.items.length})</small></span>`;
            }).join('')}</div>`;
        }
        const list = cell.byTone[tone];
        if (!list.length) return '';
        const chars = list.map(it => {
            const ch = escapeHtml(it.z);
            return (q && itemMatchesQ(it)) ? `<mark class="syl-hit">${ch}</mark>` : ch;
        }).join('');
        return `<div class="syl-tone-span ${cls}" title="${tone}聲（${escapeHtml(list[0]?.y || '')}）">${chars}</div>`;
    }).join('');

    let cellCount = 0;
    let syllableCount = 0;
    let itemCount = 0;
    let matchedItemCount = 0;
    let tbodyHtml = '';
    activeSubRows.forEach(({ rowDef, medRows }) => {
        medRows.forEach((medDef, mIdx) => {
            const leadCell = mIdx === 0
                ? `<th scope="rowgroup" class="syl-row-rime" rowspan="${medRows.length}">
                    <div class="syl-rime-main">${escapeHtml(rowDef.label)}</div>
                    <div class="syl-rime-note">${escapeHtml(rowDef.enterNote)}</div>
                   </th>`
                : '';
            const medCell = `<th scope="row" class="syl-row-med">${escapeHtml(medDef.label)}</th>`;

            const dataCells = visibleInitials.map(init => {
                const cellKey = `${rowDef.key}|${medDef.key}|${init}`;
                const cell = cells.get(cellKey);
                if (!cell || !cellMatchesSearch(cell)) return '<td class="syl-cell is-empty"></td>';
                cellCount++;
                syllableCount += cell.syllables.size;
                itemCount += cell.items.length;
                if (q) {
                    for (const it of cell.items) {
                        if (itemMatchesQ(it)) matchedItemCount++;
                    }
                }
                return `<td class="syl-cell" data-syl-cell="${escapeHtml(cellKey)}" tabindex="0" role="button" aria-pressed="${cellKey === syllableTableState.activeCellKey}" title="點擊查看${escapeHtml(init)}-${escapeHtml(medDef.code)}${escapeHtml(rowDef.label)}的小韻與釋義">${renderCellInner(cell)}</td>`;
            }).join('');

            tbodyHtml += `<tr class="syl-tr${mIdx === 0 ? ' is-group-start' : ''}">${leadCell}${medCell}${dataCells}</tr>`;
        });
    });

    const stats = { cellCount, syllableCount, itemCount, matchedItemCount };
    if (!visibleInitials.length || !tbodyHtml) {
        return { html: '<div class="no-result">當前篩選條件下無匹配音節</div>', stats };
    }

    const groupHeadersHtml = visibleGroups.map(g => `<th colspan="${g.visibleInitials.length}" data-syl-group-head="${escapeHtml(g.key)}"><span class="syl-group-label">${escapeHtml(g.label)}</span></th>`).join('');
    const initHeadersHtml = visibleInitials.map(init => `<th scope="col">${escapeHtml(init)}-</th>`).join('');
    const jumpBarHtml = visibleGroups.length > 1 ? `
        <div class="syl-jump-bar">
            <span class="syl-jump-label">聲母組：</span>
            <div class="syl-jump-btns">${visibleGroups.map(g =>
                `<button type="button" class="syl-jump-btn" data-syl-jump="${escapeHtml(g.key)}">${escapeHtml(g.label)}</button>`
            ).join('')}</div>
            <span class="syl-scroll-hint">⇄ 左右滑動查看聲母</span>
        </div>` : '';
    return {
        html: `
        ${jumpBarHtml}
        <div class="syllable-grid-wrap">
            <table class="syllable-grid-table">
                <thead>
                    <tr>
                        <th rowspan="2" class="syl-corner-rime">韻基</th>
                        <th rowspan="2" class="syl-corner-med">介音</th>
                        ${groupHeadersHtml}
                    </tr>
                    <tr>${initHeadersHtml}</tr>
                </thead>
                <tbody>${tbodyHtml}</tbody>
            </table>
        </div>`,
        stats,
    };
}

function getSyllableStickyLeft(wrap) {
    return (wrap.querySelector('.syl-corner-rime')?.offsetWidth || 68) +
        (wrap.querySelector('.syl-corner-med')?.offsetWidth || 26);
}

function jumpToSyllableGroup(groupKey) {
    if (!groupKey) return;
    const view = $('syllableGridSlot')?.querySelector('.syl-grid-view:not(.is-cached)');
    const wrap = view?.querySelector('.syllable-grid-wrap');
    const th = wrap?.querySelector(`th[data-syl-group-head="${CSS.escape(groupKey)}"]`);
    if (!wrap || !th) return;
    const targetLeft = Math.max(
        0,
        wrap.scrollLeft + (th.getBoundingClientRect().left - wrap.getBoundingClientRect().left) - getSyllableStickyLeft(wrap)
    );
    wrap.scrollTo({ left: targetLeft, behavior: 'smooth' });
}

function markActiveSyllableCell(root) {
    const view = root?.classList.contains('syl-grid-view') ? root : root?.querySelector('.syl-grid-view:not(.is-cached)');
    if (!view) return;
    view.querySelectorAll('.syl-cell.is-active').forEach(el => {
        el.classList.remove('is-active');
        el.setAttribute('aria-pressed', 'false');
    });
    const key = syllableTableState.activeCellKey;
    if (key) {
        const cell = view.querySelector(`.syl-cell[data-syl-cell="${CSS.escape(key)}"]`);
        if (cell) {
            cell.classList.add('is-active');
            cell.setAttribute('aria-pressed', 'true');
        }
    }
}

function paintSyllableGrid() {
    syllableGridPaintPending = false;
    const gridSlot = $('syllableGridSlot');
    if (activePageView !== 'syllable' || !gridSlot || !dictData.length) return;

    const grid = buildSyllableGrid();
    const hasSearch = Boolean(syllableTableState.search.trim());
    const key = hasSearch ? '' : syllableGridStateKey();
    const views = Array.from(gridSlot.children);
    const prevWrap = views.find(v => !v.classList.contains('is-cached'))?.querySelector('.syllable-grid-wrap');
    const prevScrollLeft = prevWrap ? prevWrap.scrollLeft : 0;
    const prevScrollTop = prevWrap ? prevWrap.scrollTop : 0;

    let next = key ? views.find(v => v.dataset.sylView === key && v.dataset.gen === grid.gen) : null;
    if (!next) {
        let entry = key ? grid.htmlCache.get(key) : null;
        if (!entry) {
            entry = buildSyllableGridHtml(grid.cells);
            if (key) {
                if (grid.htmlCache.size >= SYLLABLE_HTML_CACHE_MAX) grid.htmlCache.delete(grid.htmlCache.keys().next().value);
                grid.htmlCache.set(key, entry);
            }
        }
        next = document.createElement('div');
        next.className = 'syl-grid-view';
        next.dataset.sylView = key;
        next.dataset.gen = grid.gen;
        next._sylStats = entry.stats;
        next.innerHTML = entry.html;
        gridSlot.appendChild(next);
    }
    next.classList.remove('is-cached');
    next.dataset.used = String(++syllableViewClock);

    Array.from(gridSlot.children)
        .filter(v => v !== next)
        .sort((a, b) => (Number(b.dataset.used) || 0) - (Number(a.dataset.used) || 0))
        .forEach((v, idx) => {
            const keep = SYLLABLE_VIEW_CACHEABLE && v.dataset.sylView && v.dataset.gen === grid.gen &&
                idx < SYLLABLE_VIEW_CACHE_MAX - 1;
            if (keep) v.classList.add('is-cached');
            else v.remove();
        });

    updateSyllableSubtitle(grid.totalSyllables, next._sylStats);
    markActiveSyllableCell(next);
    const nextWrap = next.querySelector('.syllable-grid-wrap');
    if (nextWrap) {
        nextWrap.style.setProperty('--syl-sticky-left', `${getSyllableStickyLeft(nextWrap)}px`);
        if (hasSearch) {
            const firstHit = nextWrap.querySelector('.syl-hit, .syl-ipa-pill.is-hit')?.closest('.syl-cell')
                || nextWrap.querySelector('.syl-cell[data-syl-cell]');
            if (firstHit) {
                const wrapRect = nextWrap.getBoundingClientRect();
                const hitRect = firstHit.getBoundingClientRect();
                const headH = nextWrap.querySelector('thead')?.offsetHeight || 60;
                const leftW = getSyllableStickyLeft(nextWrap);
                nextWrap.scrollTop = Math.max(0, nextWrap.scrollTop + (hitRect.top - wrapRect.top) - headH - 12);
                nextWrap.scrollLeft = Math.max(0, nextWrap.scrollLeft + (hitRect.left - wrapRect.left) - leftW - 12);
            }
        } else {
            nextWrap.scrollLeft = prevScrollLeft;
            nextWrap.scrollTop = prevScrollTop;
        }
    }
}

function scheduleSyllableGridPaint() {
    if (syllableGridPaintPending) return;
    syllableGridPaintPending = true;
    requestAnimationFrame(() => setTimeout(paintSyllableGrid, 0));
}

function renderSyllableTable() {
    const resultsDiv = $('results');
    if (!resultsDiv) return;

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
                        <div class="syllable-heading">
                            <button type="button" class="btn-outline syllable-return-btn" data-return-to-search="true" title="返回字典查詢" aria-label="返回字典查詢">${ICON_BACK}<span class="btn-label">返回</span></button>
                            <div>
                                <h2 class="syllable-title">音節表</h2>
                                <p class="syllable-subtitle"></p>
                            </div>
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
                                   placeholder="表內定位漢字/擬音/拼音/諧聲域…" value="${escapeHtml(search)}">
                        </div>
                    </div>
                </div>
                <div id="syllableInspectorSlot"></div>
                <div id="syllableGridSlot"><div class="no-result">正在排版音節表…</div></div>
            </div>`;
    }

    const container = resultsDiv.querySelector('.syllable-table-container');
    if (!search.trim() && vGroup === 'all' && medial === 'all') {
        updateSyllableSubtitle(totalSyllables);
    }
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

function renderBatchReadingMeanings(it, { showRetryBtn = true } = {}) {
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
            return `<span class="batch-note-tag">[注]</span><span>${formatRichText(clipped, plainOpts)}</span>`;
        }
    }
    if (!extraLoaded) {
        if (extraLoadFailed) {
            return showRetryBtn
                ? `<span class="batch-sense-empty is-failed">釋義加載失敗 <button type="button" class="btn-outline" data-retry-extra="true">重試</button></span>`
                : `<span class="batch-sense-empty is-failed">釋義加載失敗</span>`;
        }
        return `<span class="batch-sense-empty">正在加載釋義…</span>`;
    }
    return `<span class="batch-sense-empty">暫無釋義</span>`;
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

    const inspBox = buildResizableBoxAttrs('inspector');
    return `
        <div class="inspector-panel is-resizable-box${inspBox.cls}" data-resizable-panel="inspector"${inspBox.style}>
            ${renderResizeHandlesHtml('inspector', { bottomAnchored: true })}
            <div class="panel-header">
                <div class="inspector-title">
                    <span class="batch-inspector-char">${safeChar}</span>
                    <span class="inspector-sub">${row.items.length > 1 ? `共${row.items.length}音（點擊可切換此處標音）` : ''}</span>
                </div>
                <div class="inspector-actions">
                    <button type="button" class="btn-outline" data-char-search="${safeChar}">查閱詞條</button>
                    <button type="button" class="btn-outline inspector-close-btn" data-close-inspector="true" title="關閉（Esc）" aria-label="關閉讀音面板">${ICON_CLOSE}</button>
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
        g.colorClass = `rhyme-c${idx % RHYME_COLOR_COUNT}`;
        g.label = Array.from(g.rimeBases).join(' / ');
        g.entries.forEach(e => occToGroup.set(e.occIdx, g));
    });

    return { groups, occToGroup };
}

function renderBatchRhymeSummary(analysis, noAnim = false) {
    if (!analysis) return '';
    const animCls = noAnim ? ' no-anim' : '';
    if (!analysis.groups.length) {
        return `<div class="batch-rhyme-panel${animCls}"><span class="batch-rhyme-empty">未檢出韻群</span></div>`;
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

    const rhymeBox = buildResizableBoxAttrs('rhyme');
    return `
        <div class="batch-rhyme-panel is-resizable-box${rhymeBox.cls}${animCls}" data-resizable-panel="rhyme"${rhymeBox.style}>
            <div class="panel-header">
                <span class="batch-rhyme-sub">檢出<b>${analysis.groups.length}</b>組同韻母（“詩/戰”表示先秦韻例）</span>
                <button type="button" class="btn-outline is-danger" data-rhyme-group-reset="true"${batchActiveRhymeKey ? '' : ' hidden'}>顯示全部韻群</button>
            </div>
            <div class="batch-rhyme-groups">${groupsHtml}</div>
            ${renderResizeHandlesHtml('rhyme')}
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
    const samePassage = Boolean(_batchState && _batchState.text === text);
    const prevBodyScrollTop = samePassage ? (resultsDiv.querySelector('.batch-passage-body')?.scrollTop || 0) : 0;
    if (!samePassage) {
        _batchState = buildBatchState(text);
        batchActiveRhymeKey = null;
    }
    const state = _batchState;
    const { rows } = state;

    if (!rows.length) {
        resultsDiv.innerHTML = '<div class="no-result">未找到可標音的漢字<br><span>請輸入包含漢字的文本</span></div>';
        announceResults('未找到可標音的漢字，請輸入包含漢字的文本');
        return;
    }

    const totalChars = rows.length;
    const foundChars = rows.filter(r => r.items.length > 0).length;
    const polyphoneChars = rows.filter(r => r.items.length > 1).length;
    announceResults(`批量標音完成：共${totalChars}字，${foundChars}字有標音，${polyphoneChars}字為多音字`);
    const truncationNote = state.totalInputLen > BATCH_MAX_LENGTH ? `，已截取前${BATCH_MAX_LENGTH}字` : '';
    const outputLimitNotice = state.totalInputLen > BATCH_MAX_LENGTH
        ? `<p class="batch-limit-notice batch-output-limit">本次結果、複製與導出僅含前${BATCH_MAX_LENGTH}字（含標點與換行），其餘${state.totalInputLen - BATCH_MAX_LENGTH}字未處理</p>`
        : '';
    const rhymeAnalysis = analyzeBatchRhymes(state);
    if (batchActiveRhymeKey && !rhymeAnalysis?.groups.some(g => g.key === batchActiveRhymeKey)) {
        batchActiveRhymeKey = null;
    }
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
                    { val: 'off',    label: '不標韻', title: '關閉押韻分析' },
                ], batchRhymeMode, 'batch-rhyme')}</div>
                ${batchRhymeMode === 'clause' ? `
                <button type="button" class="batch-rhyme-opt-btn${batchIgnoreParticles ? ' is-active' : ''}" data-batch-particles="true" title="句尾遇到虛詞時，自動取前一字為韻腳">忽略句尾虛詞</button>
                ` : ''}
            </div>
            <div class="batch-actions-group">
                <button type="button" data-batch-copy="text" title="複製為標音文本">複製標音文本</button>
                <button type="button" data-batch-copy="tsv" title="複製為TSV格式">複製TSV</button>
                <button type="button" data-batch-export="true" title="導出段落注音為圖片"><svg class="icon-inline" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2"/><path d="M8 2.5v7.5M5 7l3 3 3-3"/></svg><span class="btn-label">導出</span></button>
            </div>
            ${outputLimitNotice}
        </div>`;

    const inspectorHtml = renderBatchInspector(state);
    const passageBox = buildResizableBoxAttrs('passage');
    const animCls = samePassage ? ' no-anim' : '';
    const bodyHtml = `
        <div id="batchRhymeSlot">${renderBatchRhymeSummary(rhymeAnalysis, samePassage)}</div>
        <div class="batch-passage-card is-resizable-box${passageBox.cls}${animCls}" data-resizable-panel="passage" data-char="批量標音"${passageBox.style}>
            <div class="panel-header batch-passage-hint">
                <span>點字可預覽釋義並高亮全篇同韻字${polyphoneChars > 0 ? `；虛線為多音字${polyphoneChars}處，點擊可切換讀音` : ''}</span>
            </div>
            <div class="batch-passage-body">${renderBatchPassageLines(state, rhymeAnalysis)}</div>
            ${renderResizeHandlesHtml('passage')}
        </div>`;

    resultsDiv.innerHTML = `
        <div class="batch-container${inspectorHtml ? ' has-inspector' : ''}">
            ${toolbarHtml}
            ${bodyHtml}
            <p class="batch-summary">共${totalChars}字，${foundChars}字有擬音，${totalChars - foundChars}字未收錄${totalChars > foundChars ? '（僅收傳世繁體字頭）' : ''}${truncationNote}</p>
            <div id="batchInspectorSlot" class="batch-inspector-drawer"${inspectorHtml ? '' : ' hidden'}>${inspectorHtml}</div>
        </div>`;
    if (inspectorHtml) syncBatchInspectorPadding();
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
            (activePageView === 'syllable' ? $('syllableSearchInput') : getActiveInput())?.focus();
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
        if (activePageView !== 'dict' || currentQuery || hasActiveFilters() || window.location.search) resetToWelcome(false);
        else resultsEl?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });

    $('syllableTableBtn')?.addEventListener('click', () => {
        if (activePageView === 'syllable') {
            returnToDictionaryView();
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
            else {
                set.add(val);
                if (pill.dataset.filterDim === 'att' && extraLoadFailed && !extraLoaded) extraLoadFailed = false;
            }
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

    $('checkUpdateBtn')?.addEventListener('click', () => checkForUpdates());
    $('reloadBtn')?.addEventListener('click', reloadWithPageUpdate);
    syncUpdateButton();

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
            } else if (e.key === 'Escape' && !e.isComposing && !requireMod) {
                if (filterPanelOpen) {
                    e.preventDefault();
                    toggleFilterPanel(false);
                } else if (el.value) {
                    e.preventDefault();
                    clearSearchInputOnly(true);
                }
            }
        });
    }
    $('searchBtn')?.addEventListener('click', e => {
        if (e.currentTarget.dataset.action === 'retry') initDictionary();
        else triggerUserSearch();
    });
    document.querySelector('.search-options')?.addEventListener('change', e => {
        if (e.target?.name !== 'searchMode') return;
        const prevMode = lastSelectedMode;
        const nextMode = getSelectedMode();
        const shouldClear = isSampleQuery || prevMode !== nextMode;
        lastSelectedMode = nextMode;
        if (isSampleQuery) {
            isSampleQuery = false;
            const prevInput = prevMode === 'batch' ? batchInput : searchInput;
            if (prevInput) prevInput.value = '';
        } else if (prevMode !== nextMode) {
            if (nextMode === 'batch' && !batchInput?.value.trim() && searchInput?.value.trim()) {
                if (batchInput) batchInput.value = searchInput.value;
            } else if (prevMode === 'batch' && !searchInput?.value.trim() && batchInput?.value.trim()) {
                const singleLine = cleanSpaces(batchInput.value);
                if (singleLine.length <= 100 && searchInput) searchInput.value = singleLine;
            }
        }
        syncSearchModeUI();
        if (nextMode === 'meaning' && dictionaryReady && !extraLoaded && !extraLoadFailed) {
            ensureExtraLoaded({ silent: true });
        }
        if (shouldClear) clearStaleSearchResults();
    });
    syncSearchModeUI();
    NARROW_MQ?.addEventListener?.('change', syncSearchModeUI);

    $('dismissUpdateBtn')?.addEventListener('click', () => {
        const bar = $('updateBar');
        if (bar) bar.hidden = true;
    });

    resultsEl?.addEventListener('click', handleResultsClick);
    resultsEl?.addEventListener('change', e => {
        if (!(e.target instanceof HTMLSelectElement)) return;
        if ('pageSize' in e.target.dataset) changePageSize(e.target.value);
        else if ('sortSelect' in e.target.dataset) changeSort(e.target.value);
    });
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

    const getResizeHandle = target => (target instanceof Element && target.hasAttribute('data-resize-box') ? target : null);
    const resetBatchBoxSize = (key, panel) => {
        if (!panel || !(key in batchBoxHeights)) return;
        batchBoxHeights[key] = null;
        panel.classList.add('no-anim');
        panel.style.height = '';
        panel.classList.remove('is-user-sized');
        if (key === 'inspector') syncBatchInspectorPadding();
    };

    resultsEl?.addEventListener('pointerdown', e => {
        if (e.button && e.pointerType === 'mouse') return;
        const handle = getResizeHandle(e.target);
        if (!handle) return;
        const key = handle.dataset.resizeBox;
        const panel = handle.closest('[data-resizable-panel]');
        if (!panel || !(key in batchBoxHeights)) return;

        e.preventDefault();
        e.stopPropagation();
        const now = performance.now();
        if (handle._lastTapTs && now - handle._lastTapTs < 320 &&
            Math.hypot(e.clientX - (handle._lastTapX || 0), e.clientY - (handle._lastTapY || 0)) < 12) {
            handle._lastTapTs = 0;
            resetBatchBoxSize(key, panel);
            return;
        }
        handle._lastTapTs = now;
        handle._lastTapX = e.clientX;
        handle._lastTapY = e.clientY;
        const startY = e.clientY;
        const startH = panel.getBoundingClientRect().height;
        const bottomAnchored = key === 'inspector';
        const minH = key === 'rhyme' ? 84 : (bottomAnchored ? 124 : 136);
        const maxH = Math.max(minH + 40, Math.round(window.innerHeight * (key === 'rhyme' ? 0.72 : bottomAnchored ? 0.78 : 0.85)));

        try { handle.setPointerCapture(e.pointerId); } catch (_err) {}
        document.body.classList.add('is-resizing-box');
        panel.classList.add('is-resizing');

        const onMove = ev => {
            if (ev.pointerId !== e.pointerId) return;
            const dy = ev.clientY - startY;
            const nextH = Math.min(maxH, Math.max(minH, Math.round(bottomAnchored ? startH - dy : startH + dy)));
            batchBoxHeights[key] = nextH;
            panel.style.height = `${nextH}px`;
            panel.classList.add('is-user-sized');
            if (bottomAnchored) syncBatchInspectorPadding();
        };
        const cleanup = ev => {
            if (ev.pointerId !== e.pointerId) return;
            handle.removeEventListener('pointermove', onMove);
            handle.removeEventListener('pointerup', cleanup);
            handle.removeEventListener('pointercancel', cleanup);
            try { handle.releasePointerCapture(e.pointerId); } catch (_err) {}
            document.body.classList.remove('is-resizing-box');
            panel.classList.remove('is-resizing');
        };
        handle.addEventListener('pointermove', onMove);
        handle.addEventListener('pointerup', cleanup);
        handle.addEventListener('pointercancel', cleanup);
    });

    resultsEl?.addEventListener('dblclick', e => {
        const handle = getResizeHandle(e.target);
        if (!handle) return;
        e.preventDefault();
        e.stopPropagation();
        resetBatchBoxSize(handle.dataset.resizeBox, handle.closest('[data-resizable-panel]'));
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
    if (IS_LOCALHOST) {
        navigator.serviceWorker.getRegistrations()
            .then(regs => Promise.all(regs.map(r => r.unregister())))
            .catch(() => {});
    } else {
        window.addEventListener('load', () => {
            let hadController = !!navigator.serviceWorker.controller;
            navigator.serviceWorker.register('sw.js', { scope: './', updateViaCache: 'none' })
                .then(reg => {
                    swRegistration = reg;
                    const notifyWaiting = () => {
                        if (reg.waiting && navigator.serviceWorker.controller) showUpdateNotification('page');
                    };
                    notifyWaiting();
                    reg.addEventListener('updatefound', () => {
                        reg.installing?.addEventListener('statechange', notifyWaiting);
                    });
                })
                .catch(() => {});
            navigator.serviceWorker.addEventListener('controllerchange', () => {
                if (hadController) showUpdateNotification('page');
                hadController = true;
            });
        });
    }
}
