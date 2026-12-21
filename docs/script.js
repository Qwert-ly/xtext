const $ = id => document.getElementById(id);

let dictData = [];
const BASE_INDEX_KEYS = ['z', 'p', 'y', 'a'];
const ALL_INDEX_KEYS = [...BASE_INDEX_KEYS, 'm'];
const exactIndexes = Object.fromEntries(ALL_INDEX_KEYS.map(key => [key, new Map()]));

const DICT_CACHE = 'pboc-dict-v1';
const DICT_URLS = ['base.json.gz', 'extra.json.gz'];
const DICT_VERSION_URL = 'data-version.json';
const DICT_RELEASE_PREFIX = `${DICT_CACHE}-release-`;
const DICT_CHECK_INTERVAL = 24 * 60 * 60 * 1000;
const IS_LOCALHOST = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);
const SHELL_FALLBACK_URLS = ['index.html', 'styles.css', 'script.js'];

const CANGJIE_CH1 = '蒼頡作書，以教後嗣。幼子承詔，謹慎敬戒。勉力諷誦，晝夜勿置。苟務成史，計會辯治。超等軼群，出尤別異。初雖勞苦，卒必有憙。愨愿忠信，微密瘱㥶。';
const MODE_DEFAULTS = {
    default: {
        label: '默認',
        text: '風雅頌',
        placeholder: '輸入繁體字、擬音、拼音或諧聲域，可用空格分隔',
        short: '繁體字、擬音、拼音等',
        tip: '填入默認模式示例“風雅頌”並查詢',
    },
    exact: {
        label: '精確',
        text: 'JANG',
        placeholder: '精確匹配單個字頭、擬音、拼音、聲首或諧聲域',
        short: '單個字頭、讀音等',
        tip: '填入精確模式示例“JANG”並查詢',
    },
    regex: {
        label: '正則',
        text: '^C\\.r',
        placeholder: '如 ^C\\.r（正則匹配繁體字頭、擬音、拼音或諧聲域）',
        short: '如 ^C\\.r（正則）',
        tip: '填入正則模式示例“^C\\.r”（特殊來母）並查詢',
    },
    meaning: {
        label: '釋義',
        text: '楚簡',
        placeholder: '搜尋釋義與注釋，用空格分隔多個關鍵詞',
        short: '關鍵詞用空格分隔',
        tip: '填入釋義反查示例“楚簡”並查詢',
    },
    batch: {
        label: '批量',
        text: CANGJIE_CH1,
        placeholder: '貼上繁體原文，可保留標點與換行',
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
const EXPORT_EXCLUDED_CLASSES = ['copy-btn', 'export-btn', 'box-resize-grip', 'box-resize-edge'];
const REGEX_IPA_SYMBOLS = ['ə', 'ŋ', 'ʔ', 'ʰ', 'ˤ', 'r̥', 'm̥', 'n̥', 'l̥', 'ŋ̊', 'j̊', 'ẘ'];

const NARROW_MQ = window.matchMedia?.('(max-width: 640px)') || null;
const BASE_DOC_TITLE = document.title;
const motionBehavior = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
const RESULT_INDEX_MIN = 6;

const DEFAULT_PAGE_SIZE = 50;
const PAGE_SIZE_OPTIONS = [20, 50, 100, 200];
const PAGE_SIZE_STORAGE_KEY = 'pboc-page-size';
const RESULT_LAYOUT_STORAGE_KEY = 'pboc-result-layout';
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
const INITIAL_TO_GROUP = new Map(INITIAL_GROUP_DEFS.flatMap(g =>
    g.initials.map(init => [init, g.key])
));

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
        dim: 'init',
        label: '細分聲母',
        options: Array.from(INITIAL_TO_GROUP, ([value, group]) => ({ value, label: `${value}-`, group })),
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
const FILTER_LABELS = new Map(FILTER_GROUPS.map(g => [
    g.dim, new Map(g.options.map(o => [o.value, o.label])),
]));
const PH_SCALAR_FILTERS = [
    ['ig', 'initialGroup'], ['init', 'initial'], ['med', 'medKey'], ['vow', 'vowel'], ['coda', 'coda'], ['tone', 'tone'],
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
let filterShowAllInitials = false;
const activeFilters = Object.fromEntries(FILTER_GROUPS.map(({ dim }) => [dim, new Set()]));
const SYL_GROUPS_PER_FRAME = 2;
let syllableGridCache = null;
let syllableGridPaintPending = false;
let savedSyllableScroll = null;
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
let currentMissingChars = [];
let cachedSortedSource = null;
let cachedSortedKey = null;
let cachedSortedList = null;
let currentQuery = '';
let currentMode = 'default';
let currentSort = 'default';
let resultLayout = readStorage(RESULT_LAYOUT_STORAGE_KEY) === 'compact' ? 'compact' : 'full';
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
    const themeAction = isDark ? '切換為淺色主題' : '切換為深色主題';
    const toggleBtn = $('themeToggle');
    if (toggleBtn) {
        toggleBtn.title = themeAction;
        toggleBtn.setAttribute('aria-label', `目前為${isDark ? '深色' : '淺色'}主題，點擊${themeAction}`);
    }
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
    const date = new Date(ts);
    const hm = new Intl.DateTimeFormat(undefined, {
        hour: '2-digit', minute: '2-digit', hour12: false,
    }).format(date);
    if (/^\d{4}-\d{2}-\d{2}$/.test(release.version)) return `${release.version} ${hm}`;
    const md = new Intl.DateTimeFormat(undefined, { month: 'numeric', day: 'numeric' }).format(date);
    return `${release.version} (${md} ${hm})`;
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
    const toneMark = tail.slice(-1);
    if (toneMark === 'ʔ' || toneMark === 'h') {
        tone = toneMark === 'ʔ' ? '上' : '去';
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
    const makeItem = (z, meta, overrides) => {
        const p = overrides?.p || meta.p;
        const a = overrides?.a || meta.a;
        const item = { z };
        if (meta.y) item.y = meta.y;
        if (p) item.p = p;
        if (a) item.a = a;
        item._ph = meta.ph;
        item._lcYP = p === meta.p ? meta.lcYP : `${meta.y}\0${p}`.toLowerCase();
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
            if (typeof chars !== 'string' && !Array.isArray(chars)) {
                throw makeMismatchError('基礎字庫字頭格式無效');
            }
            for (const z of chars) {
                if (typeof z === 'string' && z) out.push(makeItem(z, meta));
            }
        }
        return out;
    }

    return raw.map(r => {
        if (!r || typeof r !== 'object') return r;
        return makeItem(r.z, getMeta(r.y), r);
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

function fetchVersioned(url, source, { bypassCache = false } = {}) {
    const requestUrl = new URL(url, document.baseURI);
    const ts = Date.parse(source.updatedAt);
    requestUrl.searchParams.set('v', Number.isFinite(ts) ? `${source.version}-${ts}` : source.version);
    if (bypassCache) requestUrl.searchParams.set('_t', String(Date.now()));
    return fetchWithTimeout(requestUrl.href, bypassCache ? { cache: 'no-store' } : {}, DICT_STALL_TIMEOUT);
}

async function getDictionarySource({ bypassCache = false } = {}) {
    return (await readCachedDictionarySource()) || createDictionarySource(await fetchDictionaryVersion({ bypassCache }));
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
    const response = await fetchVersioned(url, source, { bypassCache: Boolean(source.bypassNetworkCache) });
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
            '已重新拉取頁面資源'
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
        const { res: shellRes, err: shellErr } = await tryRun(() => pullShellUpdate(msg => progress(msg)));
        const { res: dictRes, err: dictErr } = await tryRun(() => pullDictionaryUpdate(msg => progress(msg)));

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
            msg = '頁面與字庫均已更新，重新載入即可使用';
        } else if (shellRes.updated || dictRes.updated) {
            msg = shellRes.updated ? shellRes.message : dictRes.message;
        } else {
            msg = `已是最新版本（字庫 ${formatReleaseShort(currentDictionarySource)}）`;
        }
        showFloatingNotice(msg, { isError: hasError && !hasUpdated, duration: hasError ? 4500 : 2800 });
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
const EXPORT_BUTTON_CONTENT = '<svg class="icon-inline" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2"/><path d="M8 2.5v7.5M5 7l3 3 3-3"/></svg><span class="btn-label">導出</span>';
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
    labelEl.textContent = '準備…';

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

        labelEl.textContent = '取消';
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
    if (notice && len > BATCH_MAX_LENGTH && !(_batchState?.rows.length && _batchState.text === $('batchInput').value.trim())) {
        notice.textContent = `超出字數限制，超出部分不會標音或導出`;
        notice.hidden = false;
    }
}

function syncClearButton() {
    const hasText = Boolean(getSearchInputValue().length);
    const clearBtn = $('clearSearchBtn');
    if (clearBtn) {
        clearBtn.hidden = !hasText;
        clearBtn.title = getSelectedMode() === 'batch' ? '清空輸入（可用 Ctrl+Z 恢復）' : '清空輸入（Esc）';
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
    if (searchBtn) {
        const isBatch = getSelectedMode() === 'batch';
        searchBtn.title = isBatch ? '標音（Ctrl+Enter）' : '查詢（Enter）';
        // 加載中／重試等狀態文字由 initDictionary 管理，只在可查詢時切換動詞。
        if (searchBtn.dataset.action === 'search') searchBtn.textContent = isBatch ? '標音' : '查詢';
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
    revealSearchStart();
}

// 從長列表的吸頂搜尋欄換模式或查詢時，回到新內容開頭，保持搜尋欄原位。
function revealSearchStart() {
    if (window.scrollY <= 0) return;
    const header = document.querySelector('.page-header');
    const anchor = header && header.offsetHeight > 0 ? header : document.querySelector('.top-bar');
    const bottom = anchor?.getBoundingClientRect().bottom ?? 0;
    if (bottom < 0) window.scrollBy(0, bottom);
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
    if (extraLoadFailed && !extraLoaded) extraLoadFailed = false;
    pendingUserSearch = false;
    searchDict(true, { recordHistory: true, userTriggered: true });
    if (currentMode !== 'batch') revealSearchStart();
}

const getActiveFilterCount = () => Object.values(activeFilters).reduce((n, s) => n + s.size, 0);
const hasActiveFilters = () => getActiveFilterCount() > 0;

function clearAllFilters(rerender = true, closePanel = false) {
    for (const set of Object.values(activeFilters)) set.clear();
    filterShowAllInitials = false;
    if (closePanel) filterPanelOpen = false;
    if (rerender) searchDict(true, { animate: false, replaceUrl: true });
    else renderPhonologyFilterPanel();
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

function renderActiveFilterSummary(hideFilter, count) {
    const bar = $('activeFilterSummary');
    if (!bar) return;
    if (hideFilter || filterPanelOpen || count === 0) {
        bar.hidden = true;
        bar.replaceChildren();
        return;
    }
    const chips = [];
    for (const group of FILTER_GROUPS) {
        const set = activeFilters[group.dim];
        if (!set?.size) continue;
        const labels = FILTER_LABELS.get(group.dim);
        for (const val of set) {
            const label = labels.get(val) || val;
            chips.push(`<button type="button" class="active-filter-chip" data-remove-filter-dim="${escapeHtml(group.dim)}" data-remove-filter-val="${escapeHtml(val)}" title="移除篩選：${escapeHtml(group.label)} ${escapeHtml(label)}"><span>${escapeHtml(group.label)}：${escapeHtml(label)}</span>${ICON_CLOSE}</button>`);
        }
    }
    if (count > 1) chips.push('<button type="button" class="active-filter-clear" data-clear-all-filters="true">清除全部</button>');
    bar.innerHTML = chips.join('');
    bar.hidden = false;
}

function pruneConflictingInitials() {
    if (!activeFilters.ig.size) return;
    for (const init of Array.from(activeFilters.init)) {
        if (!activeFilters.ig.has(INITIAL_TO_GROUP.get(init))) {
            activeFilters.init.delete(init);
        }
    }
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
    renderActiveFilterSummary(hideFilter, count);

    panel.hidden = hideFilter || !filterPanelOpen;
    if (panel.hidden) return;

    const showInitRow = filterShowAllInitials || activeFilters.ig.size > 0 || activeFilters.init.size > 0;
    const rowsHtml = FILTER_GROUPS.map(({ dim, label, options }) => {
        let visibleOpts = options;
        let extraToggle = '';
        if (dim === 'init') {
            if (!showInitRow) return '';
            if (activeFilters.ig.size) {
                visibleOpts = options.filter(o => activeFilters.ig.has(o.group));
            } else if (!activeFilters.init.size) {
                extraToggle = '<button type="button" class="filter-pill" data-filter-action="toggle-all-inits" title="收起細分聲母">收起 ▴</button>';
            }
        } else if (dim === 'ig' && !showInitRow) {
            extraToggle = '<button type="button" class="filter-pill" data-filter-action="toggle-all-inits" title="按單個聲母（如 sl-、ml-、C.r-）精確篩選">細分聲母 ▾</button>';
        }
        const pills = visibleOpts.map(opt => {
            const active = activeFilters[dim].has(opt.value);
            const sub = opt.sub ? `<span class="filter-pill-sub">${escapeHtml(opt.sub)}</span>` : '';
            return `<button type="button" class="filter-pill${opt.sub ? ' has-sub' : ''}${active ? ' is-active' : ''}" aria-pressed="${active}" data-filter-dim="${escapeHtml(dim)}" data-filter-val="${escapeHtml(opt.value)}"><span class="filter-pill-main">${escapeHtml(opt.label)}</span>${sub}</button>`;
        }).join('');
        return `
            <div class="filter-group-row">
                <span class="filter-group-label">${escapeHtml(label)}</span>
                <div class="filter-pills-wrap">${pills}${extraToggle}</div>
            </div>`;
    }).join('');

    panel.innerHTML = `
        <div class="panel-header">
            <div class="filter-panel-title-wrap">
                <span class="filter-panel-title">音韻篩選</span>
                <span class="filter-panel-hint">組內任一，跨組同時符合</span>
            </div>
            <div class="filter-panel-actions">
                <button type="button" class="btn-outline is-danger" data-filter-action="reset"${count === 0 ? ' hidden' : ''}>清除全部</button>
                <button type="button" class="btn-outline" data-filter-action="close">收起</button>
            </div>
        </div>
        <div class="filter-groups-body">${rowsHtml}</div>`;
}

function renderIpaQuickBar() {
    const bar = $('ipaQuickBar');
    if (!bar) return;
    const show = activePageView !== 'syllable' && getSelectedMode() === 'regex';
    bar.hidden = !show;
    if (!show || bar.childElementCount) return;
    bar.innerHTML = `<span class="ipa-quick-label">擬音符號</span>${REGEX_IPA_SYMBOLS.map(sym =>
        `<button type="button" class="ipa-quick-btn" data-insert-ipa="${escapeHtml(sym)}" title="插入 ${escapeHtml(sym)}">${escapeHtml(sym)}</button>`
    ).join('')}`;
}

function toggleFilterPanel(forceState) {
    filterPanelOpen = typeof forceState === 'boolean' ? forceState : !filterPanelOpen;
    renderPhonologyFilterPanel();
    if (filterPanelOpen) {
        const panel = $('phonologyFilterPanel');
        const search = document.querySelector('.search-container');
        if (panel.getBoundingClientRect().top < search.getBoundingClientRect().bottom) {
            scrollBelowSearch(panel, 'auto');
        }
    } else {
        $('filterToggleBtn')?.focus({ preventScroll: true });
    }
}

function setPressed(el, active) {
    if (!el) return;
    el.classList.toggle('is-active', active);
    el.setAttribute('aria-pressed', String(active));
}

function syncOptionButtons(container, attr, current) {
    container.querySelectorAll(`[data-${attr}]`).forEach(btn => {
        setPressed(btn, btn.getAttribute(`data-${attr}`) === current);
    });
}

function syncNavButtons() {
    const isSyllable = activePageView === 'syllable';
    const isWelcome = !isSyllable && !currentQuery && !_batchState && (!hasActiveFilters() || getSelectedMode() === 'batch');
    document.body.classList.toggle('is-syllable-view', isSyllable);
    document.body.classList.toggle('is-compact-header', !isWelcome);
    const sylView = $('syllableView');
    if (sylView) {
        if (!isSyllable && !sylView.classList.contains('is-cached')) {
            const wrap = activeSyllableView()?.querySelector('.syllable-grid-wrap');
            if (wrap) savedSyllableScroll = { left: wrap.scrollLeft, top: wrap.scrollTop };
        }
        sylView.classList.toggle('is-cached', !isSyllable);
        sylView.setAttribute('aria-hidden', String(!isSyllable));
        if ('inert' in sylView) sylView.inert = !isSyllable;
    }
    const resultsEl = $('results');
    if (resultsEl) resultsEl.setAttribute('aria-hidden', String(isSyllable));
    setPressed($('welcomeBtn'), isWelcome);
    setPressed($('syllableTableBtn'), isSyllable);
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
    currentSort = 'default';
    currentPage = 1;
    currentResults = [];
    currentMissingChars = [];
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
    showWelcomeState();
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
    revealSearchStart();
}

let savedDictScrollY = 0;

function openSyllableTableView(updateUrl = true) {
    if (activePageView === 'dict') savedDictScrollY = window.scrollY;
    activePageView = 'syllable';
    renderSearchHistory([]);
    clearRegexError();
    syncNavButtons();
    renderSyllableTable();
    if (updateUrl) updateSearchUrl();
    window.scrollTo(0, 0);
}

function returnToDictionaryView() {
    activePageView = 'dict';
    const hasSearch = currentQuery || hasActiveFilters();
    if (hasSearch) searchDict(true, { keepPage: true, animate: false });
    else showWelcomeState();
    if (savedDictScrollY > 0) window.scrollTo(0, savedDictScrollY);
    else if (!hasSearch && !NARROW_MQ?.matches) getActiveInput()?.focus();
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
    if (!dictionaryReady) {
        triggerUserSearch();
        return;
    }
    searchDict(true, { recordHistory: true });
    if (scrollTop) window.scrollTo({ top: 0, behavior: motionBehavior() });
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
    renderIpaQuickBar();
    syncClearButton();
}

function updateSyllableState(patch) {
    Object.assign(syllableTableState, patch);
    renderSyllableTable();
}

function clearSyllableSearch({ focus = false, resetFilters = false } = {}) {
    clearTimeout(syllableSearchTimer);
    syllableSearchTimer = null;
    const input = $('syllableSearchInput');
    if (input) {
        input.value = '';
        if (focus) input.focus();
    }
    const patch = { search: '' };
    if (resetFilters) Object.assign(patch, { vGroup: 'all', medial: 'all', activeCellKey: null });
    updateSyllableState(patch);
}

function syncSyllableGridPad() {
    const container = $('syllableView')?.querySelector('.syllable-table-container');
    const wrap = activeSyllableView()?.querySelector('.syllable-grid-wrap');
    if (!wrap) return;
    if (!container?.classList.contains('has-inspector')) {
        wrap.classList.remove('has-inspector-pad');
        return;
    }
    const table = wrap.querySelector('.syllable-grid-table');
    const maxH = parseFloat(getComputedStyle(wrap).maxHeight);
    wrap.classList.toggle('has-inspector-pad', Boolean(table && Number.isFinite(maxH) && table.offsetHeight > maxH - 2));
}

function syncInspectorPadding(slot) {
    const container = slot?.parentElement;
    if (!container) return;
    const panel = slot.hidden ? null : slot.querySelector('.inspector-panel');
    container.classList.toggle('has-inspector', Boolean(panel));
    if (panel) {
        container.style.setProperty('--inspector-pad', `${Math.ceil(panel.getBoundingClientRect().height) + 24}px`);
    } else {
        container.style.removeProperty('--inspector-pad');
    }
    if (slot.id === 'syllableInspectorSlot') syncSyllableGridPad();
}

function updateInspectorSlot(slot, html, noAnim = false) {
    if (!slot) return;
    slot.hidden = !html;
    slot.innerHTML = html;
    if (noAnim) slot.firstElementChild?.classList.add('no-anim');
    syncInspectorPadding(slot);
}

function ensureSyllableCellVisible(key) {
    if (!key) return;
    const view = activeSyllableView();
    const wrap = view?.querySelector('.syllable-grid-wrap');
    const cellEl = view?.querySelector(`.syl-cell[data-syl-cell="${CSS.escape(key)}"]`);
    const drawerPanel = $('syllableInspectorSlot')?.querySelector('.inspector-panel');
    if (!wrap || !cellEl) return;
    const cellRect = cellEl.getBoundingClientRect();
    const wrapRect = wrap.getBoundingClientRect();
    const headH = wrap.querySelector('thead')?.offsetHeight || 56;
    const leftW = getSyllableStickyLeft(wrap);
    const visTop = wrapRect.top + headH + 8;
    const drawerTop = drawerPanel ? getInspectorRestingTop(drawerPanel) - 16 : wrapRect.bottom;
    const visBottom = Math.min(wrapRect.bottom, drawerTop);

    if (cellRect.top < visTop) {
        wrap.scrollBy({ top: cellRect.top - visTop - 4, behavior: motionBehavior() });
    } else if (cellRect.bottom > visBottom) {
        const delta = cellRect.bottom - visBottom + 12;
        const availWrap = Math.max(0, wrap.scrollHeight - wrap.clientHeight - wrap.scrollTop);
        const wrapDelta = Math.min(delta, availWrap);
        if (wrapDelta > 0) wrap.scrollBy({ top: wrapDelta, behavior: motionBehavior() });
        const remain = delta - wrapDelta;
        if (remain > 0) window.scrollBy({ top: remain, behavior: motionBehavior() });
    }
    if (cellRect.left < wrapRect.left + leftW + 4) {
        wrap.scrollBy({ left: cellRect.left - (wrapRect.left + leftW + 12), behavior: motionBehavior() });
    } else if (cellRect.right > wrapRect.right - 6) {
        wrap.scrollBy({ left: cellRect.right - wrapRect.right + 12, behavior: motionBehavior() });
    }
}

function selectSyllableCell(key, { scrollInspector = false, forceSelect = false } = {}) {
    const nextKey = (!forceSelect && syllableTableState.activeCellKey === key) ? null : key;
    syllableTableState.activeCellKey = nextKey;
    if (nextKey && !extraLoaded && !extraLoadFailed) {
        ensureExtraLoaded({ silent: true });
    }

    const sylView = $('syllableView');
    const slot = $('syllableInspectorSlot');
    if (sylView && slot) {
        const wasOpen = !slot.hidden && Boolean(slot.firstElementChild);
        markActiveSyllableCell();
        refreshSyllableInspector(slot, wasOpen);
        if (scrollInspector && nextKey) ensureSyllableCellVisible(nextKey);
    } else {
        renderSyllableTable();
    }
}

function navigateSyllableCellByArrow(arrowKey) {
    const view = activeSyllableView();
    if (!view) return false;
    const currentKey = syllableTableState.activeCellKey
        || document.activeElement?.closest?.('.syl-cell[data-syl-cell]')?.dataset.sylCell;
    if (!currentKey) return false;
    const curCell = view.querySelector(`.syl-cell[data-syl-cell="${CSS.escape(currentKey)}"]`);
    if (!curCell) return false;
    const tr = curCell.closest('tr');
    const tbody = tr?.parentElement;
    if (!tr || !tbody) return false;

    if (arrowKey === 'ArrowLeft' || arrowKey === 'ArrowRight') {
        const rowCells = Array.from(tr.querySelectorAll('.syl-cell[data-syl-cell]'));
        const idx = rowCells.indexOf(curCell);
        const target = rowCells[idx + (arrowKey === 'ArrowRight' ? 1 : -1)];
        if (target) {
            target.focus({ preventScroll: true });
            selectSyllableCell(target.dataset.sylCell, { scrollInspector: true, forceSelect: true });
        }
        return true;
    }
    const allTds = Array.from(tr.querySelectorAll('td'));
    const colIdx = allTds.indexOf(curCell);
    if (colIdx < 0) return false;
    const rows = Array.from(tbody.rows);
    const step = arrowKey === 'ArrowDown' ? 1 : -1;
    for (let r = rows.indexOf(tr) + step; r >= 0 && r < rows.length; r += step) {
        const cand = rows[r].querySelectorAll('td')[colIdx];
        if (cand?.dataset?.sylCell) {
            cand.focus({ preventScroll: true });
            selectSyllableCell(cand.dataset.sylCell, { scrollInspector: true, forceSelect: true });
            return true;
        }
    }
    return true;
}

function renderOptionButtons(options, current, attr) {
    return options.map(({ val, label, title }) =>
        `<button type="button" class="${current === val ? 'is-active' : ''}" aria-pressed="${current === val}" data-${attr}="${val}"${title ? ` title="${escapeHtml(title)}"` : ''}>${escapeHtml(label)}</button>`
    ).join('');
}

function formatBatchRubyTitle(row, chosen, rhymeGroup) {
    return [
        row.items.length > 1 ? `多音字（共${row.items.length}音）` : '點擊查看釋義',
        rhymeGroup ? `韻群 ${rhymeGroup.tag} (${rhymeGroup.label})` : '',
        chosen.a ? `諧聲域 ${chosen.a}` : '',
    ].filter(Boolean).join('-');
}

// 選字和切換韻群只更新標記，保留長文的 DOM、焦點和滾動位置。
function syncBatchHighlights() {
    const { rows, selections, activeOcc, lastOcc, rhymeAnalysis } = _batchState;
    const active = batchRhymeMode !== 'off' && activeOcc != null
        ? getChosenReadingItem(rows[activeOcc], selections) : null;
    const rhyme = active?._ph?.broadRhyme;
    const tabOcc = activeOcc ?? lastOcc ?? rows.find(row => row.items.length)?.occIdx;
    document.querySelectorAll('.batch-passage-body [data-occ-idx]').forEach(el => {
        const i = Number(el.dataset.occIdx);
        const peer = active && i !== activeOcc ? getChosenReadingItem(rows[i], selections) : null;
        const classes = el.classList;
        classes.toggle('is-active', i === activeOcc);
        classes.toggle('is-peer-rhyme', Boolean(rhyme && peer?._ph?.broadRhyme === rhyme));
        classes.toggle('is-peer-domain', Boolean(active?.a && peer?.a === active.a));
        classes.toggle('is-rhyme-dimmed', Boolean(batchActiveRhymeKey && rhymeAnalysis?.occToGroup.get(i)?.key !== batchActiveRhymeKey));
        const tabIndex = i === tabOcc ? 0 : -1;
        if (el.tabIndex !== tabIndex) el.tabIndex = tabIndex;
    });
}

function getInspectorRestingTop(panel) {
    if (!panel) return window.innerHeight;
    const rect = panel.getBoundingClientRect();
    const slot = panel.parentElement;
    const bottomPad = slot ? (parseFloat(getComputedStyle(slot).paddingBottom) || 0) : 0;
    return Math.min(rect.top, window.innerHeight - rect.height - bottomPad);
}

function ensureBatchOccVisible(occIdx, { behavior = motionBehavior() } = {}) {
    const charEl = document.querySelector(`.batch-passage-body .ruby-char[data-occ-idx="${occIdx}"]`);
    const drawerPanel = $('batchInspectorSlot')?.querySelector('.inspector-panel');
    if (!charEl) return;
    const body = charEl.closest('.batch-passage-body');

    const align = scrollBehavior => {
        if (!charEl.isConnected) return;
        const liveDrawer = $('batchInspectorSlot')?.querySelector('.inspector-panel');
        const visBottom = getInspectorRestingTop(liveDrawer) - 20;
        if (body && body.scrollHeight > body.clientHeight + 1) {
            const bodyRect = body.getBoundingClientRect();
            const charRect = charEl.getBoundingClientRect();
            const topEdge = Math.max(bodyRect.top, 0) + 18;
            const botEdge = Math.min(bodyRect.bottom, visBottom);
            if (charRect.top < topEdge) {
                body.scrollBy({ top: charRect.top - topEdge - 6, behavior: scrollBehavior });
            } else if (charRect.bottom > botEdge) {
                const availScroll = body.scrollHeight - body.clientHeight - body.scrollTop;
                const bodyDelta = Math.min(charRect.bottom - botEdge, Math.max(0, availScroll));
                if (bodyDelta > 0) body.scrollBy({ top: bodyDelta, behavior: scrollBehavior });
                const remain = (charRect.bottom - botEdge) - bodyDelta;
                if (remain > 0) window.scrollBy({ top: remain, behavior: scrollBehavior });
                return;
            }
        }
        const rect = charEl.getBoundingClientRect();
        if (rect.top < 18) {
            window.scrollBy({ top: rect.top - 28, behavior: scrollBehavior });
        } else if (rect.bottom > visBottom) {
            window.scrollBy({ top: rect.bottom - visBottom, behavior: scrollBehavior });
        }
    };

    align(behavior);
    if (drawerPanel && !drawerPanel.classList.contains('no-anim')) {
        drawerPanel.addEventListener('animationend', () => {
            if (_batchState?.activeOcc !== occIdx || !charEl.isConnected) return;
            const liveDrawer = $('batchInspectorSlot')?.querySelector('.inspector-panel');
            const visBottom = getInspectorRestingTop(liveDrawer) - 20;
            if (charEl.getBoundingClientRect().bottom > visBottom + 2) align('auto');
        }, { once: true });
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
    const edge = `<span class="box-resize-edge is-v is-${vDir}" data-resize-box="${key}" title="上下拖動調整高度（雙擊恢復默認）" aria-hidden="true"></span>`;
    if (bottomAnchored) return edge;
    return `${edge}<span class="box-resize-grip is-se" data-resize-box="${key}" title="上下拖動調整高度（雙擊恢復默認）" aria-hidden="true"></span>`;
}

function selectBatchOcc(occIdx, { focus = false, focusOnly = false } = {}) {
    if (occIdx != null) _batchState.lastOcc = occIdx;
    if (!focusOnly) {
        _batchState.activeOcc = occIdx;
        if (occIdx != null && !extraLoaded && !extraLoadFailed) ensureExtraLoaded({ silent: true });
        const slot = $('batchInspectorSlot');
        updateInspectorSlot(slot, renderBatchInspector(_batchState), !slot.hidden);
    }
    syncBatchHighlights();
    if (occIdx == null) return;
    if (focus) document.querySelector(`.ruby-char[data-occ-idx="${occIdx}"]`)?.focus({ preventScroll: true });
    ensureBatchOccVisible(occIdx);
}

function stepBatchOcc(delta, polyphoneOnly = false) {
    const { activeOcc, rows } = _batchState;
    const start = activeOcc ?? Number(document.activeElement?.closest('[data-occ-idx]')?.dataset.occIdx);
    if (!Number.isInteger(start)) return false;
    for (let i = start + delta; i >= 0 && i < rows.length; i += delta) {
        if (rows[i].items.length < (polyphoneOnly ? 2 : 1)) continue;
        selectBatchOcc(i, { focus: true, focusOnly: activeOcc == null });
        break;
    }
    return true;
}

function refreshBatchDetails(noAnim = true) {
    const slot = $('batchRhymeSlot');
    if (!slot) return;
    slot.innerHTML = renderBatchRhymeSummary(_batchState.rhymeAnalysis, noAnim);
    updateInspectorSlot($('batchInspectorSlot'), renderBatchInspector(_batchState), noAnim);
    if (_batchState.activeOcc != null) ensureBatchOccVisible(_batchState.activeOcc);
}

function refreshBatchReadings(noAnim = true) {
    const state = _batchState;
    const body = document.querySelector('.batch-passage-body');
    const scrollTop = body.scrollTop;
    state.rhymeAnalysis = analyzeBatchRhymes(state);
    if (batchActiveRhymeKey && !state.rhymeAnalysis?.groups.some(g => g.key === batchActiveRhymeKey)) {
        batchActiveRhymeKey = null;
    }
    const reset = document.querySelector('[data-batch-reset-readings]');
    reset.hidden = !state.selections.size;
    reset.textContent = `重置讀音 (${state.selections.size})`;
    body.innerHTML = renderBatchPassageLines(state);
    syncBatchHighlights();
    refreshBatchDetails(noAnim);
    body.scrollTop = scrollTop;
}

function applyBatchReading({ selectReading, selectOcc, selectAllChar }) {
    const { selections, rows } = _batchState;
    const index = Number(selectReading);
    if (selectAllChar) {
        for (const row of rows) {
            if (row.char === selectAllChar) selections.set(row.occIdx, index);
        }
    } else {
        selections.set(Number(selectOcc), index);
    }
    refreshBatchReadings();
    updateSearchUrl({ replace: true });
    const cls = selectAllChar ? '.batch-apply-all-btn' : '.batch-reading-select';
    $('batchInspectorSlot').querySelector(`${cls}[data-select-reading="${index}"]`)?.focus({ preventScroll: true });
}

function filterBatchRhyme(key) {
    batchActiveRhymeKey = batchActiveRhymeKey === key ? null : key;
    document.querySelectorAll('[data-rhyme-key]').forEach(row => {
        row.classList.toggle('is-focused', row.dataset.rhymeKey === batchActiveRhymeKey);
    });
    document.querySelector('[data-rhyme-group-reset]').hidden = !batchActiveRhymeKey;
    syncBatchHighlights();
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

function copyCurrentResultsTsv(btn) {
    if (!currentResults.length) return;
    const sorted = sortResults(currentResults, currentSort);
    const lines = ['字\t擬音\t拼音\t聲首\t諧聲域', ...sorted.map(it =>
        `${it.z || ''}\t${it.y || ''}\t${it.p || ''}\t${it.m || ''}\t${it.a || ''}`
    )];
    copyText(lines.join('\n'), btn);
}

function handleResultsClick(event) {
    const el = event.target.closest('button, [data-syl-cell], [data-occ-idx]');
    if (!el || el.disabled) return;
    const data = el.dataset;

    // 字典、批量標音與音節表共用的操作。
    if ('copyText' in data) return copyText(data.copyText, el);
    if ('exactSearch' in data) return applySearch(data.exactSearch, 'exact', true);
    if ('charSearch' in data) return applySearch(data.charSearch, 'default', true);
    if (data.applySample) return applyModeSample(data.applySample);
    if (data.openFilter) return toggleFilterPanel(true);
    if (data.retryExtra) {
        if (!dictionaryReady) return initDictionary();
        el.disabled = true;
        el.textContent = '重試中…';
        return ensureExtraLoaded({ forceRetry: true, silent: true });
    }
    if (event.currentTarget === $('syllableView')) return handleSyllableClick(data);
    if (_batchState) return handleBatchClick(el);

    if (data.clearAllFilters) return clearAllFilters(true);
    if (data.retryMode) return applySearch(currentQuery, data.retryMode);
    if (data.jumpResult) return jumpToResult(data.jumpResult);
    if (data.copyResults) return copyCurrentResultsTsv(el);
    if (data.page) return goToPage(data.page);
    if (el.classList.contains('export-btn')) return exportCard(el.closest('.result-card'));
    if (data.resultLayout && data.resultLayout !== resultLayout) {
        resultLayout = data.resultLayout;
        writeStorage(RESULT_LAYOUT_STORAGE_KEY, resultLayout);
        refreshResultView('[data-result-layout].is-active');
    }
}

function handleSyllableClick(data) {
    if (data.returnToSearch) return returnToDictionaryView();
    if (data.resetSylFilters) return clearSyllableSearch({ resetFilters: true });
    if (data.clearSylSearch) return clearSyllableSearch({ focus: true });
    if (data.sylVgroup) return updateSyllableState({ vGroup: data.sylVgroup, activeCellKey: null });
    if (data.sylMed) return updateSyllableState({ medial: data.sylMed, activeCellKey: null });
    if (data.sylMode) return updateSyllableState({ displayMode: data.sylMode });
    if (data.sylEmpty) return updateSyllableState({ hideEmpty: !syllableTableState.hideEmpty });
    if (data.sylJump) return jumpToSyllableGroup(data.sylJump);
    if (data.sylCell) return selectSyllableCell(data.sylCell, { scrollInspector: true });
    if (data.closeSylInspector) selectSyllableCell(syllableTableState.activeCellKey);
}

function handleBatchClick(el) {
    const data = el.dataset;
    if (data.batchExport) return exportCard(document.querySelector('.batch-passage-card'), el);
    if (data.batchCopy) return copyBatchOutput(data.batchCopy, el);
    if (data.batchStep) return stepBatchOcc(Number(data.batchStep), Boolean(data.batchStepPoly));
    if (data.jumpOcc) return selectBatchOcc(Number(data.jumpOcc), { focus: true });
    if (data.closeInspector) return selectBatchOcc(null);
    if (data.occIdx) {
        const i = Number(data.occIdx);
        return selectBatchOcc(i === _batchState.activeOcc ? null : i);
    }
    if (data.selectReading) return applyBatchReading(data);
    if (data.batchResetReadings) {
        _batchState.selections.clear();
        refreshBatchReadings();
        return updateSearchUrl({ replace: true });
    }
    if (data.rhymeGroupReset || data.rhymeGroupFilter) return filterBatchRhyme(data.rhymeGroupFilter || null);
    if (data.batchRuby && data.batchRuby !== batchRubyField) {
        batchRubyField = data.batchRuby;
        syncOptionButtons(document, 'batch-ruby', batchRubyField);
        const { rows, selections } = _batchState;
        document.querySelectorAll('.ruby-char[data-occ-idx]').forEach(ruby => {
            const item = getChosenReadingItem(rows[ruby.dataset.occIdx], selections);
            ruby.querySelector('rt').textContent = item[batchRubyField] || '—';
        });
    }
    if (data.batchParticles || (data.batchRhyme && data.batchRhyme !== batchRhymeMode)) {
        if (data.batchParticles) batchIgnoreParticles = !batchIgnoreParticles;
        else batchRhymeMode = data.batchRhyme;
        batchActiveRhymeKey = null;
        renderBatchResults(_batchState.text);
    }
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

function captureResultsScrollAnchor() {
    if (window.scrollY <= 0) return null;
    const search = document.querySelector('.search-container');
    const style = search ? getComputedStyle(search) : null;
    const visTop = (search && style?.position === 'sticky')
        ? Math.max(0, search.getBoundingClientRect().bottom)
        : 0;
    for (const el of document.querySelectorAll('#results .result-card[id]')) {
        const r = el.getBoundingClientRect();
        if (r.bottom > visTop + 4) return { kind: 'card', key: el.id, top: r.top };
    }
    for (const el of document.querySelectorAll('#results .reading-list details[data-result-index]')) {
        const r = el.getBoundingClientRect();
        if (r.bottom > visTop + 4) return { kind: 'row', key: el.dataset.resultIndex, top: r.top };
    }
    return null;
}

function refreshViewAfterExtraStateChange() {
    if (activePageView === 'syllable') {
        if (syllableTableState.activeCellKey) refreshSyllableInspector($('syllableInspectorSlot'));
        return;
    }
    if (currentMode === 'batch' && _batchState) {
        refreshBatchDetails();
        return;
    }
    if ((currentQuery || hasActiveFilters()) &&
        getSelectedMode() === currentMode) {
        const prevScrollY = window.scrollY;
        const anchor = captureResultsScrollAnchor();
        const openRows = Array.from(document.querySelectorAll('.reading-list details[open]'), row => row.dataset.resultIndex);
        const recordHistory = !!$('results').querySelector('[data-pending-history]');
        searchDict(false, { animate: false, keepPage: true, recordHistory, query: currentQuery });
        for (const index of openRows) {
            const row = document.querySelector(`.reading-list details[data-result-index="${index}"]`);
            if (row) {
                row.open = true;
                row._ensureBody?.();
            }
        }
        if (anchor) {
            const findTarget = () => anchor.kind === 'card'
                ? document.getElementById(anchor.key)
                : document.querySelector(`#results .reading-list details[data-result-index="${CSS.escape(anchor.key)}"]`);
            const measuredCards = [];
            if (anchor.kind === 'card') {
                for (const card of document.querySelectorAll('#results .result-card[id]')) {
                    card.style.contentVisibility = 'visible';
                    measuredCards.push(card);
                    if (card.id === anchor.key) break;
                }
            }
            const align = () => {
                const target = findTarget();
                if (!target) return false;
                const delta = target.getBoundingClientRect().top - anchor.top;
                if (Math.abs(delta) > 1) window.scrollBy(0, delta);
                return true;
            };
            if (align()) {
                const settledY = window.scrollY;
                requestAnimationFrame(() => {
                    if (Math.abs(window.scrollY - settledY) <= 1) align();
                    requestAnimationFrame(() => {
                        for (const card of measuredCards) card.style.contentVisibility = '';
                    });
                });
            } else {
                for (const card of measuredCards) card.style.contentVisibility = '';
                if (prevScrollY > 0) window.scrollTo(0, prevScrollY);
            }
        } else if (prevScrollY > 0) {
            window.scrollTo(0, prevScrollY);
        }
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
    const loadExtra = () => loadGzJson('extra.json.gz', source, null, { inWorker: true });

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

            let extraResult;
            let loadedFromCache = fromLocalCache;
            try {
                extraResult = await loadExtra();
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
                    extraResult = await loadExtra();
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
                }
            }
            return true;
        } catch (error) {
            console.error('擴充字典加載錯誤:', error);
            extraLoadFailed = true;
            refreshViewAfterExtraStateChange();
            return false;
        } finally {
            extraLoadPromise = null;
        }
    };

    extraLoadPromise = run();
    return extraLoadPromise;
}

async function initDictionary({ bypassCache = false } = {}) {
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
        if (input) input.placeholder = `下載基礎字庫… ${formatProgress(loaded, total)}`;
        setLoadProgress(total ? Math.round((loaded / total) * 100) : null);
    };

    try {
        if (btn) {
            btn.dataset.action = 'loading';
            btn.disabled = false;
            btn.textContent = pendingUserSearch ? '待查詢…' : '加載中…';
        }
        if (input) input.placeholder = '讀取本地字庫…';
        setLoadProgress(null);

        let source = await getDictionarySource({ bypassCache });
        if (input) input.placeholder = source.fromCache ? '讀取本地基礎字庫…' : '下載基礎字庫…';
        let baseResult;
        let reusableExtra = null;
        try {
            baseResult = await loadGzJson('base.json.gz', source, onBaseProgress);
            validateBaseData(baseResult.data, source);
        } catch (cacheErr) {
            if (cacheErr?.code !== 'DICT_MISMATCH') throw cacheErr;
            const previousSource = source;
            console.warn(previousSource.fromCache ? '本地基礎字庫無效，重新下載:' : '基礎字庫校驗不符，重新取得版本並下載:', cacheErr);
            const release = previousSource.fromCache
                ? await fetchDictionaryVersion({ bypassCache: true }).catch(() => toDictionaryMeta(previousSource))
                : await fetchDictionaryVersion({ bypassCache: true });
            source = createDictionarySource(release);
            if (!previousSource.fromCache && isSameDictionaryRelease(previousSource, release)) {
                source.bypassNetworkCache = true;
            }
            if (input) input.placeholder = '重新下載基礎字庫…';
            baseResult = await loadGzJson('base.json.gz', source, onBaseProgress);
            validateBaseData(baseResult.data, source);
            const cachedExtra = previousSource.fromCache ? previousSource.responses.get('extra.json.gz') : null;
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
        if (btn) {
            btn.disabled = false;
            btn.dataset.action = 'search';
            btn.textContent = '查詢';
        }
        syncSearchModeUI();

        const userTyped = getSearchInputValue().trim();
        if (pendingUserSearch) {
            pendingUserSearch = false;
            searchDict(true, { recordHistory: true });
        } else if (!userTyped) {
            loadFromUrl();
        } else if (welcomePage?.hidden) {
            renderWelcomePage(true);
        }

        if (source.fromCache) {
            scheduleDictionaryCacheRefresh(currentDictionarySource);
        }

        if (!source.hasExtra || activeViewNeedsExtra()) {
            // Persist both files after first use quietly in the background without popping toasts.
            scheduleIdleTask(() => ensureExtraLoaded({ silent: true }));
        }
    } catch (error) {
        console.error('基礎字典加載錯誤:', error);
        setLoadProgress(false);
        updateDataUpdatedAt([]);
        renderWelcomePage();
        if (input) input.placeholder = '加載字典失敗，請檢查網絡';
        if (btn) {
            btn.textContent = '重試';
            btn.dataset.action = 'retry';
            btn.disabled = false;
        }
    } finally {
        dictionaryLoading = false;
    }
}

function loadFromUrl() {
    const params = new URLSearchParams(window.location.search);
    const q = params.get('q') || '';
    const view = params.get('view');
    isSampleQuery = false;
    if (view === 'syllable') {
        if (q) setSearchInputValue(q);
        openSyllableTableView(false);
        return;
    }

    activePageView = 'dict';
    clearAllFilters(false, true);
    const state = window.history.state?.pboc;
    setSearchMode(params.get('mode') || state?.mode || 'default');
    if (getSelectedMode() === 'batch') {
        const batchText = q || state?.batch?.text || '';
        if (batchText) {
            _batchState = buildBatchState(batchText);
            if (Array.isArray(state?.batch?.selections)) {
                for (const [occIdx, rIdx] of state.batch.selections) {
                    const row = _batchState.rows[occIdx];
                    if (row && Number.isInteger(rIdx) && rIdx >= 0 && rIdx < row.items.length) {
                        _batchState.selections.set(occIdx, rIdx);
                    }
                }
            }
            setSearchInputValue(batchText);
            searchDict(false, { keepPage: true });
            return;
        }
    }
    if (state?.filters && getSelectedMode() !== 'batch') {
        for (const { dim } of FILTER_GROUPS) {
            for (const value of state.filters[dim] || []) {
                if (FILTER_LABELS.get(dim).has(value)) activeFilters[dim].add(value);
            }
        }
        pruneConflictingInitials();
    }
    currentSort = SORT_OPTIONS.find(o => o.value === state?.sort)?.value || 'default';
    if (state?.layout) resultLayout = state.layout === 'compact' ? 'compact' : 'full';
    currentPage = state?.page || 1;
    pageSize = normalizePageSize(state?.size || readStorage(PAGE_SIZE_STORAGE_KEY));
    if (q || hasActiveFilters()) {
        setSearchInputValue(q);
        searchDict(false, { keepPage: true });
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
        return `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer" class="annotation-link">${escapeHtml(cleanUrl)}</a>${formatText(url.slice(cleanUrl.length))}`;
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
        const meta = item.d?.[0] || '';
        const senses = item.d?.[1] || [];
        const note = item.n || '';
        return terms.every(t => meta.includes(t) || senses.some(m => m.includes(t)) || note.includes(t));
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

function renderSearchHistory(history = readSearchHistory()) {
    const container = $('searchHistory');
    if (!container) return;
    container.hidden = !history.length;
    if (!history.length) { container.replaceChildren(); return; }

    container.innerHTML = `
        <span class="search-history-title">最近查詢</span>
        <ul class="search-history-list">${history.map(h => {
            const safeQ = escapeHtml(h.query);
            const modeLabel = MODE_DEFAULTS[h.mode]?.label || h.mode;
            return `<li class="history-item" data-query="${safeQ}" data-mode="${escapeHtml(h.mode)}">
                <button class="history-item-btn" type="button" title="${safeQ}">
                    <span class="history-item-query">${safeQ}</span>
                    ${h.mode !== 'default' ? `<span class="history-item-mode">${escapeHtml(modeLabel)}</span>` : ''}
                </button>
                <button class="history-item-delete" type="button" title="刪除" aria-label="刪除此條歷史">${ICON_CLOSE}</button>
            </li>`;
        }).join('')}</ul>
        <button class="history-clear-btn" type="button" title="清空最近查詢">清空</button>`;
}

function sortResults(results, sortKey) {
    const field = SORT_OPTIONS.find(o => o.value === sortKey)?.field;
    if (!field || !results.length) return results;
    if (cachedSortedSource === results && cachedSortedKey === sortKey && cachedSortedList) {
        return cachedSortedList;
    }
    const sorted = [...results].sort((a, b) => {
        const va = a[field] || '';
        const vb = b[field] || '';
        if (!va !== !vb) return va ? -1 : 1;
        return zhCollator.compare(va, vb);
    });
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
    // 篩選與閱讀位置只附在這筆瀏覽記錄，不加入網址或新增後退步驟。
    const state = {};
    if (!isSyllable && currentMode === 'batch' && _batchState?.text) {
        state.pboc = {
            mode: 'batch',
            batch: {
                text: _batchState.text.length > 300 ? _batchState.text : undefined,
                selections: Array.from(_batchState.selections.entries()),
            },
        };
    } else if (!isSyllable && getSelectedMode() !== 'batch' && (q || hasActiveFilters())) {
        state.pboc = {
            filters: Object.fromEntries(FILTER_GROUPS.map(({ dim }) => [dim, [...activeFilters[dim]]])),
            mode: currentMode, sort: currentSort, layout: resultLayout, page: currentPage, size: pageSize,
        };
    }
    const sameQuery = new URLSearchParams(window.location.search).toString() === url.searchParams.toString();
    if (sameQuery) window.history.replaceState({ ...window.history.state, pboc: state.pboc }, '');
    else window.history[replace ? 'replaceState' : 'pushState'](state, '', url);
}

function pageWindow(page, totalPages) {
    const pages = new Set([1, totalPages]);
    for (let p = page - 2; p <= page + 2; p++) {
        if (p >= 1 && p <= totalPages) pages.add(p);
    }
    return Array.from(pages).sort((a, b) => a - b);
}

function renderSelectControl(labelText, options, selectedValue, attr) {
    return `<label class="pagination-select">${labelText}<span class="select-wrap"><select data-${attr}>${options.map(({ value, label }) =>
        `<option value="${escapeHtml(String(value))}"${value === selectedValue ? ' selected' : ''}>${escapeHtml(label)}</option>`
    ).join('')}</select></span></label>`;
}

function createPaginationBar(total, position = 'top') {
    const includeOptions = position === 'top';
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    const start = (currentPage - 1) * pageSize + 1;
    const end = Math.min(total, currentPage * pageSize);
    const bar = document.createElement('nav');
    bar.className = `pagination-bar ${position}`;
    bar.setAttribute('aria-label', includeOptions ? '結果顯示與分頁' : '頁尾分頁');

    const showSize = total > PAGE_SIZE_OPTIONS[0];
    const layoutHtml = includeOptions
        ? `<div class="view-switch result-layout" role="group" aria-label="結果顯示方式">${renderOptionButtons([
            { val: 'full', label: '詳解', title: '顯示完整字條' },
            { val: 'compact', label: '簡表', title: '對照讀音，點行展開釋義' },
        ], resultLayout, 'result-layout')}</div>`
        : '';
    const optionsHtml = includeOptions ? `<div class="pagination-options">
        ${showSize ? renderSelectControl('每頁', PAGE_SIZE_OPTIONS.map(s => ({ value: s, label: `${s}條` })), pageSize, 'page-size') : ''}
        ${renderSelectControl('<span class="sr-only">排序</span>', SORT_OPTIONS, currentSort, 'sort-select')}
        <button type="button" class="pagination-copy-btn" data-copy-results="tsv" title="複製全部 ${total} 條結果為 TSV（字／擬音／拼音／聲首／諧聲域）">${ICON_COPY}複製列表</button>
    </div>` : '';

    let pagesHtml = '';
    if (totalPages > 1) {
        const pageBtn = (label, page, disabled = false, ariaLabel = '') => {
            const attrs = page === currentPage ? 'class="is-active" aria-current="page"' : `data-page="${page}"`;
            return `<button type="button"${ariaLabel ? ` aria-label="${ariaLabel}"` : ''}${disabled ? ' disabled' : ''} ${attrs}>${label}</button>`;
        };
        let last = 0;
        const nums = pageWindow(currentPage, totalPages).map(page => {
            const gap = page - last > 1 ? '<span class="pagination-ellipsis">…</span>' : '';
            last = page;
            return gap + pageBtn(String(page), page);
        }).join('');
        pagesHtml = `<div class="pagination-pages">${
            pageBtn('‹ <span class="page-nav-label">上一頁</span>', currentPage - 1, currentPage === 1, '上一頁') +
            nums +
            pageBtn('<span class="page-nav-label">下一頁</span> ›', currentPage + 1, currentPage === totalPages, '下一頁')
        }</div>`;
    }

    const summary = totalPages > 1
        ? `<b>${start}–${end}</b> / ${total} 條`
        : `共 <b>${total}</b> 條`;
    bar.innerHTML = `<div class="result-overview"><span class="pagination-summary">${summary}</span>${layoutHtml}</div>${optionsHtml}${pagesHtml}`;
    if (pagesHtml) bar.classList.add('has-pages');
    return bar;
}

function renderMeaningPreview(item) {
    if (currentMode !== 'meaning' || !currentQuery) return '';
    const pattern = getHighlightMeaningRegex(currentQuery);
    if (!pattern) return '';
    for (const text of [item.d?.[0], ...(item.d?.[1] || []), item.n]) {
        if (!text) continue;
        const index = text.search(pattern);
        if (index < 0) continue;
        // 按碼點截取上下文，避免切斷擴展區漢字。
        const before = Array.from(text.slice(0, index));
        const after = Array.from(text.slice(index));
        const preview = (before.length > 10 ? '…' : '') + before.slice(-10).join('') +
            after.slice(0, 24).join('') + (after.length > 24 ? '…' : '');
        return `<small class="reading-preview">${highlightMeaningSearchTerm(preview)}</small>`;
    }
    return '';
}

function renderCopyButton(value, label, variant = 'banner') {
    if (!value) return '';
    const text = escapeHtml(value);
    const showLabel = variant === 'compact';
    const cls = showLabel ? 'btn-outline copy-btn' : variant === 'syllable' ? 'copy-btn syl-insp-copy-btn' : 'copy-btn';
    return `<button class="${cls}" type="button" data-copy-text="${text}" title="複製${label} ${text}" aria-label="複製${label}">${ICON_COPY}${showLabel ? `<span>${label}</span>` : ''}</button>`;
}

function renderEntryLinks(item, compact = false) {
    const enc = encodeURIComponent(item.z || '');
    const domain = escapeHtml(item.a);
    const rhymes = [item.s === 1 && '詩經韻', item.q === 1 && '戰國韻'].filter(Boolean);
    const zi = enc ? `<a class="${compact ? 'btn-outline' : 'zi-link'}" href="https://zi.tools/zi/${enc}" target="_blank" rel="noopener noreferrer" title="在字統網查閱字源">字統↗</a>` : '';
    let tags = '';
    if (domain) tags += `<button class="${compact ? 'btn-outline' : 'tag xiesheng-tag'}" type="button" data-exact-search="${domain}" title="點擊查找同諧聲域字">諧聲域：${domain}</button>`;
    if (rhymes.length && enc) tags += `<a class="${compact ? 'btn-outline' : 'tag rhyme-tag'}" href="https://suzukish.sakura.ne.jp/search/xianqin/index.php?yunzi=${enc}" target="_blank" rel="noopener noreferrer" title="查閱先秦兩漢韻部資料庫">見${rhymes.join('、')}↗</a>`;
    return { zi, tags };
}

function renderCompactMetaActions(item) {
    const { zi, tags } = renderEntryLinks(item, true);
    const initial = escapeHtml(item.m);
    const actions = renderCopyButton(item.y, '擬音', 'compact') + renderCopyButton(item.p, '拼音', 'compact')
        + (initial ? `<button type="button" class="btn-outline" data-exact-search="${initial}" title="查找同聲首字">聲首：${initial}</button>` : '')
        + tags + zi;
    return actions ? `<div class="reading-meta-actions">${actions}</div>` : '';
}

function renderExtraNotice(className) {
    return extraLoadFailed
        ? `<div class="${className} is-failed">釋義與注釋加載失敗<button type="button" class="btn-outline" data-retry-extra="true">重試</button></div>`
        : `<p class="${className}">正在加載釋義與注釋…</p>`;
}

function formatMissingChars(chars, separator) {
    const preview = chars.slice(0, 12).join(separator);
    return chars.length > 12 ? `${preview}…等${chars.length}字` : preview;
}

function createReadingList(items, startIndex) {
    const list = document.createElement('div');
    list.className = 'reading-list';
    list.innerHTML = `<div class="reading-columns" aria-hidden="true">
        <span>字頭</span><span>擬音</span><span>拼音</span><span>聲首</span><span>諧聲域</span>
    </div>`;
    items.forEach((item, i) => {
        const row = document.createElement('details');
        row.dataset.resultIndex = startIndex + i;
        const fields = [item.z, item.y, item.p, item.m, item.a].map(v => escapeHtml(v) || '—');
        row.innerHTML = `<summary class="reading-columns">
            <strong>${fields[0]}</strong><span><span class="sr-only">擬音</span>${fields[1]}</span>
            <span><span class="sr-only">拼音</span>${fields[2]}</span>
            <span><span class="sr-only">聲首</span>${fields[3]}</span>
            <span><span class="sr-only">諧聲域</span>${fields[4]}</span>
            ${renderMeaningPreview(item)}
        </summary>`;
        // 多達 200 條的簡表只在展開時排版長釋義。
        const ensureBody = () => {
            if (!row.open || row.querySelector('.card-body')) return;
            if (!extraLoaded) {
                if (!row.querySelector('.reading-loading')) {
                    row.insertAdjacentHTML('beforeend', renderExtraNotice('reading-loading'));
                }
                return;
            }
            row.querySelector('.reading-loading')?.remove();
            const body = document.createElement('div');
            body.className = 'card-body';
            body.innerHTML = renderCompactMetaActions(item) + renderItemSectionsHtml(item);
            row.appendChild(body);
        };
        row._ensureBody = ensureBody;
        row.addEventListener('toggle', ensureBody);
        list.appendChild(row);
    });
    return list;
}

function createResultIndex(items, startIndex) {
    const grouped = [];
    const byChar = new Map();
    items.forEach((it, i) => {
        const ch = it.z || '？';
        const reading = [it.y, it.p].filter(Boolean).join(' / ');
        let entry = byChar.get(ch);
        if (!entry) {
            entry = { ch, firstIdx: startIndex + i, readings: [] };
            byChar.set(ch, entry);
            grouped.push(entry);
        }
        if (reading) entry.readings.push(reading);
    });
    if (grouped.length < 2) return null;
    const nav = document.createElement('nav');
    nav.className = 'result-index';
    nav.setAttribute('aria-label', '本頁字頭索引');
    nav.innerHTML = `<span class="result-index-label" aria-hidden="true">本頁</span><div class="result-index-list">${grouped.map(g => {
        const tip = g.readings.length ? `${g.ch} ${g.readings.join('；')}` : g.ch;
        const countBadge = g.readings.length > 1 ? `<small>${g.readings.length}</small>` : '';
        return `<button type="button" class="result-index-btn" data-jump-result="${g.firstIdx}" title="${escapeHtml(tip)}">${escapeHtml(g.ch)}${countBadge}</button>`;
    }).join('')}</div>`;
    const list = nav.querySelector('.result-index-list');
    if (list) {
        const syncFade = () => {
            const maxScroll = list.scrollWidth - list.clientWidth;
            list.classList.toggle('has-fade-left', list.scrollLeft > 2);
            list.classList.toggle('has-fade-right', maxScroll > 2 && list.scrollLeft < maxScroll - 2);
        };
        list.addEventListener('scroll', syncFade, { passive: true });
        list.addEventListener('wheel', e => {
            if (Math.abs(e.deltaY) > Math.abs(e.deltaX) && list.scrollWidth > list.clientWidth) {
                const previous = list.scrollLeft;
                list.scrollLeft += e.deltaY;
                if (previous !== list.scrollLeft) e.preventDefault();
            }
        }, { passive: false });
        if (typeof ResizeObserver === 'function') new ResizeObserver(syncFade).observe(list);
        else requestAnimationFrame(syncFade);
    }
    return nav;
}

function jumpToResult(index) {
    const card = document.getElementById(`result-${index}`);
    if (!card) return;
    scrollBelowSearch(card);
    card.focus({ preventScroll: true });
    card.classList.remove('is-jump-target');
    void card.offsetWidth;
    card.classList.add('is-jump-target');
    card.addEventListener('animationend', () => card.classList.remove('is-jump-target'), { once: true });
}

function renderItemSectionsHtml(item) {
    const senses = item.d?.[1] || [];
    const rawLead = item.d?.[0] || '';
    const leadHtml = rawLead ? `<p class="meaning-lead-note">${parseLinks(rawLead, formatRichText)}</p>` : '';
    const annotationHtml = item.n ? renderAnnotation(item.n) : '';
    const listHtml = senses.length ? `<ol class="meanings-list">${senses.map((m, i) =>
        `<li><span class="sense-num">${i + 1}</span><span class="meaning-text">${parseLinks(m, formatRichText)}</span></li>`
    ).join('')}</ol>` : '';
    const sections = [];
    if (leadHtml || listHtml) sections.push(`<div class="section">${leadHtml}${listHtml}</div>`);
    if (annotationHtml) {
        sections.push(`<div class="section">
            <div class="section-header"><span class="section-label">注釋</span></div>
            <div class="text-block">${annotationHtml}</div>
        </div>`);
    }
    return sections.join('<div class="section-divider"></div>') || '<p class="empty-meaning">暫無釋義與注釋</p>';
}

function renderResultCard(item, idx, animate = true) {
    const card = document.createElement('div');
    card.className = 'result-card';
    card.lang = document.documentElement.lang;
    if (animate) card.style.animationDelay = `${Math.min(idx, 3) * 0.025}s`;
    else card.classList.add('no-anim');
    card.dataset.char = item.z || '';
    card.dataset.phonetic = item.y || '';
    const safeZ = escapeHtml(item.z) || '？';
    const safeM = escapeHtml(item.m);
    const { zi, tags } = renderEntryLinks(item);
    const reading = (value, label, cls) => `
        <div class="phonetic-row">
            <span class="phonetic-label">${label}</span>
            <span class="${cls}">${escapeHtml(value) || '—'}</span>
            ${renderCopyButton(value, label)}
        </div>`;
    const hasBody = Boolean(item.d?.[1]?.length || item.d?.[0] || item.n);

    card.innerHTML = `
        <div class="char-banner">
            <div class="char-glyph-wrap">
                <div class="char-glyph">${safeZ}</div>
                ${zi}
            </div>
            <div class="char-phonetics">
                ${reading(item.y, '擬音', 'phonetic-value')}
                ${reading(item.p, '拼音', 'pinyin-value')}
                ${item.m ? `
                <div class="phonetic-row">
                    <span class="phonetic-label">聲首</span>
                    <button class="initial-value initial-search" type="button" data-exact-search="${safeM}" title="點擊查找同聲首字">${safeM}</button>
                </div>` : ''}
            </div>
            <div class="char-banner-footer">
                ${tags ? `<div class="char-tags">${tags}</div>` : ''}
                <button class="export-btn" type="button" title="導出爲圖片" aria-label="導出爲圖片">${EXPORT_BUTTON_CONTENT}</button>
            </div>
        </div>
        ${extraLoaded && (hasBody || currentResults.length === 1) ? `<div class="card-body${hasBody ? '' : ' is-empty'}">${renderItemSectionsHtml(item)}</div>` : ''}`;
    return card;
}

function announceResults(text) {
    const el = $('resultsStatus');
    if (el && el.textContent !== text) el.textContent = text;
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
        const queryTitle = currentQuery ? `未找到「${escapeHtml(clipText(currentQuery, 28))}」` : '沒有符合條件的字頭';
        const subHint = hasActiveFilters() ? '試著移除部分音韻條件。'
            : currentMode === 'meaning' && /\s/.test(currentQuery) ? '每個關鍵詞都需命中，可減少關鍵詞再試。'
            : currentMode === 'exact' ? '精確模式需完整匹配單個字頭、擬音、拼音、聲首或諧聲域。'
            : currentMode === 'regex' ? '正則模式匹配字頭、擬音、拼音或諧聲域，可點上方符號快捷輸入。'
            : CJK_RE.test(currentQuery) ? '請試用繁體字或其他異體字。'
            : '請檢查拼寫，或縮短查詢詞。';
        const retryModes = !currentQuery ? []
            : currentMode === 'meaning' ? ['default']
                : [currentMode !== 'default' && 'default', CJK_RE.test(currentQuery) && 'meaning'].filter(Boolean);
        const retryLabels = { default: '默認查詢', meaning: '釋義反查' };
        const modeDef = MODE_DEFAULTS[currentMode];
        const sampleBtnHtml = modeDef && !hasActiveFilters() && currentQuery !== modeDef.text
            ? `<button type="button" class="btn-outline" data-apply-sample="${escapeHtml(currentMode)}">試試示例「${escapeHtml(clipText(modeDef.text, 12))}」</button>`
            : '';
        const actionsHtml = retryModes.map(m =>
            `<button type="button" class="btn-outline" data-retry-mode="${m}">${retryLabels[m]}</button>`
        ).join('') + sampleBtnHtml + (hasActiveFilters()
            ? `<button type="button" class="btn-outline is-danger" data-clear-all-filters="true">清除篩選</button>`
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

    const multiple = sortedResults.length > 1;
    if (multiple) resultsDiv.appendChild(createPaginationBar(sortedResults.length));
    if (currentMode === 'default' && !hasActiveFilters() && currentQuery && sortedResults.length >= 200) {
        resultsDiv.insertAdjacentHTML('beforeend',
            '<p class="broad-search-hint"><span>結果較多，可改用</span><button type="button" class="btn-outline" data-retry-mode="exact">精確查詢</button><button type="button" class="btn-outline" data-retry-mode="regex">正則查詢</button><button type="button" class="btn-outline" data-open-filter="true">音韻篩選</button><span>縮小範圍</span></p>');
    }
    if (currentMissingChars.length) {
        const preview = formatMissingChars(currentMissingChars, '、');
        resultsDiv.insertAdjacentHTML('beforeend',
            `<p class="missing-chars-notice"><span>未收錄：<strong>${escapeHtml(preview)}</strong></span><span class="missing-chars-hint">本表按傳世繁體字頭收錄</span></p>`);
    }
    if (!extraLoaded) resultsDiv.insertAdjacentHTML('beforeend', renderExtraNotice('extra-notice'));
    if (multiple && resultLayout === 'compact') {
        resultsDiv.appendChild(createReadingList(displayResults, startIndex));
    } else {
        if (displayResults.length >= RESULT_INDEX_MIN) {
            const index = createResultIndex(displayResults, startIndex);
            if (index) resultsDiv.appendChild(index);
        }
        const fragment = document.createDocumentFragment();
        displayResults.forEach((item, idx) => {
            const card = renderResultCard(item, idx, animate);
            card.id = `result-${startIndex + idx}`;
            card.tabIndex = -1;
            fragment.appendChild(card);
        });
        resultsDiv.appendChild(fragment);
    }

    if (sortedResults.length > pageSize) {
        resultsDiv.appendChild(createPaginationBar(sortedResults.length, 'bottom'));
    }

    announceResults(totalPages > 1 ? `共${sortedResults.length}條，第${currentPage}頁，共${totalPages}頁` : `找到${sortedResults.length}條`);
    if (updateUrl) updateSearchUrl({ replace: replaceUrl });
    if (shouldScroll) scrollToResults();
}

// 正則符號列、篩選條件與安全區會改變吸頂欄的實際遮擋高度。
function scrollBelowSearch(target, behavior = motionBehavior()) {
    const search = document.querySelector('.search-container');
    const style = getComputedStyle(search);
    const offset = style.position === 'sticky' ? search.offsetHeight + (parseFloat(style.top) || 0) : 0;
    target.style.scrollMarginTop = `${offset + 8}px`;
    target.scrollIntoView({ behavior, block: 'start' });
}

function scrollToResults() {
    scrollBelowSearch($('results'));
}

function refreshResultView(focusSelector, shouldScroll = false) {
    renderPaginatedResults(true, shouldScroll, { animate: false, replaceUrl: true });
    document.querySelector(focusSelector)?.focus({ preventScroll: true });
}

function goToPage(page) {
    const totalPages = Math.max(1, Math.ceil(currentResults.length / pageSize));
    const nextPage = Math.min(Math.max(1, parseInt(page, 10) || 1), totalPages);
    if (nextPage === currentPage) return;
    currentPage = nextPage;
    refreshResultView('.pagination-bar.top .pagination-pages button.is-active', true);
}

function changePageSize(value) {
    pageSize = normalizePageSize(value);
    writeStorage(PAGE_SIZE_STORAGE_KEY, String(pageSize));
    currentPage = 1;
    refreshResultView('[data-page-size]');
}

function changeSort(value) {
    if (currentSort === value) return;
    currentSort = value;
    currentPage = 1;
    refreshResultView('[data-sort-select]');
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

function searchDict(updateUrl = true, { replaceUrl = false, recordHistory = false, animate = true, keepPage = false, userTriggered = false, query = getSearchInputValue().trim() } = {}) {
    activePageView = 'dict';
    const mode = getSelectedMode();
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
    currentMissingChars = [];
    syncNavButtons();

    resultsDiv.replaceChildren();
    clearRegexError();

    renderSearchHistory([]);

    if (mode === 'batch') {
        renderBatchResults(query);
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
        if (userTriggered && NARROW_MQ?.matches) scrollToResults();
        return;
    }

    _batchState = null;
    batchActiveRhymeKey = null;
    const renderPendingExtra = label => {
        if (!extraLoadFailed) ensureExtraLoaded({ silent: true });
        const message = extraLoadFailed ? `${label}加載失敗` : `正在加載${label}…`;
        const retry = extraLoadFailed ? '<button type="button" class="btn-outline" data-retry-extra="true">重試</button>' : '';
        resultsDiv.innerHTML = `<div class="no-result"${recordHistory ? ' data-pending-history' : ''}>${message} ${retry}</div>`;
        announceResults(message);
        if (updateUrl) updateSearchUrl({ replace: replaceUrl });
    };
    if (activeFilters.att.size > 0 && !extraLoaded) return renderPendingExtra('先秦韻例');

    const finishOpts = { query, mode, updateUrl, replaceUrl, recordHistory, animate };
    let results = [];
    if (!query && hasFilter) {
        results = dictData.filter(itemMatchesPhonologyFilters);
    } else if (mode === 'meaning') {
        if (!extraLoaded) return renderPendingExtra('釋義與注釋');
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
            if (!extraLoaded && !results.some(itemMatchesPhonologyFilters)) return renderPendingExtra('聲首索引');
        } else {
            const tokens = query.split(/\s+/).flatMap(p =>
                (p.match(CJK_TOKEN_RE) || []).flatMap(m => CJK_RE.test(m) ? Array.from(m) : [m])
            );
            if (!tokens.length) tokens.push(query);

            const seen = new Set();
            const missingSet = new Set();
            tokens.forEach(val => {
                const isHan = CJK_RE.test(val);
                const valUpper = val.toUpperCase();
                const valLower = val.toLowerCase();
                const beforeLen = results.length;
                BASE_INDEX_KEYS.forEach(k => appendUnique(results, seen, exactIndexes[k].get(val)));
                if (valUpper !== val) appendUnique(results, seen, exactIndexes.a.get(valUpper));

                if (!isHan) {
                    const isDomainQuery = /^[A-Z0-9]+$/.test(valUpper);
                    const prefixHits = [];
                    const subHits = [];
                    if (isDomainQuery) {
                        for (const [domain, items] of exactIndexes.a) {
                            if (domain.startsWith(valUpper)) {
                                for (const it of items) prefixHits.push(it);
                            } else if (domain.includes(valUpper)) {
                                for (const it of items) subHits.push(it);
                            }
                        }
                    }
                    const pPrefixNeedle = `\0${valLower}`;
                    for (const item of dictData) {
                        if (seen.has(item)) continue;
                        const lc = item._lcYP;
                        if (!lc || !lc.includes(valLower)) continue;
                        if (lc.startsWith(valLower) || lc.includes(pPrefixNeedle)) prefixHits.push(item);
                        else subHits.push(item);
                    }
                    appendUnique(results, seen, prefixHits);
                    appendUnique(results, seen, subHits);
                } else if (results.length === beforeLen && !exactIndexes.z.has(val)) {
                    missingSet.add(val);
                }
            });
            if (missingSet.size && results.length) currentMissingChars = Array.from(missingSet);
        }
        if (hasFilter) results = results.filter(itemMatchesPhonologyFilters);
    }

    finishSearchResults(results, finishOpts);
    if (results.length > 0 && !extraLoaded && !extraLoadFailed) {
        ensureExtraLoaded({ silent: true });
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
                tableRow: ph.tableRow, medKey: ph.medKey, initial: ph.initial,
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

    for (const cell of cells.values()) {
        cell._searchText = cell.items.map(it =>
            `${(it.z || '').toLowerCase()}\0${it._lcYP || ''}\0${(it.a || '').toLowerCase()}`
        ).join('\n');
    }

    return (syllableGridCache = { cells, totalSyllables: seenSyl.size, views: [] });
}

function refreshSyllableInspector(slot, noAnim = true) {
    if (!slot) return;
    const key = syllableTableState.activeCellKey;
    const cell = key ? buildSyllableGrid().cells.get(key) : null;
    updateInspectorSlot(slot, renderSyllableInspector(cell), noAnim);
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
                <span class="batch-reading-meaning">${renderBatchReadingMeanings(it)}</span>
            </button>`;
        }).join('');
        return `
            <div class="syl-insp-group">
                <div class="syl-insp-group-header">
                    <span class="syl-insp-tone-badge ${toneCls}">${escapeHtml(sg.tone)}聲</span>
                    <span class="insp-phonetic">${escapeHtml(sg.y)}</span>
                    ${renderCopyButton(sg.y, '擬音', 'syllable')}
                    <span class="insp-pinyin">${escapeHtml(sg.p)}</span>
                    <span class="syl-insp-count">共${sg.items.length}字</span>
                    <button type="button" class="btn-outline syl-insp-lookup-btn" data-exact-search="${escapeHtml(sg.y)}" title="在字典中查看擬音 ${escapeHtml(sg.y)} 的全部條目">在字典中查看</button>
                </div>
                <div class="syl-insp-chars">${charsHtml}</div>
            </div>`;
    }).join('');

    return `
        <div class="inspector-panel">
            <div class="panel-header">
                <div class="inspector-title">
                    <strong class="syl-insp-coords">聲母 <span>${escapeHtml(cell.initial)}-</span><i aria-hidden="true">·</i>介音 <span>${escapeHtml(medDef?.label || '∅')}</span><i aria-hidden="true">·</i>韻基 <span>${escapeHtml(rowDef?.label || cell.tableRow)}</span></strong>
                    <span class="inspector-sub">共${sylGroups.length}小韻、${cell.items.length}條字音</span>
                </div>
                <div class="inspector-actions">
                    ${renderInspectorStatus()}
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
            ? `匹配 <b>${stats.matchedItemCount}</b> 條字音`
            : `未匹配到音節`;
    } else if ((syllableTableState.vGroup !== 'all' || syllableTableState.medial !== 'all') && stats) {
        subtitle.innerHTML = `<b>${stats.syllableCount}</b> 個音節、<b>${stats.itemCount}</b> 條字音`;
    } else {
        subtitle.innerHTML = `共<b>${totalSyllables}</b>個音節、<b>${dictData.length}</b>條字音`;
    }
}

function syllableItemMatches(it, q) {
    if (!q) return false;
    return Boolean(it._lcYP?.includes(q) || it.z?.toLowerCase().includes(q) || it.a?.toLowerCase().includes(q));
}

function renderSyllableCellInner(cell, displayMode, q = '') {
    return TONE_LIST.map(([tone, cls]) => {
        if (displayMode === 'ipa') {
            const groups = cell.sylByTone[tone];
            if (!groups.length) return '';
            return `<div>${groups.map(sg => {
                const hit = Boolean(q && sg.items.some(it => syllableItemMatches(it, q)));
                return `<span class="syl-ipa-pill ${cls}${hit ? ' is-hit' : ''}">${escapeHtml(sg.y)}<small>(${sg.items.length})</small></span>`;
            }).join('')}</div>`;
        }
        const list = cell.byTone[tone];
        if (!list.length) return '';
        const chars = list.map(it => {
            const ch = escapeHtml(it.z);
            return (q && syllableItemMatches(it, q)) ? `<mark class="syl-hit">${ch}</mark>` : ch;
        }).join('');
        return `<div class="syl-tone-span ${cls}" title="${tone}聲（${escapeHtml(list[0]?.y || '')}）">${chars}</div>`;
    }).join('');
}

function buildSyllableGridHtml(cells, searchOverride = syllableTableState.search) {
    const { vGroup, medial, displayMode, hideEmpty } = syllableTableState;
    const q = searchOverride.trim().toLowerCase();

    const filteredRows = SYLLABLE_RHYME_ROWS.filter(r => vGroup === 'all' || r.vGroup === vGroup);
    const filteredMeds = MEDIAL_DEFS.filter(m => medial === 'all' || m.key === medial);
    const cellMatchesSearch = cell => !q || cell._searchText.includes(q);

    const activeSubRows = [];
    const activeInitialSet = new Set();
    filteredRows.forEach(r => {
        const medRows = filteredMeds.filter(m => {
            let hasAny = false;
            for (const init of INITIAL_TO_GROUP.keys()) {
                const cell = cells.get(`${r.key}|${m.key}|${init}`);
                if (cell && cellMatchesSearch(cell)) {
                    hasAny = true;
                    activeInitialSet.add(init);
                }
            }
            return hasAny || !hideEmpty;
        });
        if (medRows.length) activeSubRows.push({ rowDef: r, medRows });
    });

    const visibleGroups = INITIAL_GROUP_DEFS.map(g => ({
        ...g,
        visibleInitials: g.initials.filter(init => !hideEmpty || activeInitialSet.has(init)),
    })).filter(g => g.visibleInitials.length > 0);
    const visibleInitials = visibleGroups.flatMap(g => g.visibleInitials);

    let cellCount = 0;
    let syllableCount = 0;
    let itemCount = 0;
    let matchedItemCount = 0;
    const groupsHtml = [];
    activeSubRows.forEach(({ rowDef, medRows }) => {
        let groupHtml = '';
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
                        if (syllableItemMatches(it, q)) matchedItemCount++;
                    }
                }
                return `<td class="syl-cell" data-syl-cell="${escapeHtml(cellKey)}" tabindex="-1" role="button" aria-pressed="false" title="點擊查看${escapeHtml(init)}-${escapeHtml(medDef.code)}${escapeHtml(rowDef.label)}的小韻與釋義">${renderSyllableCellInner(cell, displayMode, q)}</td>`;
            }).join('');

            groupHtml += `<tr class="syl-tr${mIdx === 0 ? ' is-group-start' : ''}">${leadCell}${medCell}${dataCells}</tr>`;
        });
        groupsHtml.push(groupHtml);
    });

    const stats = { cellCount, syllableCount, itemCount, matchedItemCount };
    if (!visibleInitials.length || !groupsHtml.length) {
        return {
            html: '<div class="no-result"><p class="no-result-title">可調整元音、介音或定位詞。</p><div class="no-result-actions"><button type="button" class="btn-outline" data-reset-syl-filters="true">重置篩選</button></div></div>',
            stats,
        };
    }

    const firstRows = groupsHtml.splice(0, SYL_GROUPS_PER_FRAME).join('');
    const groupHeadersHtml = visibleGroups.map(g => `<th colspan="${g.visibleInitials.length}" data-syl-group-head="${escapeHtml(g.key)}"><span class="syl-group-label">${escapeHtml(g.label)}</span></th>`).join('');
    const initHeadersHtml = visibleInitials.map(init => `<th scope="col">${escapeHtml(init)}-</th>`).join('');
    const jumpBarHtml = visibleGroups.length > 1 ? `
        <div class="syl-jump-bar">
            <span class="syl-jump-label">聲母組：</span>
            <div class="syl-jump-btns">${visibleGroups.map(g =>
                `<button type="button" class="syl-jump-btn" data-syl-jump="${escapeHtml(g.key)}">${escapeHtml(g.label)}</button>`
            ).join('')}</div>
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
                <tbody>${firstRows}</tbody>
            </table>
        </div>`,
        pendingRows: groupsHtml,
        stats,
    };
}

function getSyllableStickyLeft(wrap) {
    return (wrap.querySelector('.syl-corner-rime')?.offsetWidth || 68) +
        (wrap.querySelector('.syl-corner-med')?.offsetWidth || 26);
}

function jumpToSyllableGroup(groupKey) {
    if (!groupKey) return;
    const view = activeSyllableView();
    const wrap = view?.querySelector('.syllable-grid-wrap');
    const th = wrap?.querySelector(`th[data-syl-group-head="${CSS.escape(groupKey)}"]`);
    if (!wrap || !th) return;
    const targetLeft = Math.max(
        0,
        wrap.scrollLeft + (th.getBoundingClientRect().left - wrap.getBoundingClientRect().left) - getSyllableStickyLeft(wrap)
    );
    wrap.scrollTo({ left: targetLeft, behavior: motionBehavior() });
}

function activeSyllableView() {
    return syllableGridCache?.views[0]?.element;
}

function markActiveSyllableCell() {
    const view = activeSyllableView();
    if (!view) return;
    const prev = view.querySelector('.syl-cell.is-active');
    const key = syllableTableState.activeCellKey;
    const cell = key && view.querySelector(`[data-syl-cell="${CSS.escape(key)}"]`);
    setPressed(prev, false);
    setPressed(cell, true);

    // 整張表僅一格進入 Tab 順序，關閉詳情後仍可從原格繼續。
    const tab = view.querySelector('.syl-cell[tabindex="0"]');
    const target = cell || prev || tab || view.querySelector('[data-syl-cell]');
    if (tab && tab !== target) tab.tabIndex = -1;
    if (target) target.tabIndex = 0;
}

function scrollSyllableWrapToFirstHit(wrap) {
    if (!wrap) return false;
    const hit = wrap.querySelector('.syl-hit, .syl-ipa-pill.is-hit')?.closest('.syl-cell');
    if (!hit) return false;
    const bounds = wrap.getBoundingClientRect();
    const rect = hit.getBoundingClientRect();
    const headH = wrap.querySelector('thead')?.offsetHeight || 56;
    const stickyLeft = getSyllableStickyLeft(wrap);
    wrap.scrollTop += rect.top - bounds.top - headH - 12;
    wrap.scrollLeft += rect.left - bounds.left - stickyLeft - 12;
    return true;
}

function clearSyllableInPlaceHighlights(view, cells) {
    if (!view?.highlightedCells?.size) return;
    for (const td of view.highlightedCells) {
        const cell = cells.get(td.dataset.sylCell);
        if (cell) td.innerHTML = renderSyllableCellInner(cell, view.displayMode, '');
    }
    view.highlightedCells.clear();
}

function applySyllableSearchInPlace(view, cells, q) {
    if (view.pendingRows?.length) {
        view.element.querySelector('tbody')?.insertAdjacentHTML('beforeend', view.pendingRows.splice(0).join(''));
        delete view.element.dataset.incomplete;
        view.scheduled = false;
    }
    const prevHighlighted = view.highlightedCells || (view.highlightedCells = new Set());
    const nextHighlighted = new Set();
    let cellCount = 0;
    let matchedItemCount = 0;
    for (const td of view.element.querySelectorAll('.syl-cell[data-syl-cell]')) {
        const cell = cells.get(td.dataset.sylCell);
        if (!cell) continue;
        if (cell._searchText.includes(q)) {
            cellCount++;
            for (const it of cell.items) {
                if (syllableItemMatches(it, q)) matchedItemCount++;
            }
            td.innerHTML = renderSyllableCellInner(cell, view.displayMode, q);
            nextHighlighted.add(td);
        } else if (prevHighlighted.has(td)) {
            td.innerHTML = renderSyllableCellInner(cell, view.displayMode, '');
        }
    }
    view.highlightedCells = nextHighlighted;
    return { ...view.stats, cellCount, matchedItemCount };
}

// 先顯示表頭和首屏。切走時暫停，切回同一張表時接著填，不重建已排好的行。
function appendSyllableRows(view) {
    if (!view.pendingRows?.length || view.scheduled) return;
    view.scheduled = true;
    view.element.dataset.incomplete = '1';
    requestAnimationFrame(() => setTimeout(() => {
        view.scheduled = false;
        if (activePageView !== 'syllable' || view.element !== activeSyllableView()) return;
        const rows = view.pendingRows.splice(0, SYL_GROUPS_PER_FRAME);
        view.element.querySelector('tbody').insertAdjacentHTML('beforeend', rows.join(''));
        if (syllableTableState.activeCellKey) markActiveSyllableCell();
        if (view.needsHitScroll && scrollSyllableWrapToFirstHit(view.element.querySelector('.syllable-grid-wrap'))) {
            view.needsHitScroll = false;
        }
        syncSyllableGridPad();
        if (view.pendingRows.length) appendSyllableRows(view);
        else delete view.element.dataset.incomplete;
    }, 0));
}

function paintSyllableGrid() {
    syllableGridPaintPending = false;
    const slot = $('syllableGridSlot');
    if (!slot || activePageView !== 'syllable' || !dictData.length) return;

    const grid = buildSyllableGrid();
    const q = syllableTableState.search.trim().toLowerCase();
    const baseKey = syllableGridStateKey();
    const useInPlace = Boolean(q && !syllableTableState.hideEmpty);
    const key = (!q || useInPlace) ? baseKey : '';
    const prev = grid.views[0];
    const oldWrap = prev?.element.querySelector('.syllable-grid-wrap');
    const left = savedSyllableScroll?.left ?? oldWrap?.scrollLeft ?? 0;
    const top = savedSyllableScroll?.top ?? oldWrap?.scrollTop ?? 0;
    savedSyllableScroll = null;

    let next = key && grid.views.find(view => view.key === key);
    if (!next) {
        const { html, stats, pendingRows } = buildSyllableGridHtml(grid.cells, useInPlace ? '' : syllableTableState.search);
        const element = document.createElement('div');
        element.className = 'syl-grid-view';
        element.innerHTML = html;
        next = { key, displayMode: syllableTableState.displayMode, element, stats, pendingRows };
    }
    // 只保留當前表和上一張非搜尋表，清空搜尋或切回原顯示方式時直接復用。
    if (next !== prev) {
        const spare = grid.views.find(view => view !== next && view.key);
        grid.views = spare ? [next, spare] : [next];
        for (const child of Array.from(slot.children)) {
            if (child === spare?.element) {
                child.classList.add('is-cached');
                child.setAttribute('aria-hidden', 'true');
                if ('inert' in child) child.inert = true;
            } else if (child !== next.element) {
                child.remove();
            }
        }
        next.element.classList.remove('is-cached');
        next.element.removeAttribute('aria-hidden');
        if ('inert' in next.element) next.element.inert = false;
        if (!next.element.isConnected) slot.appendChild(next.element);
    }

    let displayStats = next.stats;
    if (useInPlace) {
        displayStats = applySyllableSearchInPlace(next, grid.cells, q);
    } else if (!q) {
        clearSyllableInPlaceHighlights(next, grid.cells);
    }
    next.needsHitScroll = false;

    updateSyllableSubtitle(grid.totalSyllables, displayStats);
    markActiveSyllableCell();
    appendSyllableRows(next);
    const wrap = next.element.querySelector('.syllable-grid-wrap');
    if (!wrap) return;
    const stickyLeft = getSyllableStickyLeft(wrap);
    wrap.style.setProperty('--syl-sticky-left', `${stickyLeft}px`);
    syncSyllableGridPad();
    if (q) {
        if (!scrollSyllableWrapToFirstHit(wrap) && next.pendingRows?.length) {
            next.needsHitScroll = true;
        }
    } else {
        wrap.scrollTo(left, top);
    }
}

function scheduleSyllableGridPaint() {
    if (syllableGridPaintPending) return;
    syllableGridPaintPending = true;
    requestAnimationFrame(() => setTimeout(paintSyllableGrid, 0));
}

function renderSyllableTable({ immediate = false } = {}) {
    const sylView = $('syllableView');
    if (!sylView) return;

    if (!dictData.length) {
        sylView.innerHTML = '<div class="no-result">正在加載音節表數據…</div>';
        return;
    }

    const { totalSyllables } = buildSyllableGrid();
    const { vGroup, medial, displayMode, search, hideEmpty } = syllableTableState;

    if (!sylView.querySelector('.syllable-table-container')) {
        sylView.innerHTML = `
            <div class="syllable-table-container">
                <div class="syllable-header-card">
                    <div class="panel-header syllable-header-top">
                        <div class="syllable-heading">
                            <button type="button" class="btn-outline syllable-return-btn" data-return-to-search="true" title="返回字典查詢" aria-label="返回字典查詢">${ICON_BACK}</button>
                            <div>
                                <h2 class="syllable-title">音節表</h2>
                                <p class="syllable-subtitle" role="status"></p>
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
                        <div class="syllable-switches">
                            <div class="view-switch" role="group" aria-label="主元音">${renderOptionButtons(SYL_VGROUP_OPTIONS, vGroup, 'syl-vgroup')}</div>
                            <button type="button" class="btn-outline syl-toggle-empty-btn" data-syl-empty="true">隱藏空行列</button>
                            <div class="view-switch" role="group" aria-label="介音">${renderOptionButtons(SYL_MED_OPTIONS, medial, 'syl-med')}</div>
                            <div class="view-switch" role="group" aria-label="顯示方式">${renderOptionButtons([
                                { val: 'char', label: '漢字' },
                                { val: 'ipa',  label: '擬音與字數' },
                            ], displayMode, 'syl-mode')}</div>
                        </div>
                        <div class="syl-search-wrap">
                            <input type="search" id="syllableSearchInput" class="syl-search-input"
                                   placeholder="查字頭、擬音、拼音或諧聲域" aria-label="表內定位" value="${escapeHtml(search)}">
                            <button type="button" id="syllableSearchClear" class="syl-search-clear" data-clear-syl-search="true" title="清空表內定位（Esc）" aria-label="清空表內定位"${search ? '' : ' hidden'}>${ICON_CLOSE}</button>
                        </div>
                    </div>
                </div>
                <div id="syllableGridSlot"><div class="no-result">正在排版音節表…</div></div>
                <div id="syllableInspectorSlot" class="inspector-drawer" hidden></div>
            </div>`;
    }

    const container = sylView.querySelector('.syllable-table-container');
    if (!search.trim() && vGroup === 'all' && medial === 'all') {
        updateSyllableSubtitle(totalSyllables);
    }
    syncOptionButtons(container, 'syl-vgroup', vGroup);
    syncOptionButtons(container, 'syl-med', medial);
    syncOptionButtons(container, 'syl-mode', displayMode);
    setPressed(container.querySelector('[data-syl-empty]'), hideEmpty);
    const searchEl = $('syllableSearchInput');
    if (searchEl && document.activeElement !== searchEl && searchEl.value !== search) {
        searchEl.value = search;
    }
    const clearEl = $('syllableSearchClear');
    if (clearEl) clearEl.hidden = !((searchEl ? searchEl.value : search).length);

    refreshSyllableInspector($('syllableInspectorSlot'));
    if (immediate) paintSyllableGrid();
    else scheduleSyllableGridPaint();
}

function buildBatchState(text) {
    const allChars = Array.from(text);
    const tokens = [];
    const rows = [];
    allChars.slice(0, BATCH_MAX_LENGTH).forEach(ch => {
        if (CJK_RE.test(ch)) {
            const occIdx = rows.length;
            rows.push({ occIdx, char: ch, items: exactIndexes.z.get(ch) || [] });
            tokens.push({ type: 'char', occIdx });
        } else {
            tokens.push({ type: 'punct', raw: ch });
        }
    });
    return { text, totalInputLen: allChars.length, tokens, rows, selections: new Map(), activeOcc: null, lastOcc: null, rhymeAnalysis: null };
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

function renderInspectorStatus() {
    if (extraLoaded) return '';
    return extraLoadFailed
        ? '<button type="button" class="btn-outline is-danger" data-retry-extra="true">重試加載釋義</button>'
        : '<span class="inspector-sub">正在加載釋義…</span>';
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
            return `<span class="batch-note-tag">[注]</span><span>${formatRichText(clipped, plainOpts)}</span>`;
        }
    }
    if (!extraLoaded) return '';
    return `<span class="batch-sense-empty">暫無釋義</span>`;
}

function renderBatchInspector(state) {
    if (state.activeOcc == null) return '';
    const row = state.rows[state.activeOcc];
    if (!row || !row.items.length) return '';

    const selectedIdx = state.selections.get(row.occIdx) ?? 0;
    const isMulti = row.items.length > 1;
    const sameCharCount = state.rows.filter(r => r.char === row.char).length;
    const safeChar = escapeHtml(row.char);
    const hasPrev = state.rows.slice(0, row.occIdx).some(r => r.items.length > 0);
    const hasNext = state.rows.slice(row.occIdx + 1).some(r => r.items.length > 0);
    const polyRows = state.rows.filter(r => r.items.length > 1);
    const polyPos = isMulti ? polyRows.findIndex(r => r.occIdx === row.occIdx) : -1;
    const hasPrevPoly = state.rows.slice(0, row.occIdx).some(r => r.items.length > 1);
    const hasNextPoly = state.rows.slice(row.occIdx + 1).some(r => r.items.length > 1);

    const readingsHtml = row.items.map((it, idx) => {
        const inner = `
            <span class="batch-reading-head">
                <span class="insp-phonetic">${escapeHtml(it.y || '—')}</span>
                <span class="insp-pinyin">${escapeHtml(it.p || '—')}</span>
                ${it.a ? `<span class="batch-reading-domain">${escapeHtml(it.a)}</span>` : ''}
            </span>
            <span class="batch-reading-meaning">${renderBatchReadingMeanings(it)}</span>`;
        if (!isMulti) {
            return `<li class="batch-reading-item is-static">${inner}</li>`;
        }
        return `
        <li class="batch-reading-item${idx === selectedIdx ? ' is-active' : ''}">
            <button type="button" class="batch-reading-select" aria-pressed="${idx === selectedIdx}" data-select-occ="${row.occIdx}" data-select-reading="${idx}">${inner}</button>
            ${sameCharCount > 1 ? `<button type="button" class="btn-outline batch-apply-all-btn" data-select-occ="${row.occIdx}" data-select-reading="${idx}" data-select-all-char="${safeChar}" title="將全篇所有“${safeChar}”均設為此讀音">全篇適用</button>` : ''}
        </li>`;
    }).join('');

    const inspBox = buildResizableBoxAttrs('inspector');
    const subText = isMulti
        ? `共${row.items.length}音${polyRows.length > 1 ? ` · 多音字 ${polyPos + 1}/${polyRows.length}` : ''}`
        : '';
    return `
        <div class="inspector-panel is-resizable-box${inspBox.cls}" data-resizable-panel="inspector"${inspBox.style}>
            ${renderResizeHandlesHtml('inspector', { bottomAnchored: true })}
            <div class="panel-header">
                <div class="inspector-title">
                    <span class="batch-inspector-char">${safeChar}</span>
                    ${renderInspectorStatus()}
                    ${subText ? `<span class="inspector-sub">${subText}</span>` : ''}
                </div>
                <div class="inspector-actions">
                    <button type="button" class="btn-outline insp-nav-btn" data-batch-step="-1" title="上一字（←）"${hasPrev ? '' : ' disabled'}>‹ 上一字</button>
                    <button type="button" class="btn-outline insp-nav-btn" data-batch-step="1" title="下一字（→）"${hasNext ? '' : ' disabled'}>下一字 ›</button>
                    ${hasPrevPoly ? `<button type="button" class="btn-outline insp-nav-btn" data-batch-step="-1" data-batch-step-poly="true" title="跳至上一處多音字（Shift+←）">‹ 上一多音</button>` : ''}
                    ${hasNextPoly ? `<button type="button" class="btn-outline insp-nav-btn" data-batch-step="1" data-batch-step-poly="true" title="跳至下一處多音字（Shift+→）">下一多音 ›</button>` : ''}
                    <a class="btn-outline" href="?q=${encodeURIComponent(row.char)}" target="_blank" rel="noopener noreferrer" title="在新分頁查閱“${safeChar}”完整詞條">查閱詞條↗</a>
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
        bucket.entries.push({ occIdx, char: row.char, item: chosen });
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
        return '<p class="batch-rhyme-empty">未檢出韻群</p>';
    }

    const hasAttestation = analysis.groups.some(g => g.entries.some(e => e.item.s === 1 || e.item.q === 1));
    const groupsHtml = analysis.groups.map(g => {
        const isFiltered = batchActiveRhymeKey === g.key;
        const wordsHtml = g.entries.map((e, idx) => {
            const attest = [e.item.s === 1 ? '詩' : '', e.item.q === 1 ? '戰' : ''].filter(Boolean).join('');
            const btn = `<button type="button" class="rhyme-word-btn" data-jump-occ="${e.occIdx}" title="定位並查看“${escapeHtml(e.char)}”釋義">${escapeHtml(e.char)}<small>(${escapeHtml(e.item.y)}${attest ? `·${attest}` : ''})</small></button>`;
            return idx === 0 ? btn : `<span class="rhyme-word-entry"><span class="rhyme-word-sep" aria-hidden="true">—</span>${btn}</span>`;
        }).join('');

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
                <span class="batch-rhyme-sub">同韻 <b>${analysis.groups.length}</b> 組${hasAttestation ? '（詩、戰表示先秦韻例）' : ''}</span>
                <button type="button" class="btn-outline is-danger" data-rhyme-group-reset="true"${batchActiveRhymeKey ? '' : ' hidden'}>顯示全部韻群</button>
            </div>
            <div class="batch-rhyme-groups">${groupsHtml}</div>
            ${renderResizeHandlesHtml('rhyme')}
        </div>`;
}

function renderBatchPassageLines(state) {
    const { rows, tokens, selections, rhymeAnalysis } = state;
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
        const classes = [
            'ruby-char',
            row.items.length > 1 && 'is-polyphone',
            selections.has(row.occIdx) && 'is-custom',
            rhymeGroup && `is-rhyme ${rhymeGroup.colorClass}`,
        ].filter(Boolean).join(' ');
        const badgeHtml = rhymeGroup ? `<sup class="rhyme-sup-tag">${escapeHtml(rhymeGroup.tag)}</sup>` : '';
        currentLine += `<ruby class="${classes}" data-occ-idx="${row.occIdx}" tabindex="-1" title="${escapeHtml(formatBatchRubyTitle(row, chosen, rhymeGroup))}">${safeChar}${badgeHtml}<rt>${escapeHtml(chosen[batchRubyField] || '—')}</rt></ruby>`;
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
    syncBatchCharCount();
    const { rows } = state;

    if (!rows.length) {
        resultsDiv.innerHTML = '<div class="no-result"><p class="no-result-title">請輸入包含漢字的原文</p><div class="no-result-actions"><button type="button" class="btn-outline" data-apply-sample="batch">試試《蒼頡篇》示例</button></div></div>';
        announceResults('未找到可標音的漢字，請輸入包含漢字的文本');
        return;
    }

    const totalChars = rows.length;
    const foundChars = rows.filter(r => r.items.length > 0).length;
    const polyphoneChars = rows.filter(r => r.items.length > 1).length;
    announceResults(`批量標音完成：共${totalChars}字，${foundChars}字有標音，${polyphoneChars}字為多音字`);
    const outputLimitNotice = state.totalInputLen > BATCH_MAX_LENGTH
        ? `<p class="batch-limit-notice batch-output-limit">本次結果、複製與導出僅含前${BATCH_MAX_LENGTH}字（含標點與換行），其餘${state.totalInputLen - BATCH_MAX_LENGTH}字未處理</p>`
        : '';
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
                <button type="button" class="batch-rhyme-opt-btn${batchRhymeMode === 'clause' && batchIgnoreParticles ? ' is-active' : ''}" aria-pressed="${batchRhymeMode === 'clause' && batchIgnoreParticles}" data-batch-particles="true"${batchRhymeMode === 'clause' ? '' : ' disabled'} title="${batchRhymeMode === 'clause' ? '句尾遇到虛詞時，自動取前一字為韻腳' : '僅在「句尾韻腳」模式下適用'}">忽略句尾虛詞</button>
                <button type="button" class="is-danger" data-batch-reset-readings="true" title="恢復所有手動修改的多音字為默認首音" hidden></button>
            </div>
            <div class="batch-actions-group">
                <button type="button" data-batch-copy="text" title="複製為標音文本">${ICON_COPY}複製文本</button>
                <button type="button" data-batch-copy="tsv" title="複製為TSV格式">${ICON_COPY}複製TSV</button>
                <button type="button" data-batch-export="true" title="導出段落注音為圖片">${EXPORT_BUTTON_CONTENT}</button>
            </div>
            ${outputLimitNotice}
        </div>`;

    const passageBox = buildResizableBoxAttrs('passage');
    const animCls = samePassage ? ' no-anim' : '';
    const unfoundChars = totalChars - foundChars;
    const firstPolyRow = rows.find(r => r.items.length > 1);
    const missingUnique = unfoundChars > 0 ? Array.from(new Set(rows.filter(r => !r.items.length).map(r => r.char))) : [];
    const missingPreview = formatMissingChars(missingUnique, '');
    const summaryItems = [
        `<span>共 ${totalChars} 字${unfoundChars ? ` · 未收錄 ${unfoundChars} 字（<span class="batch-missing-chars" title="本表按傳世繁體字頭收錄">${escapeHtml(missingPreview)}</span>）` : ''}</span>`,
        polyphoneChars > 0 && firstPolyRow
            ? `<button type="button" class="batch-summary-action" data-jump-occ="${firstPolyRow.occIdx}" title="跳至首處多音字並逐個校對">校對多音字 (${polyphoneChars})</button>`
            : '<span>點字查釋義</span>',
    ].filter(Boolean);
    const bodyHtml = `
        <div id="batchRhymeSlot"></div>
        <div class="batch-passage-card is-resizable-box${passageBox.cls}${animCls}" data-resizable-panel="passage" data-char="批量標音"${passageBox.style}>
            <div class="batch-passage-body"></div>
            ${renderResizeHandlesHtml('passage')}
        </div>`;

    resultsDiv.innerHTML = `
        <div class="batch-container">
            ${toolbarHtml}
            ${bodyHtml}
            <div class="batch-summary">${summaryItems.join('')}</div>
            <div id="batchInspectorSlot" class="inspector-drawer" hidden></div>
        </div>`;
    refreshBatchReadings(samePassage);
    if (prevBodyScrollTop) resultsDiv.querySelector('.batch-passage-body').scrollTop = prevBodyScrollTop;
}

function setupEventListeners() {
    document.addEventListener('click', e => {
        const link = e.target instanceof Element && e.target.closest('.welcome-toc a, .skip-link');
        if (!link || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        let target = $(link.hash.slice(1));
        if (link.classList.contains('skip-link') && activePageView === 'syllable') target = $('syllableView') || target;
        if (!target) return;
        e.preventDefault();
        scrollBelowSearch(target);
        target.focus({ preventScroll: true });
    });

    const resultsEl = $('results');
    const sylViewEl = $('syllableView');
    const NON_TEXT_INPUT_TYPES = new Set(['radio', 'checkbox', 'button', 'submit', 'reset', 'range', 'color', 'file']);
    const isTextEditable = el => el instanceof HTMLElement && (
        el.isContentEditable ||
        el.tagName === 'TEXTAREA' ||
        (el.tagName === 'INPUT' && !NON_TEXT_INPUT_TYPES.has((el.type || 'text').toLowerCase()))
    );
    const isFormControl = el => isTextEditable(el) || (el instanceof HTMLElement && (el.tagName === 'INPUT' || el.tagName === 'SELECT'));

    document.addEventListener('keydown', e => {
        if (e.defaultPrevented) return;
        const t = e.target;
        const textEditing = isTextEditable(t);
        if (e.key === '/' && !e.metaKey && !e.ctrlKey && !e.altKey && !textEditing) {
            e.preventDefault();
            (activePageView === 'syllable' ? $('syllableSearchInput') : getActiveInput())?.focus();
        } else if (e.key === 'Escape' && !e.isComposing) {
            if (activePageView === 'syllable' && (t?.id === 'syllableSearchInput' || !textEditing) &&
                (t?.value || syllableTableState.search)) {
                e.preventDefault();
                return clearSyllableSearch();
            }
            if (!textEditing || ((t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement) && !t.value)) {
                if (activePageView === 'dict' && currentMode === 'batch' && _batchState?.activeOcc != null) {
                    selectBatchOcc(null);
                } else if (activePageView === 'syllable' && syllableTableState.activeCellKey) {
                    selectSyllableCell(syllableTableState.activeCellKey);
                } else if (filterPanelOpen) {
                    toggleFilterPanel(false);
                }
            }
        } else if (!isFormControl(t) && !e.metaKey && !e.ctrlKey && !e.altKey) {
            if (activePageView === 'dict' && currentMode === 'batch' && _batchState &&
                (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
                if (stepBatchOcc(e.key === 'ArrowRight' ? 1 : -1, e.shiftKey)) e.preventDefault();
            } else if (activePageView === 'syllable' &&
                (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
                if (navigateSyllableCellByArrow(e.key)) e.preventDefault();
            }
        }
    });

    $('welcomeBtn')?.addEventListener('click', () => {
        if (activePageView !== 'dict' || currentQuery || hasActiveFilters() || window.location.search) resetToWelcome(false);
        else scrollToResults();
    });

    $('syllableTableBtn')?.addEventListener('click', () => {
        if (activePageView === 'syllable') {
            returnToDictionaryView();
        } else {
            openSyllableTableView(true);
        }
    });

    $('filterToggleBtn')?.addEventListener('click', () => toggleFilterPanel());

    $('ipaQuickBar')?.addEventListener('click', e => {
        const btn = e.target instanceof Element ? e.target.closest('[data-insert-ipa]') : null;
        if (!btn) return;
        const input = $('searchInput');
        if (!input) return;
        const sym = btn.dataset.insertIpa || '';
        const start = input.selectionStart ?? input.value.length;
        const end = input.selectionEnd ?? input.value.length;
        input.focus();
        input.setSelectionRange(start, end);
        let inserted = false;
        try { inserted = document.execCommand('insertText', false, sym); } catch (_e) { inserted = false; }
        if (!inserted) input.setRangeText(sym, start, end, 'end');
        isSampleQuery = false;
        syncClearButton();
    });

    $('activeFilterSummary')?.addEventListener('click', e => {
        if (!(e.target instanceof Element)) return;
        if (e.target.closest('[data-clear-all-filters]')) {
            clearAllFilters(true, false);
            revealSearchStart();
            $('filterToggleBtn').focus({ preventScroll: true });
            return;
        }
        const chip = e.target.closest('[data-remove-filter-dim]');
        if (chip) {
            const dim = chip.dataset.removeFilterDim;
            const set = activeFilters[dim];
            if (set) {
                set.delete(chip.dataset.removeFilterVal);
                if (dim === 'ig') pruneConflictingInitials();
                if (!dictionaryReady) {
                    renderPhonologyFilterPanel();
                } else {
                    searchDict(true, { animate: false, replaceUrl: true });
                    revealSearchStart();
                }
                ($('activeFilterSummary').querySelector('button') || $('filterToggleBtn')).focus({ preventScroll: true });
            }
        }
    });

    $('phonologyFilterPanel')?.addEventListener('click', e => {
        if (!(e.target instanceof Element)) return;
        const actionBtn = e.target.closest('[data-filter-action]');
        if (actionBtn) {
            if (actionBtn.dataset.filterAction === 'reset') clearAllFilters(dictionaryReady, false);
            else if (actionBtn.dataset.filterAction === 'close') toggleFilterPanel(false);
            else if (actionBtn.dataset.filterAction === 'toggle-all-inits') {
                filterShowAllInitials = !filterShowAllInitials;
                renderPhonologyFilterPanel();
                ($('phonologyFilterPanel').querySelector('[data-filter-action="toggle-all-inits"]')
                    || $('phonologyFilterPanel').querySelector('[data-filter-dim="init"]'))?.focus({ preventScroll: true });
            }
            return;
        }
        const pill = e.target.closest('[data-filter-dim]');
        if (pill) {
            const dim = pill.dataset.filterDim;
            const set = activeFilters[dim];
            const val = pill.dataset.filterVal;
            if (!set || !val) return;
            if (set.has(val)) {
                set.delete(val);
            } else {
                set.add(val);
                if (dim === 'init' && activeFilters.ig.size > 0 && !activeFilters.ig.has(INITIAL_TO_GROUP.get(val))) {
                    activeFilters.ig.clear();
                }
                if (dim === 'att' && extraLoadFailed && !extraLoaded) extraLoadFailed = false;
            }
            if (dim === 'ig') pruneConflictingInitials();
            if (!dictionaryReady) {
                pendingUserSearch = hasActiveFilters() || Boolean(getSearchInputValue().trim());
                const btn = $('searchBtn');
                if (btn?.dataset.action === 'loading') btn.textContent = pendingUserSearch ? '待查詢…' : '加載中…';
                renderPhonologyFilterPanel();
            } else {
                searchDict(true, { animate: false, replaceUrl: true });
            }
            // 重新繪製篩選面板後，鍵盤焦點仍停在剛才操作的選項。
            const selector = `[data-filter-dim="${dim}"][data-filter-val="${CSS.escape(val)}"]`;
            document.querySelector(selector)?.focus({ preventScroll: true });
        }
    });

    const isSylSearch = e => e.target instanceof HTMLInputElement && e.target.id === 'syllableSearchInput';
    const handleSyllableInput = e => {
        if (!isSylSearch(e)) return;
        const value = e.target.value;
        const clearEl = $('syllableSearchClear');
        if (clearEl) clearEl.hidden = !value.length;
        if (e.type === 'compositionend') syllableSearchComposing = false;
        else if (syllableSearchComposing || e.isComposing) return;
        if (syllableSearchTimer) clearTimeout(syllableSearchTimer);
        syllableSearchTimer = setTimeout(() => {
            syllableSearchTimer = null;
            syllableTableState.search = value;
            renderSyllableTable({ immediate: true });
        }, 150);
    };
    sylViewEl?.addEventListener('compositionstart', e => { if (isSylSearch(e)) syllableSearchComposing = true; });
    sylViewEl?.addEventListener('compositionend', handleSyllableInput);
    sylViewEl?.addEventListener('input', handleSyllableInput);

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
        if (e.currentTarget.dataset.action === 'retry') initDictionary({ bypassCache: true });
        else triggerUserSearch();
    });
    document.querySelector('.search-options')?.addEventListener('change', e => {
        if (e.target?.name !== 'searchMode') return;
        const prevMode = lastSelectedMode;
        const nextMode = getSelectedMode();
        const wasSample = isSampleQuery;
        lastSelectedMode = nextMode;
        revealSearchStart();
        if (wasSample) {
            isSampleQuery = false;
            const prevInput = prevMode === 'batch' ? batchInput : searchInput;
            if (prevInput) prevInput.value = '';
        } else if (prevMode !== nextMode) {
            if (nextMode === 'batch' && prevMode === 'default' && !batchInput?.value.trim() && searchInput?.value.trim() && CJK_RE.test(searchInput.value)) {
                if (batchInput) batchInput.value = searchInput.value;
            } else if (prevMode === 'batch' && nextMode === 'default' && !searchInput?.value.trim() && batchInput?.value.trim()) {
                const singleLine = cleanSpaces(batchInput.value);
                if (singleLine.length <= 100 && searchInput) searchInput.value = singleLine;
            }
        }
        syncSearchModeUI();
        if (nextMode === 'meaning' && dictionaryReady && !extraLoaded && !extraLoadFailed) {
            ensureExtraLoaded({ silent: true });
        }
        if (wasSample) {
            clearStaleSearchResults();
            return;
        }
        if (prevMode !== nextMode && dictionaryReady) {
            const activeVal = getSearchInputValue().trim();
            if (activeVal && (nextMode !== 'batch' || CJK_RE.test(activeVal))) {
                searchDict(true, { recordHistory: false });
                return;
            }
            if (!activeVal && nextMode !== 'batch' && hasActiveFilters()) {
                searchDict(true, { animate: false, replaceUrl: true });
                return;
            }
        }
        if (prevMode !== nextMode) clearStaleSearchResults();
    });
    syncSearchModeUI();
    const syncSyllableStickyOffset = () => {
        const wrap = activeSyllableView()?.querySelector('.syllable-grid-wrap');
        if (wrap) wrap.style.setProperty('--syl-sticky-left', `${getSyllableStickyLeft(wrap)}px`);
    };
    NARROW_MQ?.addEventListener?.('change', () => {
        syncSearchModeUI();
        syncSyllableStickyOffset();
    });

    $('dismissUpdateBtn')?.addEventListener('click', () => {
        const bar = $('updateBar');
        if (bar) bar.hidden = true;
    });

    const handleContainerKeydown = e => {
        if ((e.key !== 'Enter' && e.key !== ' ') || !(e.target instanceof Element)) return;
        const target = e.target.closest('[data-syl-cell], [data-occ-idx]');
        if (target) {
            e.preventDefault();
            target.click();
        }
    };
    resultsEl?.addEventListener('click', handleResultsClick);
    sylViewEl?.addEventListener('click', handleResultsClick);
    resultsEl?.addEventListener('change', e => {
        if (!(e.target instanceof HTMLSelectElement)) return;
        if ('pageSize' in e.target.dataset) changePageSize(e.target.value);
        else if ('sortSelect' in e.target.dataset) changeSort(e.target.value);
    });
    resultsEl?.addEventListener('keydown', handleContainerKeydown);
    sylViewEl?.addEventListener('keydown', handleContainerKeydown);

    const getResizeHandle = target => (target instanceof Element && target.hasAttribute('data-resize-box') ? target : null);
    const resetBatchBoxSize = (key, panel) => {
        if (!panel || !(key in batchBoxHeights)) return;
        batchBoxHeights[key] = null;
        panel.classList.add('no-anim');
        panel.style.height = '';
        panel.classList.remove('is-user-sized');
        if (key === 'inspector') syncInspectorPadding($('batchInspectorSlot'));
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
            if (bottomAnchored) syncInspectorPadding($('batchInspectorSlot'));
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
        } else if (e.target.closest('.history-item-btn')) {
            applyHistoryItem(item);
        }
    });

    if (!welcomePage?.hidden) renderSearchHistory();

    window.addEventListener('popstate', () => {
        if (dictionaryReady) loadFromUrl();
    });

    const searchContainer = document.querySelector('.search-container');
    if (searchContainer) {
        let stickyTicking = false;
        const syncStickyState = () => {
            stickyTicking = false;
            const stuck = !searchContainer.classList.contains('is-batch') &&
                activePageView !== 'syllable' &&
                window.scrollY > 12 &&
                searchContainer.getBoundingClientRect().top <= 1;
            searchContainer.classList.toggle('is-stuck', stuck);
        };
        window.addEventListener('scroll', () => {
            if (!stickyTicking) { stickyTicking = true; requestAnimationFrame(syncStickyState); }
        }, { passive: true });
        syncStickyState();
    }
}

setupEventListeners();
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
