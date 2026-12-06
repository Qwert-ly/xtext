import re, json, gzip
from hashlib import sha256
from datetime import datetime, timezone
from pathlib import Path


def parse_def(text):
    text = str(text).strip()
    if not text:
        return []

    nums = list(re.finditer(r'\d+', text))
    split = []
    e = 1
    found_first = False

    end = set('。！!？?；;： \n\t\r　”"’\'」』》〉】〕］]｝}）)')

    for n in nums:
        val = int(n.group())
        s = n.start()

        if not found_first:
            if val == 1:
                if s == 0 or text[s - 1] in end:
                    split.append(n)
                    e = 2
                    found_first = True
        else:
            if e - 1 <= val <= e + 1:
                if s > 0 and text[s - 1] in end:
                    split.append(n)
                    e = val + 1

    if not split:
        return ["", [text]]

    result_meta = ""
    result = []

    s_ = split[0].start()
    if s_ > 0:
        meta = text[:s_].strip()
        if meta:
            result_meta = meta

    for i in range(len(split)):
        start_i = split[i].end()
        if i + 1 < len(split):
            end_i = split[i + 1].start()
        else:
            end_i = len(text)

        part = text[start_i:end_i].strip()
        if part:
            result.append(part)

    return [result_meta, result]


def parse_xiaoyun_chars(text):
    text = str(text).strip()
    if not text:
        return []

    result = []
    # (.) 捕获任意单个字符
    # (?:\{([^}]+)\})? 匹配可选的 {...}，并捕获其中的注释内容
    for m in re.finditer(r'(.)(?:\{([^}]+)\})?', text):
        char = m.group(1)
        note = m.group(2) if m.group(2) else ""
        result.append({
            "字": char,
            "注釋": note
        })

    return result


INITIAL_TO_XSY = {
    'p': 'P', 'pʰ': 'P', 'b': 'P',
    'm': 'M', 'm̥': 'M',
    't': 'T', 'st': 'T', 'tʰ': 'T', 'd': 'T',
    'n': 'N', 'n̥': 'N',
    'ts': 'TS', 'tsʰ': 'TS', 'dz': 'TS', 's': 'TS',
    'l': 'L', 'l̥': 'L', 'sl': 'L', 'ml': 'L',
    'r': 'R', 'r̥': 'R', 'C.r': 'R',
    'j': 'J', 'j̊': 'J', 'kj': 'J', 'kʰj': 'J', 'mj': 'J', 'sj': 'J', 'hj': 'J',
    'k': 'K', 'kʰ': 'K', 'g': 'K',
    'ŋ': 'NG', 'ŋ̊': 'NG',
    'h': 'H',
    'ʔ': 'Q',
    'w': 'W', 'ẘ': 'W', 'kw': 'W', 'kʰw': 'W', 'gw': 'W', 'ŋw': 'W', 'ŋ̊w': 'W', 'ʔw': 'W',
}
VOWEL_TO_XSY = {'a': 'A', 'ia': 'A', 'e': 'E', 'i': 'I', 'ə': 'Y', 'u': 'U', 'o': 'O'}
CODA_TO_XSY = {
    '': '', 'w': 'W', 'wk': 'W', 'p': 'P', 'ps': 'P',
    'ŋ': 'NG', 'k': 'K', 'n': 'N', 'r': 'R', 's': 'T', 't': 'T', 'j': 'J', 'm': 'M',
}
VALID_MEDIALS = {'', 'r', 'ˤ', 'ˤr'}
SYLLABLE_RE = re.compile(r'^([^aeiouə]+)(ia|[aeiouə])(.*)$')
IPA_TO_PINYIN_RE = re.compile(r'[ŋẘəʔˤʰ\u030a\u0325]')
IPA_TO_PINYIN_MAP = {
    'ŋ': 'ng', 'ẘ': 'wh', 'ə': 'y', 'ʔ': 'q', 'ˤ': "'",
    'ʰ': 'h', '\u030a': 'h', '\u0325': 'h',
}


def derive_pinyin_and_xsy(ipa):
    s = str(ipa or '').strip()
    m = SYLLABLE_RE.match(s)
    if not m:
        return '', ''
    onset, vowel, tail = m.groups()
    r_prefix = next((p for p in ('C.r', 'r̥', 'r') if onset.startswith(p)), None)
    if r_prefix:
        initial = r_prefix
        med = onset[len(r_prefix):]
    else:
        m2 = re.match(r'^(.+?)(ˤ?r?)$', onset)
        if not m2:
            return '', ''
        initial, med = m2.groups()

    coda = tail[:-1] if tail.endswith(('ʔ', 'h')) else tail
    xsy_init = INITIAL_TO_XSY.get(initial)
    xsy_vowel = VOWEL_TO_XSY.get(vowel)
    xsy_coda = CODA_TO_XSY.get(coda)
    if not xsy_init or not xsy_vowel or xsy_coda is None or med not in VALID_MEDIALS:
        return '', ''

    pinyin = IPA_TO_PINYIN_RE.sub(lambda ch: IPA_TO_PINYIN_MAP[ch.group(0)], s)
    return pinyin, xsy_init + xsy_vowel + xsy_coda


def verify_base_derivation(records):
    mismatches = []
    for i, r in enumerate(records):
        y = str(r.get('y', ''))
        expected_p = str(r.get('p', ''))
        expected_a = str(r.get('a', ''))
        derived_p, derived_a = derive_pinyin_and_xsy(y)
        if derived_p != expected_p or derived_a != expected_a:
            mismatches.append((i, r.get('z', ''), y, (expected_p, expected_a), (derived_p, derived_a)))
    if mismatches:
        preview = '\n'.join(
            f"  #{i} {z} ({y}): 表格=({ep}, {ea}) != 推导=({dp}, {da})"
            for i, z, y, (ep, ea), (dp, da) in mismatches[:20]
        )
        raise ValueError(f"发现 {len(mismatches)} 条记录的拼音或谐声域与拟音推导规则不一致:\n{preview}")


def pack_base_records(records):
    runs = []
    for r in records:
        z = str(r.get('z', ''))
        y = str(r.get('y', ''))
        if len(z) == 1:
            if runs and runs[-1][0] == y and isinstance(runs[-1][1], str):
                runs[-1][1] += z
            else:
                runs.append([y, z])
        else:
            if runs and runs[-1][0] == y and isinstance(runs[-1][1], list):
                runs[-1][1].append(z)
            else:
                runs.append([y, [z]])
    return runs


def fnv1a_hex(lines):
    h = 0x811C9DC5
    for line in lines:
        for ch in line:
            cp = ord(ch)
            h = ((h ^ (cp & 0xFFFF)) * 0x01000193) & 0xFFFFFFFF
            if cp > 0xFFFF:
                h = ((h ^ (cp >> 16)) * 0x01000193) & 0xFFFFFFFF
        h = ((h ^ 10) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def compute_base_sig(records):
    return fnv1a_hex(
        f"{r.get('z', '')}\t{r.get('y', '')}\t{r.get('p', '')}\t{r.get('a', '')}"
        for r in records
    )


def compute_extra_sig(records):
    def fmt(r):
        d = r.get('d')
        d_meta = d[0] if isinstance(d, list) and len(d) > 0 and isinstance(d[0], str) else ''
        d_len = len(d[1]) if isinstance(d, list) and len(d) > 1 and isinstance(d[1], list) else 0
        d0 = d[1][0] if d_len > 0 and isinstance(d[1][0], str) and d[1][0] else ''
        n = r.get('n', '') if isinstance(r.get('n'), str) else ''
        return f"{r.get('m', '')}\t{r.get('s', '')}\t{r.get('q', '')}\t{d_meta}\t{d_len}\t{ord(d0[0]) if d0 else 0}\t{ord(n[0]) if n else 0}"
    return fnv1a_hex(fmt(r) for r in records)


def main():
    import pandas as pd

    df_d = pd.read_excel('上古汉语音节表.xlsx', sheet_name='字典表', keep_default_na=False, engine='openpyxl')
    df_x = pd.read_excel('上古汉语音节表.xlsx', sheet_name='小韻表', keep_default_na=False, engine='openpyxl')

    notes = {}
    for _, row in df_x.iterrows():
        ipa = str(row.get('IPA', '')).strip()
        parsed_c = parse_xiaoyun_chars(row.get('字', ''))
        for i in parsed_c:
            if i["注釋"]:
                notes[(i["字"], ipa)] = i["注釋"]

    df_d['小韻表注釋'] = df_d.apply(lambda row: notes.get((str(row.get('字')).strip(), str(row.get('音', '')).strip()), ""), axis=1)
    df_d['釋義'] = df_d['釋義'].apply(parse_def)

    for col in ['先秦字頻（歸一化）', '西周字頻（歸一化）', '小韻表注釋', '推導音韻地位', '推導中古音']:
        if col in df_d.columns:
            df_d = df_d.drop(columns=[col])

    records = df_d.to_dict(orient='records')

    # 剔除空值
    cleaned_records = []
    for r in records:
        cleaned_r = {}
        for k, v in r.items():
            if v != "" and v is not None and v != []:
                if k == '釋義' and isinstance(v, list) and len(v) == 2:
                    if not v[0] and not v[1]:
                        continue  # 说明和义项都空，不保留
                cleaned_r[k] = v
        cleaned_records.append(cleaned_r)

    with open('上古汉语音节表.json', 'w', encoding='utf-8') as f:
        json.dump(cleaned_records, f, ensure_ascii=False, separators=(',', ':'))

    key_map = {
        "字": "z", "音": "y", "拼音": "p", "諧聲域": "a", "見詩經韻": "s", "見戰國韻": "q", "聲首": "m", "釋義": "d", "注釋": "n"
    }

    BASE_KEYS = {'z', 'y', 'p', 'a'}
    EXTRA_KEYS = {'m', 's', 'q', 'd', 'n'}

    base_records = []
    extra_records = []

    for r in cleaned_records:
        br = {}
        er = {}
        for k, v in r.items():
            short_key = key_map.get(k, k)
            if v == "√":
                v = 1
            if short_key in BASE_KEYS:
                br[short_key] = v
            elif short_key in EXTRA_KEYS:
                er[short_key] = v

        base_records.append(br)
        extra_records.append(er)

    verify_base_derivation(base_records)
    packed_base = pack_base_records(base_records)

    with gzip.open('base.json.gz', 'wb', compresslevel=9) as f_out:
        f_out.write(json.dumps(packed_base, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))

    with gzip.open('extra.json.gz', 'wb', compresslevel=9) as f_out:
        f_out.write(json.dumps(extra_records, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))

    with (Path('.') / 'data-version.json').open('w', encoding='utf-8') as f_out:
        json.dump({
            'version': datetime.now().strftime('%Y-%m-%d'),
            'updatedAt': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'count': len(base_records),
            'baseSig': compute_base_sig(base_records),
            'extraSig': compute_extra_sig(extra_records),
            'files': {
                name: {'sha256': sha256(gzip.decompress(Path(name).read_bytes())).hexdigest()}
                for name in ('base.json.gz', 'extra.json.gz')
            },
        }, f_out, ensure_ascii=False, separators=(',', ':'))


def update_web_assets(check):
    """Prepare the existing docs files for publication; does not export dictionary data."""
    docs = Path(__file__).resolve().parent / 'docs'
    assets = (
        'index.html', 'styles.css', 'script.js', 'vendor/html-to-image.min.js',
        'manifest.webmanifest', 'icons/icon-192.png', 'icons/icon-512.png',
        'icons/icon-maskable-192.png', 'icons/icon-maskable-512.png',
    )
    generated = r'// BEGIN GENERATED APP ASSETS.*?// END GENERATED APP ASSETS'
    digest = lambda data: sha256(data).hexdigest()
    files = {name: (docs / name).read_bytes() for name in assets}
    # Hash the LF representation published by Git, independent of Windows checkout settings.
    for name in assets:
        if name.endswith(('.html', '.css', '.js', '.webmanifest')):
            files[name] = files[name].replace(b'\r\n', b'\n')
    vendor_revision = digest(files['vendor/html-to-image.min.js'])[:16]
    script, count = re.subn(
        r"const IMAGE_EXPORT_URL = 'vendor/html-to-image\.min\.js(?:\?v=[^']*)?';",
        f"const IMAGE_EXPORT_URL = 'vendor/html-to-image.min.js?v={vendor_revision}';",
        files['script.js'].decode('utf-8'),
    )
    if count != 1:
        raise ValueError('Cannot locate IMAGE_EXPORT_URL')
    files['script.js'] = script.encode('utf-8')
    html = files['index.html'].decode('utf-8')
    for attribute, name in (('href', 'styles.css'), ('src', 'script.js')):
        html, count = re.subn(
            rf'{attribute}="{re.escape(name)}(?:\?v=[^"]*)?"',
            f'{attribute}="{name}?v={digest(files[name])[:16]}"', html,
        )
        if count != 1:
            raise ValueError(f'Cannot locate {name} in index.html')
    files['index.html'] = html.encode('utf-8')
    hashes = {name: digest(body) for name, body in files.items()}
    worker = (docs / 'sw.js').read_text(encoding='utf-8')
    template, count = re.subn(generated, '// GENERATED APP ASSETS', worker, flags=re.S)
    if count != 1:
        raise ValueError('Cannot locate generated asset block in sw.js')
    version = 'v19-' + digest((template + json.dumps(hashes, sort_keys=True)).encode())[:16]
    block = ('// BEGIN GENERATED APP ASSETS (python xlsx2json.py --web-assets)\n'
             f"const APP_VERSION = '{version}';\n"
             'const APP_ASSETS = ' + json.dumps(hashes, ensure_ascii=False, indent=2) + ';\n'
             '// END GENERATED APP ASSETS')
    files['sw.js'] = re.sub(generated, lambda _: block, worker, flags=re.S).encode('utf-8')
    changed = [name for name, data in files.items() if (docs / name).read_bytes() != data]
    if check and changed:
        raise SystemExit('Outdated web assets; run python xlsx2json.py --web-assets: ' + ', '.join(changed))
    if not check:
        for name in changed:
            (docs / name).write_bytes(files[name])
    print(f'{version}: ' + ('verified' if check else f'updated {len(changed)} files'))


update_web_assets(False)
main()
