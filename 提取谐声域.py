import re
import pandas as pd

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


def parse(ipa):
    s = str(ipa or '').strip()
    m = SYLLABLE_RE.match(s)
    if not m:
        return ''
    onset, vowel, tail = m.groups()

    r_prefix = next((p for p in ('C.r', 'r̥', 'r') if onset.startswith(p)), None)
    if r_prefix:
        initial = r_prefix
        med = onset[len(r_prefix):]
    else:
        m2 = re.match(r'^(.+?)(ˤ?r?)$', onset)
        if not m2:
            return ''
        initial, med = m2.groups()

    if tail.endswith(('ʔ', 'h')):
        coda = tail[:-1]
    else:
        coda = tail

    声 = INITIAL_TO_XSY.get(initial)
    元 = VOWEL_TO_XSY.get(vowel)
    尾 = CODA_TO_XSY.get(coda)
    if not 声 or not 元 or 尾 is None or med not in VALID_MEDIALS:
        return ''
    return 声 + 元 + 尾


if __name__ == '__main__':
    df_d = pd.read_excel('上古汉语音节表.xlsx', sheet_name='字典表', keep_default_na=False, engine='openpyxl')
    for idx, row in df_d.iterrows():
        ipa = str(row.get('音', '')).strip()
        xsy = parse(ipa)
        df_d.at[idx, '諧聲域'] = xsy

    df_d.to_excel('上古汉语音节表_輸出.xlsx', sheet_name='字典表', index=False, engine='openpyxl')
