#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

FLORES_DIR = Path('data/raw/flores200/flores200_dataset')

PREFERRED_LANGS = [
    'deu_Latn','fra_Latn','spa_Latn','ita_Latn','por_Latn','nld_Latn','swe_Latn','dan_Latn','fin_Latn','est_Latn',
    'pol_Latn','ces_Latn','slk_Latn','slv_Latn','hrv_Latn','hun_Latn','ron_Latn','ell_Grek','bul_Cyrl','rus_Cyrl',
    'ukr_Cyrl','srp_Cyrl','tur_Latn','azj_Latn','kaz_Cyrl','uzn_Latn','arb_Arab','ars_Arab','ary_Arab','arz_Arab',
    'heb_Hebr','pes_Arab','pbt_Arab','urd_Arab','hin_Deva','ben_Beng','tam_Taml','tel_Telu','mal_Mlym','mar_Deva',
    'guj_Gujr','pan_Guru','sin_Sinh','nep_Deva','zho_Hans','zho_Hant','jpn_Jpan','kor_Hang','vie_Latn','tha_Thai',
    'lao_Laoo','khm_Khmr','mya_Mymr','ind_Latn','zsm_Latn','tgl_Latn','ceb_Latn','ilo_Latn','jav_Latn','sun_Latn',
    'swh_Latn','kin_Latn','lug_Latn','lin_Latn','yor_Latn','ibo_Latn','hau_Latn','amh_Ethi','tir_Ethi','som_Latn',
    'afr_Latn','xho_Latn','zul_Latn','nso_Latn','tsn_Latn','cat_Latn','eus_Latn','glg_Latn','cym_Latn','gle_Latn',
    'isl_Latn','ltz_Latn','lit_Latn','lav_Latn','mkd_Cyrl','sqi_Latn','hye_Armn','kat_Geor','mon_Cyrl','kir_Cyrl',
    'tgk_Cyrl','bos_Latn','kmr_Latn','ckb_Arab','aeb_Arab','taq_Latn','bam_Latn','fon_Latn','wol_Latn','fuv_Latn',
]

LANG_OVERRIDES = {
    'arb': 'Modern Standard Arabic', 'ars': 'Najdi Arabic', 'ary': 'Moroccan Arabic', 'arz': 'Egyptian Arabic',
    'zho': 'Chinese', 'pes': 'Persian', 'pbt': 'Pashto', 'azj': 'Azerbaijani', 'zsm': 'Malay',
    'tgl': 'Tagalog', 'swh': 'Swahili', 'xho': 'Xhosa', 'zul': 'Zulu', 'nso': 'Northern Sotho',
    'fuv': 'Nigerian Fulfulde', 'taq': 'Tamasheq', 'ckb': 'Central Kurdish', 'kmr': 'Northern Kurdish',
    'aeb': 'Tunisian Arabic', 'wol': 'Wolof', 'bam': 'Bambara', 'fon': 'Fon', 'ceb': 'Cebuano',
    'ilo': 'Ilocano', 'jav': 'Javanese', 'sun': 'Sundanese', 'ell': 'Greek', 'hye': 'Armenian',
    'kat': 'Georgian', 'sqi': 'Albanian', 'mkd': 'Macedonian', 'bos': 'Bosnian', 'srp': 'Serbian',
    'kir': 'Kyrgyz', 'tgk': 'Tajik', 'urd': 'Urdu', 'ben': 'Bengali', 'tam': 'Tamil', 'tel': 'Telugu',
    'mal': 'Malayalam', 'mar': 'Marathi', 'guj': 'Gujarati', 'pan': 'Punjabi', 'sin': 'Sinhala',
    'nep': 'Nepali', 'mya': 'Burmese', 'khm': 'Khmer', 'lao': 'Lao', 'vie': 'Vietnamese',
    'deu': 'German', 'fra': 'French', 'spa': 'Spanish', 'ita': 'Italian', 'por': 'Portuguese',
    'nld': 'Dutch', 'swe': 'Swedish', 'dan': 'Danish', 'fin': 'Finnish', 'est': 'Estonian',
    'pol': 'Polish', 'ces': 'Czech', 'slk': 'Slovak', 'slv': 'Slovenian', 'hrv': 'Croatian',
    'hun': 'Hungarian', 'ron': 'Romanian', 'bul': 'Bulgarian', 'rus': 'Russian', 'ukr': 'Ukrainian',
    'tur': 'Turkish', 'heb': 'Hebrew', 'hin': 'Hindi', 'jpn': 'Japanese', 'kor': 'Korean',
    'tha': 'Thai', 'ind': 'Indonesian', 'kin': 'Kinyarwanda', 'lug': 'Luganda', 'lin': 'Lingala',
    'yor': 'Yoruba', 'ibo': 'Igbo', 'hau': 'Hausa', 'amh': 'Amharic', 'tir': 'Tigrinya',
    'som': 'Somali', 'afr': 'Afrikaans', 'cat': 'Catalan', 'eus': 'Basque', 'glg': 'Galician',
    'cym': 'Welsh', 'gle': 'Irish', 'isl': 'Icelandic', 'ltz': 'Luxembourgish', 'lit': 'Lithuanian',
    'lav': 'Latvian', 'mon': 'Mongolian', 'kaz': 'Kazakh', 'uzn': 'Uzbek',
}

METHODS = ['original', 'low_frequency', 'synonym_replacement', 'high_frequency', 'safe_tfl', 'safe_tfl_no_original']

_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9'.-]*(?:\s+(?:of|the|and|&|[A-Z][A-Za-z0-9'.-]*))*")
_WORD_RE = re.compile(r"[\w']+", re.UNICODE)

STOP_ENTITIES = {'The','A','An','In','On','At','By','For','From','This','That','These','Those','English','Sentence'}

@dataclass
class Candidate:
    id: str
    text: str
    source: str
    safety: float = 1.0
    frequency: float = 0.0

class Client:
    def __init__(self, model: str, base_url: str, timeout: float = 300.0, retries: int = 4) -> None:
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.retries = retries
        self.s = requests.Session()
        self.s.trust_env = False

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        last = None
        for attempt in range(self.retries):
            try:
                r = self.s.post(
                    f'{self.base_url}/chat/completions' if self.base_url.endswith('/v1') else f'{self.base_url}/v1/chat/completions',
                    headers={'Authorization': 'Bearer EMPTY', 'Content-Type': 'application/json'},
                    json={'model': self.model, 'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                return r.json()['choices'][0]['message']['content'] or ''
            except Exception as e:
                last = e
                time.sleep(min(20, 2 ** attempt))
        raise RuntimeError(f'chat failed after {self.retries} retries: {last}')

def normalize_space(s: str) -> str:
    return re.sub(r'\s+', ' ', s).strip()

def lang_name(code: str) -> str:
    iso = code.split('_', 1)[0]
    if iso in LANG_OVERRIDES:
        return LANG_OVERRIDES[iso]
    try:
        import pycountry
        obj = pycountry.languages.get(alpha_3=iso)
        if obj is not None:
            return getattr(obj, 'name', code)
    except Exception:
        pass
    return code

def available_langs(split: str) -> list[str]:
    d = FLORES_DIR / split
    return sorted(p.name.rsplit('.', 1)[0] for p in d.glob(f'*.{split}') if not p.name.startswith('eng_Latn.'))

def choose_langs(n: int, split: str) -> list[str]:
    avail = set(available_langs(split))
    chosen = [c for c in PREFERRED_LANGS if c in avail]
    for c in sorted(avail):
        if c not in chosen:
            chosen.append(c)
        if len(chosen) >= n:
            break
    return chosen[:n]

def load_lines(code: str, split: str) -> list[str]:
    return (FLORES_DIR / split / f'{code}.{split}').read_text(encoding='utf-8').splitlines()

def tokenize(s: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(unicodedata.normalize('NFKC', s))]

def build_frequency(source_lines: list[str]) -> Counter[str]:
    c = Counter()
    for s in source_lines:
        c.update(tokenize(s))
    # Add instruction words so prompt-native paraphrases are not unfairly OOV.
    c.update(tokenize('translate the following English sentence into the target language return only the translation source sentence'))
    return c

def freq_score(text: str, counts: Counter[str]) -> float:
    toks = tokenize(text)
    if not toks:
        return -1e9
    total = sum(counts.values())
    vocab = max(1, len(counts))
    alpha = 0.1
    return sum(math.log((counts.get(t, 0) + alpha) / (total + alpha * vocab)) for t in toks) / len(toks)

def char_ngrams(s: str, n: int) -> Counter[str]:
    s = normalize_space(s)
    if len(s) < n:
        return Counter([s]) if s else Counter()
    return Counter(s[i:i+n] for i in range(len(s)-n+1))

def chrf(pred: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    pred = normalize_space(pred)
    ref = normalize_space(ref)
    if not pred or not ref:
        return 0.0
    precisions = []
    recalls = []
    for n in range(1, max_n + 1):
        p = char_ngrams(pred, n)
        r = char_ngrams(ref, n)
        if not p or not r:
            continue
        overlap = sum(min(p[k], r[k]) for k in p.keys() | r.keys())
        precisions.append(overlap / sum(p.values()))
        recalls.append(overlap / sum(r.values()))
    if not precisions or not recalls:
        return 0.0
    prec = sum(precisions) / len(precisions)
    rec = sum(recalls) / len(recalls)
    if prec == 0 and rec == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * prec * rec / (b2 * prec + rec)

def simple_bleu(pred: str, ref: str, max_n: int = 4) -> float:
    ptoks = tokenize(pred)
    rtoks = tokenize(ref)
    if not ptoks or not rtoks:
        return 0.0
    logs = []
    for n in range(1, max_n + 1):
        pc = Counter(tuple(ptoks[i:i+n]) for i in range(max(0, len(ptoks)-n+1)))
        rc = Counter(tuple(rtoks[i:i+n]) for i in range(max(0, len(rtoks)-n+1)))
        if not pc:
            logs.append(math.log(1e-9)); continue
        ov = sum(min(pc[k], rc[k]) for k in pc.keys() | rc.keys())
        logs.append(math.log(max(1e-9, ov / sum(pc.values()))))
    bp = 1.0 if len(ptoks) > len(rtoks) else math.exp(1 - len(rtoks) / max(1, len(ptoks)))
    return 100.0 * bp * math.exp(sum(logs) / max_n)

def numbers(s: str) -> Counter[str]:
    return Counter(x.replace(',', '') for x in _NUM_RE.findall(s))

def entities(s: str) -> list[str]:
    out = []
    for m in _ENTITY_RE.finditer(s):
        e = normalize_space(m.group(0))
        if e in STOP_ENTITIES or len(e) < 3:
            continue
        if e not in out:
            out.append(e)
    return out

def safety(original: str, cand: str) -> float:
    scores: list[float] = []
    on, cn = numbers(original), numbers(cand)
    if on or cn:
        scores.append(1.0 if on == cn else 0.0)
    ents = entities(original)
    if ents:
        cl = cand.lower()
        scores.append(sum(1 for e in ents if e.lower() in cl) / len(ents))
    ot, ct = tokenize(original), tokenize(cand)
    if ot and ct:
        overlap = len(set(ot) & set(ct)) / max(1, len(set(ot) | set(ct)))
        ratio = min(len(ct) / len(ot), len(ot) / len(ct))
        scores.append(0.55 * overlap + 0.45 * ratio)
    return min(scores) if scores else 1.0

def extract_json(raw: str) -> Any:
    raw = raw.strip()
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r'\[[\s\S]*\]', raw)
        if m:
            return json.loads(m.group(0))
        raise

def generate_candidates(client: Client, src: str, n: int, max_tokens: int) -> list[Candidate]:
    prompt = f'''
Generate {n} semantically equivalent English rewrites of the source sentence for machine translation evaluation.
Keep all named entities, numbers, dates, units, and relations unchanged. Do not add or remove facts.
Make the rewrites diverse: include plain high-frequency wording, low-frequency/formal wording, synonym replacement, concise wording, and news-style wording.
Return strict JSON: a list of objects with keys "text" and "transformation".

Source sentence:
{src}
'''.strip()
    try:
        raw = client.chat([
            {'role': 'system', 'content': 'You produce faithful English paraphrases. Return only JSON.'},
            {'role': 'user', 'content': prompt},
        ], temperature=0.7, max_tokens=max_tokens)
        payload = extract_json(raw)
    except Exception as e:
        payload = []
    cands = [Candidate('original', normalize_space(src), 'original')]
    seen = {cands[0].text}
    for row in payload if isinstance(payload, list) else []:
        if isinstance(row, dict):
            text = normalize_space(str(row.get('text', '')))
            trans = str(row.get('transformation', 'llm'))
        else:
            text = normalize_space(str(row))
            trans = 'llm'
        if not text or text in seen:
            continue
        seen.add(text)
        cands.append(Candidate(f'cand_{len(cands)}', text, trans))
        if len(cands) >= n:
            break
    if len(cands) < 3:
        cands.extend([
            Candidate(f'heur_{len(cands)}', normalize_space(src), 'minimal'),
            Candidate(f'heur_{len(cands)+1}', f'Translate this sentence: {normalize_space(src)}', 'instructional'),
        ])
    return cands[:n]

def select_methods(cands: list[Candidate], threshold: float) -> dict[str, Candidate]:
    non_orig = [c for c in cands if c.id != 'original'] or cands
    by_freq_desc = sorted(cands, key=lambda c: c.frequency, reverse=True)
    non_by_freq_desc = sorted(non_orig, key=lambda c: c.frequency, reverse=True)
    non_by_freq_asc = sorted(non_orig, key=lambda c: c.frequency)
    syn = next((c for c in non_orig if 'syn' in c.source.lower()), None) or (non_orig[0] if non_orig else cands[0])
    safe = [c for c in by_freq_desc if c.safety >= threshold]
    safe_no_orig = [c for c in non_by_freq_desc if c.safety >= threshold]
    if not safe:
        safe = [next(c for c in cands if c.id == 'original')]
    if not safe_no_orig:
        safe_no_orig = sorted(non_orig, key=lambda c: (c.safety, c.frequency), reverse=True)
    return {
        'original': next(c for c in cands if c.id == 'original'),
        'low_frequency': non_by_freq_asc[0],
        'synonym_replacement': syn,
        'high_frequency': non_by_freq_desc[0],
        'safe_tfl': safe[0],
        'safe_tfl_no_original': safe_no_orig[0],
    }

def translate_prompt(src: str, target_lang: str, code: str) -> str:
    return f'''Translate the following English sentence into {target_lang} ({code}). Return only the translation, with no explanation.

English sentence:
{src}

Translation:'''

def clean_translation(s: str) -> str:
    s = s.strip()
    s = re.sub(r'^Final:\s*', '', s, flags=re.I).strip()
    s = re.sub(r'^Translation:\s*', '', s, flags=re.I).strip()
    # Drop common explanatory prefix while preserving the first translated line.
    lines = [x.strip() for x in s.splitlines() if x.strip()]
    if len(lines) > 1:
        for line in lines:
            if not re.match(r'^(Here is|The translation|Translation)\b', line, flags=re.I):
                return line.strip('"')
    return s.strip('"')

def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lang_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_method[r['method']].append(r)
        by_lang_method[r['target_lang']][r['method']].append(r['chrf'])
    summary: dict[str, Any] = {'methods': {}, 'languages': {}, 'deltas_vs_original': {}}
    for m, rs in by_method.items():
        vals = [r['chrf'] for r in rs]
        bleus = [r['bleu'] for r in rs]
        summary['methods'][m] = {'n': len(vals), 'mean_chrf': sum(vals)/len(vals), 'mean_bleu': sum(bleus)/len(bleus)}
    langs = sorted(by_lang_method)
    for lang in langs:
        summary['languages'][lang] = {m: sum(v)/len(v) for m, v in by_lang_method[lang].items() if v}
    if 'original' in by_method:
        orig_by_key = {(r['target_lang'], r['idx']): r for r in by_method['original']}
        for m, rs in by_method.items():
            if m == 'original':
                continue
            deltas = []
            worse = better = 0
            for r in rs:
                o = orig_by_key.get((r['target_lang'], r['idx']))
                if not o:
                    continue
                d = r['chrf'] - o['chrf']
                deltas.append(d)
                worse += d < -1e-9
                better += d > 1e-9
            if deltas:
                summary['deltas_vs_original'][m] = {
                    'mean_delta_chrf': sum(deltas)/len(deltas),
                    'better_count': better,
                    'worse_count': worse,
                    'n': len(deltas),
                }
    if 'high_frequency' in by_method and 'safe_tfl' in by_method:
        high = {(r['target_lang'], r['idx']): r for r in by_method['high_frequency']}
        deltas = [r['chrf'] - high[(r['target_lang'], r['idx'])]['chrf'] for r in by_method['safe_tfl'] if (r['target_lang'], r['idx']) in high]
        if deltas:
            summary['safe_vs_high_frequency'] = {'mean_delta_chrf': sum(deltas)/len(deltas), 'n': len(deltas)}
    return summary

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--split', default='devtest')
    ap.add_argument('--num-langs', type=int, default=100)
    ap.add_argument('--sentences-per-lang', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--candidate-count', type=int, default=6)
    ap.add_argument('--candidate-max-tokens', type=int, default=768)
    ap.add_argument('--max-translate-tokens', type=int, default=256)
    ap.add_argument('--safe-threshold', type=float, default=0.72)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = Client(args.model, args.base_url)
    langs = choose_langs(args.num_langs, args.split)
    src_lines = load_lines('eng_Latn', args.split)
    rng = random.Random(args.seed)
    indices = sorted(rng.sample(range(len(src_lines)), min(args.sentences_per_lang, len(src_lines))))
    counts = build_frequency(src_lines)

    config = vars(args) | {'langs': langs, 'indices': indices, 'methods': METHODS}
    (out / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')

    cand_cache: dict[int, list[Candidate]] = {}
    cand_rows = []
    for idx in indices:
        src = src_lines[idx]
        cands = generate_candidates(client, src, args.candidate_count, args.candidate_max_tokens)
        for c in cands:
            c.frequency = freq_score(c.text, counts)
            c.safety = 1.0 if c.id == 'original' else safety(src, c.text)
        cand_cache[idx] = cands
        cand_rows.append({'idx': idx, 'source': src, 'candidates': [c.__dict__ for c in cands]})
        print(f'generated candidates idx={idx} n={len(cands)}', flush=True)
    with (out / 'candidates.jsonl').open('w', encoding='utf-8') as f:
        for row in cand_rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    rows_path = out / 'rows.jsonl'
    rows: list[dict[str, Any]] = []
    done_keys = set()
    if rows_path.exists():
        for line in rows_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
            done_keys.add((row['target_lang'], row['idx'], row['method']))

    with rows_path.open('a', encoding='utf-8') as f:
        total = len(langs) * len(indices) * len(METHODS)
        completed = len(done_keys)
        for lang_i, code in enumerate(langs, 1):
            tgt_lines = load_lines(code, args.split)
            lname = lang_name(code)
            for idx in indices:
                src = src_lines[idx]
                ref = tgt_lines[idx]
                selected = select_methods(cand_cache[idx], args.safe_threshold)
                for method in METHODS:
                    key = (code, idx, method)
                    if key in done_keys:
                        continue
                    cand = selected[method]
                    prompt = translate_prompt(cand.text, lname, code)
                    try:
                        pred_raw = client.chat([
                            {'role': 'system', 'content': 'You are a precise machine translation system. Output only the requested translation.'},
                            {'role': 'user', 'content': prompt},
                        ], temperature=0.0, max_tokens=args.max_translate_tokens)
                    except Exception as e:
                        pred_raw = ''
                    pred = clean_translation(pred_raw)
                    row = {
                        'model': args.model,
                        'target_lang': code,
                        'target_language_name': lname,
                        'idx': idx,
                        'method': method,
                        'selected_candidate_id': cand.id,
                        'selected_source': cand.source,
                        'source_text': src,
                        'selected_source_text': cand.text,
                        'reference': ref,
                        'prediction': pred,
                        'raw_prediction': pred_raw,
                        'chrf': chrf(pred, ref),
                        'bleu': simple_bleu(pred, ref),
                        'safety': cand.safety,
                        'frequency': cand.frequency,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    f.flush()
                    rows.append(row)
                    completed += 1
                    if completed % 50 == 0:
                        print(f'processed {completed}/{total}', flush=True)
            print(f'finished language {lang_i}/{len(langs)} {code}', flush=True)
    summary = summarize(rows)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary['methods'], ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
