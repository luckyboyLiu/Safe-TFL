#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

MAIA_ROOT = Path('.')
RUNS = MAIA_ROOT / 'runs'
sys.path.insert(0, str(MAIA_ROOT / 'src'))

from maia.faithfulness import numeric_constraint_score  # noqa: E402
from maia.frequency import build_frequency_estimator  # noqa: E402
from maia.types import Candidate  # noqa: E402


def default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(type(obj).__name__)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def acc(summary: dict[str, Any], method: str) -> float | None:
    row = summary.get(method)
    return row.get('accuracy') if row else None


def correct(summary: dict[str, Any], method: str) -> int | None:
    row = summary.get(method)
    return row.get('correct') if row else None


def evaln(summary: dict[str, Any], method: str) -> int | None:
    row = summary.get(method)
    return row.get('evaluable') if row else None


def pct(x: float | None) -> str:
    if x is None:
        return '-'
    return f'{100*x:.2f}'


def signed_pct(x: float | None) -> str:
    if x is None:
        return '-'
    return f'{100*x:+.2f}'


def method_acc_from_rows(rows: list[dict[str, Any]]) -> float | None:
    evaluable = [r for r in rows if r.get('correct') is not None]
    if not evaluable:
        return None
    return sum(1 for r in evaluable if r.get('correct') is True) / len(evaluable)


def mcnemar(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_b = {r['id']: r for r in b_rows}
    both = neither = a_only = b_only = 0
    for a in a_rows:
        b = by_b.get(a['id'])
        if b is None:
            continue
        a_ok = a.get('correct') is True
        b_ok = b.get('correct') is True
        if a_ok and b_ok:
            both += 1
        elif a_ok and not b_ok:
            a_only += 1
        elif b_ok and not a_ok:
            b_only += 1
        else:
            neither += 1
    n = a_only + b_only
    p = None
    if n:
        k = min(a_only, b_only)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
        p = min(1.0, 2 * tail)
    return {'a_only': a_only, 'b_only': b_only, 'net': a_only - b_only, 'p': p, 'both': both, 'neither': neither}


def raw_frequency_order(candidates: list[Candidate], freq) -> list[tuple[Candidate, float]]:
    rows = [(cand, freq.score(cand.text)) for cand in candidates]
    return sorted(rows, key=lambda item: item[1], reverse=True)


def threshold_sweep(run: Path, pairs_path: Path, corpus_path: Path) -> list[dict[str, Any]]:
    if not all((run / f'{m}.jsonl').exists() for m in ['low', 'high', 'original']):
        return []
    pairs = read_jsonl(pairs_path)
    evaluated = {
        'official_low': {r['id']: r for r in read_jsonl(run / 'low.jsonl')},
        'official_high': {r['id']: r for r in read_jsonl(run / 'high.jsonl')},
        'original': {r['id']: r for r in read_jsonl(run / 'original.jsonl')},
    }
    freq = build_frequency_estimator([str(corpus_path)])
    thresholds = [0.0, 0.25, 0.5, 0.75, 0.90, 0.999, 1.0]
    out = []
    for threshold in thresholds:
        rows_safe: list[dict[str, Any]] = []
        rows_no_original: list[dict[str, Any]] = []
        counts_safe: Counter[str] = Counter()
        counts_no_original: Counter[str] = Counter()
        for row in pairs:
            candidates = [
                Candidate(id='original', text=row['original_input'], source='original'),
                Candidate(id='official_low', text=row['low_input'], source='official_low'),
                Candidate(id='official_high', text=row['high_input'], source='official_high'),
            ]
            ordered = raw_frequency_order(candidates, freq)
            safety = {
                'original': 1.0,
                'official_low': numeric_constraint_score(row['original_input'], row['low_input'], row['task_type']),
                'official_high': numeric_constraint_score(row['original_input'], row['high_input'], row['task_type']),
            }
            safe_pool = [(c, s) for c, s in ordered if safety.get(c.id, 0.0) >= threshold]
            selected = safe_pool[0][0] if safe_pool else next(c for c, _ in ordered if c.id == 'original')
            pair_ordered = [(c, s) for c, s in ordered if c.id in {'official_low', 'official_high'}]
            safe_pair = [(c, s) for c, s in pair_ordered if safety.get(c.id, 0.0) >= threshold]
            selected_no_original = safe_pair[0][0] if safe_pair else max(pair_ordered, key=lambda item: (safety.get(item[0].id, 0.0), item[1]))[0]
            counts_safe[selected.source] += 1
            counts_no_original[selected_no_original.source] += 1
            rows_safe.append(evaluated[selected.source][row['id']])
            rows_no_original.append(evaluated[selected_no_original.source][row['id']])
        out.append({
            'threshold': threshold,
            'safe_acc': method_acc_from_rows(rows_safe),
            'safe_no_original_acc': method_acc_from_rows(rows_no_original),
            'safe_selection_counts': dict(counts_safe),
            'safe_no_original_selection_counts': dict(counts_no_original),
        })
    return out


def constraint_bucket_analysis(run: Path, pairs_path: Path) -> dict[str, Any]:
    if not all((run / f'{m}.jsonl').exists() for m in ['low', 'high']):
        return {}
    pairs = read_jsonl(pairs_path)
    low = {r['id']: r for r in read_jsonl(run / 'low.jsonl')}
    high = {r['id']: r for r in read_jsonl(run / 'high.jsonl')}
    groups: dict[str, list[str]] = defaultdict(list)
    for row in pairs:
        hs = numeric_constraint_score(row['original_input'], row['high_input'], row['task_type'])
        ls = numeric_constraint_score(row['original_input'], row['low_input'], row['task_type'])
        if hs >= 0.999 and ls >= 0.999:
            bucket = 'both_safe'
        elif hs < 0.999 and ls >= 0.999:
            bucket = 'high_unsafe_low_safe'
        elif hs >= 0.999 and ls < 0.999:
            bucket = 'high_safe_low_unsafe'
        else:
            bucket = 'both_unsafe'
        groups[bucket].append(row['id'])
    out = {}
    for bucket, ids in groups.items():
        h_rows = [high[i] for i in ids if i in high]
        l_rows = [low[i] for i in ids if i in low]
        out[bucket] = {
            'n': len(ids),
            'high_acc': method_acc_from_rows(h_rows),
            'low_acc': method_acc_from_rows(l_rows),
            'high_minus_low': (method_acc_from_rows(h_rows) or 0) - (method_acc_from_rows(l_rows) or 0) if h_rows and l_rows else None,
        }
    return out


def tfl_run_specs() -> list[dict[str, Any]]:
    return [
        {
            'model': 'qwen3_8b', 'dataset': 'gsm8k',
            'run': RUNS / 'tfpd_gsm8k_adamstyle_safe_tfl_offline_qwen3_8b_20260609_adamstyle',
            'pairs': Path('data/tfpd_frequencylaw/gsm8k_tfpd_pairs.jsonl'),
            'corpus': Path('data/processed/gsm8k/train.jsonl'),
        },
        {
            'model': 'qwen3_8b', 'dataset': 'commonsenseqa',
            'run': RUNS / 'tfpd_commonsenseqa_adamstyle_safe_tfl_offline_qwen3_8b_20260609_adamstyle',
            'pairs': Path('data/tfpd_frequencylaw/commonsenseqa_tfpd_pairs.jsonl'),
            'corpus': Path('data/processed/commonsenseqa/train.jsonl'),
        },
        {
            'model': 'qwen3_4b', 'dataset': 'gsm8k',
            'run': RUNS / 'tfpd_gsm8k_safe_tfl_offline_full_qwen3_4b_20260609_120744',
            'pairs': Path('data/tfpd_frequencylaw/gsm8k_tfpd_pairs.jsonl'),
            'corpus': Path('data/processed/gsm8k/train.jsonl'),
        },
        {
            'model': 'qwen3_4b', 'dataset': 'commonsenseqa',
            'run': RUNS / 'tfpd_commonsenseqa_safe_tfl_offline_full_qwen3_4b_20260609_120744',
            'pairs': Path('data/tfpd_frequencylaw/commonsenseqa_tfpd_pairs.jsonl'),
            'corpus': Path('data/processed/commonsenseqa/train.jsonl'),
        },
        {
            'model': 'llama31_8b', 'dataset': 'gsm8k',
            'run': RUNS / 'tfpd_gsm8k_safe_tfl_offline_full_llama31_8b_20260609_120744',
            'pairs': Path('data/tfpd_frequencylaw/gsm8k_tfpd_pairs.jsonl'),
            'corpus': Path('data/processed/gsm8k/train.jsonl'),
        },
        {
            'model': 'llama31_8b', 'dataset': 'commonsenseqa',
            'run': RUNS / 'tfpd_commonsenseqa_safe_tfl_offline_full_llama31_8b_20260609_120744',
            'pairs': Path('data/tfpd_frequencylaw/commonsenseqa_tfpd_pairs.jsonl'),
            'corpus': Path('data/processed/commonsenseqa/train.jsonl'),
        },
    ]


def maia_run_specs() -> list[dict[str, Any]]:
    specs = []
    for model in ['qwen3_8b', 'qwen3_4b', 'llama31_8b']:
        for dataset in ['gsm8k', 'commonsenseqa']:
            path = RUNS / f'tfpd_{dataset}_safe_maia_pair_full_{model}_20260609_122243'
            if path.exists():
                specs.append({'model': model, 'dataset': dataset, 'run': path})
    return specs


def summarize_tfl() -> list[dict[str, Any]]:
    rows = []
    for spec in tfl_run_specs():
        run = spec['run']
        if not (run / 'summary.json').exists():
            continue
        s = read_json(run / 'summary.json')
        diag = read_json(run / 'diagnostics.json') if (run / 'diagnostics.json').exists() else {}
        row = {
            'model': spec['model'],
            'dataset': spec['dataset'],
            'run': str(run),
            'n': evaln(s, 'low') or evaln(s, 'high'),
            'low_acc': acc(s, 'low'),
            'high_acc': acc(s, 'high'),
            'tfl_acc': acc(s, 'tfl_pair_offline'),
            'safe_tfl_acc': acc(s, 'safe_tfl_pair_offline'),
            'safe_tfl_no_original_acc': acc(s, 'safe_tfl_pair_no_original_offline'),
            'original_acc': acc(s, 'original'),
            'high_minus_low': (acc(s, 'high') or 0) - (acc(s, 'low') or 0),
            'safe_minus_tfl': (acc(s, 'safe_tfl_pair_offline') or 0) - (acc(s, 'tfl_pair_offline') or 0),
            'rewrite_rejection_gain': (acc(s, 'safe_tfl_pair_offline') or 0) - (acc(s, 'safe_tfl_pair_no_original_offline') or 0),
            'safe_no_original_minus_tfl': (acc(s, 'safe_tfl_pair_no_original_offline') or 0) - (acc(s, 'tfl_pair_offline') or 0),
            'selection_counts': diag.get('selection_counts'),
            'safety_counts': diag.get('safety_counts'),
            'switches': diag.get('tfl_to_safe_switches'),
            'constraint_buckets': constraint_bucket_analysis(run, spec['pairs']),
            'threshold_sweep': threshold_sweep(run, spec['pairs'], spec['corpus']),
        }
        rows.append(row)
    return rows


def summarize_maia() -> list[dict[str, Any]]:
    rows = []
    for spec in maia_run_specs():
        run = spec['run']
        if not (run / 'summary.json').exists():
            continue
        s = read_json(run / 'summary.json')
        rows.append({
            'model': spec['model'],
            'dataset': spec['dataset'],
            'run': str(run),
            'n': evaln(s, 'maia_pair'),
            'maia_acc': acc(s, 'maia_pair'),
            'anti_maia_acc': acc(s, 'anti_maia_pair'),
            'safe_maia_acc': acc(s, 'safe_maia_pair'),
            'safe_maia_no_original_acc': acc(s, 'safe_maia_pair_no_original'),
            'safe_minus_maia': (acc(s, 'safe_maia_pair') or 0) - (acc(s, 'maia_pair') or 0),
            'anti_minus_maia': (acc(s, 'anti_maia_pair') or 0) - (acc(s, 'maia_pair') or 0),
            'rewrite_rejection_gain': (acc(s, 'safe_maia_pair') or 0) - (acc(s, 'safe_maia_pair_no_original') or 0),
        })
    return rows


def summarize_selector() -> list[dict[str, Any]]:
    rows = []
    for run in sorted(RUNS.glob('selector_*_generated_safe_*_20260609_124811'), key=lambda p: p.name):
        if not (run / 'summary.json').exists():
            continue
        s = read_json(run / 'summary.json')
        name = run.name
        model = 'unknown'
        for m in ['qwen3_8b', 'qwen3_4b', 'llama31_8b']:
            if f'_{m}_' in name:
                model = m
        dataset = name.replace('selector_', '').split(f'_generated_safe_{model}_', 1)[0]
        rows.append({
            'model': model,
            'dataset': dataset,
            'run': str(run),
            'n': evaln(s, 'original'),
            'original_acc': acc(s, 'original'),
            'random_acc': acc(s, 'random_paraphrase'),
            'tfl_acc': acc(s, 'tfl'),
            'anti_tfl_acc': acc(s, 'anti_tfl'),
            'safe_tfl_acc': acc(s, 'safe_tfl'),
            'safe_tfl_no_original_acc': acc(s, 'safe_tfl_no_original'),
            'maia_fast_acc': acc(s, 'maia_fast'),
            'anti_maia_fast_acc': acc(s, 'anti_maia_fast'),
            'safe_maia_fast_acc': acc(s, 'safe_maia_fast'),
            'safe_maia_fast_no_original_acc': acc(s, 'safe_maia_fast_no_original'),
            'safe_tfl_minus_tfl': (acc(s, 'safe_tfl') or 0) - (acc(s, 'tfl') or 0),
            'safe_maia_minus_maia': (acc(s, 'safe_maia_fast') or 0) - (acc(s, 'maia_fast') or 0),
            'no_original_tfl_minus_tfl': (acc(s, 'safe_tfl_no_original') or 0) - (acc(s, 'tfl') or 0),
        })
    return rows


def write_markdown(report: dict[str, Any], out: Path) -> None:
    lines: list[str] = []
    lines.append('# Familiarity Boundary Analysis Snapshot')
    lines.append('')
    lines.append(f"Generated: `{report['timestamp']}`")
    lines.append('')
    lines.append('## Safe-TFL / Rewrite Rejection')
    lines.append('')
    lines.append('| model | dataset | low | high | TFL | Safe-TFL | Safe-no-original | original | high-low | safe-TFL | rejection gain |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in report['tfl']:
        lines.append(
            f"| {r['model']} | {r['dataset']} | {pct(r['low_acc'])} | {pct(r['high_acc'])} | {pct(r['tfl_acc'])} | "
            f"{pct(r['safe_tfl_acc'])} | {pct(r['safe_tfl_no_original_acc'])} | {pct(r['original_acc'])} | "
            f"{signed_pct(r['high_minus_low'])} | {signed_pct(r['safe_minus_tfl'])} | {signed_pct(r['rewrite_rejection_gain'])} |"
        )
    lines.append('')
    lines.append('## Safe-MAIA / Anti-Familiarity')
    lines.append('')
    lines.append('| model | dataset | MAIA | anti-MAIA | Safe-MAIA | Safe-no-original | safe-MAIA | anti-MAIA | rejection gain |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in report['maia']:
        lines.append(
            f"| {r['model']} | {r['dataset']} | {pct(r['maia_acc'])} | {pct(r['anti_maia_acc'])} | "
            f"{pct(r['safe_maia_acc'])} | {pct(r['safe_maia_no_original_acc'])} | "
            f"{signed_pct(r['safe_minus_maia'])} | {signed_pct(r['anti_minus_maia'])} | {signed_pct(r['rewrite_rejection_gain'])} |"
        )
    lines.append('')
    lines.append('## Generated-Candidate Benchmarks')
    lines.append('')
    lines.append('| model | dataset | original | TFL | Safe-TFL | MAIA-fast | Safe-MAIA-fast | safe-TFL gain | safe-MAIA gain |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in report['selector']:
        lines.append(
            f"| {r['model']} | {r['dataset']} | {pct(r['original_acc'])} | {pct(r['tfl_acc'])} | {pct(r['safe_tfl_acc'])} | "
            f"{pct(r['maia_fast_acc'])} | {pct(r['safe_maia_fast_acc'])} | {signed_pct(r['safe_tfl_minus_tfl'])} | {signed_pct(r['safe_maia_minus_maia'])} |"
        )
    lines.append('')
    lines.append('## Theory Notes')
    lines.append('')
    lines.append('- Familiarity Boundary Law: familiarity helps only inside a semantic-preserving region.')
    lines.append('- Semantic Compression: high-familiarity rewrites can merge/drop constraints and become easier-looking but wrong tasks.')
    lines.append('- Rewrite Rejection Principle: safe optimization needs abstention; forcing a rewrite is often worse than keeping original.')
    lines.append('- Constraint Density Effect: math/tool tasks should have tighter boundaries because small wording changes alter numbers or arguments.')
    lines.append('- Anti-Familiarity Anomaly: anti-MAIA beating MAIA flags that raw familiarity can correlate with over-compressed templates.')
    lines.append('')
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path('./reports')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'timestamp': ts,
        'tfl': summarize_tfl(),
        'maia': summarize_maia(),
        'selector': summarize_selector(),
    }
    json_path = out_dir / f'familiarity_boundary_analysis_{ts}.json'
    md_path = out_dir / f'familiarity_boundary_analysis_{ts}.md'
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=default), encoding='utf-8')
    write_markdown(report, md_path)
    latest_json = out_dir / 'latest_familiarity_boundary_analysis.json'
    latest_md = out_dir / 'latest_familiarity_boundary_analysis.md'
    latest_json.write_text(json_path.read_text(encoding='utf-8'), encoding='utf-8')
    latest_md.write_text(md_path.read_text(encoding='utf-8'), encoding='utf-8')
    print(json.dumps({'json': str(json_path), 'markdown': str(md_path)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
