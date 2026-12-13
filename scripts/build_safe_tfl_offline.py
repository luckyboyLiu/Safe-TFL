#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maia.faithfulness import numeric_constraint_score
from maia.frequency import build_frequency_estimator
from maia.text import minmax
from maia.types import Candidate, CandidateScore


def default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(type(obj).__name__)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=default) + "\n")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluable = [row for row in rows if row.get("correct") is not None]
    correct = sum(1 for row in evaluable if row.get("correct") is True)
    return {
        "total": len(rows),
        "evaluable": len(evaluable),
        "correct": correct,
        "accuracy": correct / len(evaluable) if evaluable else None,
        "methods": {rows[0]["method"]: len(rows)} if rows else {},
    }


def mcnemar_exact(a_only: int, b_only: int) -> float | None:
    n = a_only + b_only
    if n == 0:
        return None
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_stats(rows_by_method: dict[str, list[dict[str, Any]]], baselines: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for baseline in baselines:
        if baseline not in rows_by_method:
            continue
        base_rows = rows_by_method[baseline]
        out[baseline] = {}
        for method, rows in rows_by_method.items():
            if method == baseline:
                continue
            both = neither = method_only = baseline_only = 0
            for row, base in zip(rows, base_rows):
                m_ok = row.get("correct") is True
                b_ok = base.get("correct") is True
                if m_ok and b_ok:
                    both += 1
                elif m_ok and not b_ok:
                    method_only += 1
                elif b_ok and not m_ok:
                    baseline_only += 1
                else:
                    neither += 1
            out[baseline][method] = {
                "n": len(rows),
                "method_correct": sum(1 for row in rows if row.get("correct") is True),
                "baseline_correct": sum(1 for row in base_rows if row.get("correct") is True),
                "both_correct": both,
                "neither_correct": neither,
                "method_only": method_only,
                "baseline_only": baseline_only,
                "net_gain": method_only - baseline_only,
                "mcnemar_exact_p": mcnemar_exact(method_only, baseline_only),
            }
    return out


def frequency_scores(candidates: list[Candidate], freq) -> list[CandidateScore]:
    raw = [freq.score(cand.text) for cand in candidates]
    norm = minmax(raw)
    rows = [
        CandidateScore(candidate=cand, total=score, frequency=score, details={"frequency_raw": raw_score})
        for cand, score, raw_score in zip(candidates, norm, raw)
    ]
    return sorted(rows, key=lambda row: row.total, reverse=True)


def add_count(counter: dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Build full Safe-TFL results by reusing evaluated low/high/original outputs.")
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--official-run", required=True, type=Path, help="Run directory containing low/high/original JSONL files.")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--frequency-corpus", action="append", default=[])
    ap.add_argument("--safe-threshold", type=float, default=0.999)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.out_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"Output directory exists; pass --overwrite: {args.out_dir}")
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True)

    pairs = read_jsonl(args.pairs)
    source_to_method = {"original": "original", "official_low": "low", "official_high": "high"}
    evaluated = {
        source: {row["id"]: row for row in read_jsonl(args.official_run / f"{method}.jsonl")}
        for source, method in source_to_method.items()
    }
    freq = build_frequency_estimator(corpus_paths=args.frequency_corpus or [str(args.pairs.parent)])

    rows_by_method: dict[str, list[dict[str, Any]]] = {
        "low": [],
        "high": [],
        "original": [],
        "tfl_pair_offline": [],
        "safe_tfl_pair_offline": [],
        "safe_tfl_pair_no_original_offline": [],
    }
    diagnostics: dict[str, Any] = {
        "selection_counts": {
            "tfl_pair_offline": {},
            "safe_tfl_pair_offline": {},
            "safe_tfl_pair_no_original_offline": {},
        },
        "safety_counts": {
            "official_high_safe": 0,
            "official_high_unsafe": 0,
            "official_low_safe": 0,
            "official_low_unsafe": 0,
        },
        "tfl_to_safe_switches": {},
        "unsafe_examples": [],
        "tfl_wrong_safe_correct_examples": [],
    }

    for row in pairs:
        rid = row["id"]
        for source, method in source_to_method.items():
            base = dict(evaluated[source][rid])
            base["method"] = method
            rows_by_method[method].append(base)

        candidates = [
            Candidate(id="original", text=row["original_input"], source="original"),
            Candidate(id="official_low", text=row["low_input"], source="official_low"),
            Candidate(id="official_high", text=row["high_input"], source="official_high"),
        ]
        scores = frequency_scores(candidates, freq)
        safety = {
            "original": 1.0,
            "official_low": numeric_constraint_score(row["original_input"], row["low_input"], row["task_type"]),
            "official_high": numeric_constraint_score(row["original_input"], row["high_input"], row["task_type"]),
        }
        for sid in ["official_high", "official_low"]:
            suffix = "safe" if safety[sid] >= args.safe_threshold else "unsafe"
            diagnostics["safety_counts"][f"{sid}_{suffix}"] += 1

        tfl = next(score for score in scores if score.candidate.id in {"official_low", "official_high"})
        safe_candidates = [
            score
            for score in scores
            if score.candidate.id in {"official_low", "official_high", "original"}
            and safety.get(score.candidate.id, 0.0) >= args.safe_threshold
        ]
        safe = safe_candidates[0] if safe_candidates else next(score for score in scores if score.candidate.id == "original")
        pair_scores = [score for score in scores if score.candidate.id in {"official_low", "official_high"}]
        safe_pair_candidates = [
            score for score in pair_scores if safety.get(score.candidate.id, 0.0) >= args.safe_threshold
        ]
        # Adam-style tables compare only low/high; if both rewrites are unsafe,
        # choose the pair candidate with the strongest constraint preservation.
        safe_no_original = (
            safe_pair_candidates[0]
            if safe_pair_candidates
            else max(pair_scores, key=lambda score: (safety.get(score.candidate.id, 0.0), score.total))
        )

        add_count(diagnostics["selection_counts"]["tfl_pair_offline"], tfl.candidate.source)
        add_count(diagnostics["selection_counts"]["safe_tfl_pair_offline"], safe.candidate.source)
        add_count(
            diagnostics["selection_counts"]["safe_tfl_pair_no_original_offline"],
            safe_no_original.candidate.source,
        )
        if tfl.candidate.source != safe.candidate.source:
            add_count(diagnostics["tfl_to_safe_switches"], f"{tfl.candidate.source}->{safe.candidate.source}")

        for method, selected in [
            ("tfl_pair_offline", tfl),
            ("safe_tfl_pair_offline", safe),
            ("safe_tfl_pair_no_original_offline", safe_no_original),
        ]:
            source = selected.candidate.source
            base = dict(evaluated[source][rid])
            base.update(
                {
                    "method": method,
                    "selected_input": selected.candidate.text,
                    "selected_candidate_id": selected.candidate.id,
                    "selected_source": source,
                    "selected_score": json.loads(json.dumps(selected, default=default)),
                    "frequency_score": json.loads(json.dumps(selected, default=default)),
                    "safety_score": safety[selected.candidate.id],
                    "offline_reused_from_method": source_to_method[source],
                    "offline_note": "Reused deterministic model output from the existing full low/high/original run because selected candidates are identical.",
                }
            )
            rows_by_method[method].append(base)

        if len(diagnostics["unsafe_examples"]) < 30 and (
            safety["official_high"] < args.safe_threshold or safety["official_low"] < args.safe_threshold
        ):
            diagnostics["unsafe_examples"].append(
                {
                    "id": rid,
                    "target": row.get("target"),
                    "high_safety": safety["official_high"],
                    "low_safety": safety["official_low"],
                    "original_input": row["original_input"],
                    "high_input": row["high_input"],
                    "low_input": row["low_input"],
                }
            )

        tfl_ok = evaluated[tfl.candidate.source][rid].get("correct") is True
        safe_ok = evaluated[safe.candidate.source][rid].get("correct") is True
        if (not tfl_ok) and safe_ok and len(diagnostics["tfl_wrong_safe_correct_examples"]) < 30:
            diagnostics["tfl_wrong_safe_correct_examples"].append(
                {
                    "id": rid,
                    "target": row.get("target"),
                    "tfl_source": tfl.candidate.source,
                    "safe_source": safe.candidate.source,
                    "high_safety": safety["official_high"],
                    "low_safety": safety["official_low"],
                    "original_input": row["original_input"],
                    "high_input": row["high_input"],
                    "low_input": row["low_input"],
                    "tfl_prediction": evaluated[tfl.candidate.source][rid].get("prediction"),
                    "safe_prediction": evaluated[safe.candidate.source][rid].get("prediction"),
                }
            )

    for method, rows in rows_by_method.items():
        write_jsonl(args.out_dir / f"{method}.jsonl", rows)
    summary = {method: summarize(rows) for method, rows in rows_by_method.items()}
    paired = paired_stats(rows_by_method, baselines=["low", "high", "original", "tfl_pair_offline"])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "paired_stats.json").write_text(json.dumps(paired, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "diagnostics.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "summary": summary,
                "safe_vs_tfl": paired["tfl_pair_offline"]["safe_tfl_pair_offline"],
                "selection_counts": diagnostics["selection_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
