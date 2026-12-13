#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maia.candidates import generate_candidates
from maia.baselines import BaselineSelector
from maia.evaluation import exact_match, summarize_results
from maia.faithfulness import numeric_constraint_score
from maia.frequency import build_frequency_estimator
from maia.llm import build_client
from maia.prompts import solve_prompt
from maia.scoring import CandidateScorer, ScoringConfig
from maia.text import minmax
from maia.types import Candidate, CandidateScore


def default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(type(obj).__name__)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=default) + "\n")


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
    raw = [freq.score(c.text) for c in candidates]
    norm = minmax(raw)
    rows = [
        CandidateScore(candidate=c, total=s, frequency=s, details={"frequency_raw": r})
        for c, s, r in zip(candidates, norm, raw)
    ]
    rows.sort(key=lambda row: row.total, reverse=True)
    return rows


def score_by_candidate_id(scores: list[CandidateScore]) -> dict[str, CandidateScore]:
    return {score.candidate.id: score for score in scores}


def make_scoring_config(args: argparse.Namespace) -> ScoringConfig:
    return ScoringConfig(
        canonical_iters=args.canonical_iters,
        canonical_max_tokens=args.canonical_max_tokens,
        perturbations=args.perturbations,
        perturb_generation_max_tokens=args.perturb_generation_max_tokens,
        perturb_solve_max_tokens=args.perturb_solve_max_tokens,
        use_llm_faithfulness=args.llm_faithfulness,
        weight_frequency=args.weight_frequency,
        weight_fixed_point=args.weight_fixed_point,
        weight_perturbation_stability=args.weight_perturbation_stability,
        weight_task_schema=args.weight_task_schema,
        weight_faithfulness=args.weight_faithfulness,
    )


def solve_user_prompt(input_text: str, task_type: str, choices: list[dict[str, str]] | None, answer_only: bool) -> str:
    if answer_only and task_type in {"math", "math_reasoning"}:
        return (
            "Solve the math problem and return only the final numeric answer in this exact format:\n"
            "Final: <answer>\n\n"
            f"Problem:\n{input_text}"
        )
    return solve_prompt(input_text, task_type, choices=choices)


def safety_scores(original: str, candidates: list[Candidate], task_type: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for cand in candidates:
        if cand.id == "original":
            scores[cand.id] = 1.0
        else:
            scores[cand.id] = numeric_constraint_score(original, cand.text, task_type)
    return scores


def filter_safe_scores(
    scores: list[CandidateScore],
    safety: dict[str, float],
    *,
    threshold: float,
    allowed_ids: set[str] | None = None,
) -> list[CandidateScore]:
    rows = [
        row
        for row in scores
        if (allowed_ids is None or row.candidate.id in allowed_ids)
        and safety.get(row.candidate.id, 0.0) >= threshold
    ]
    if rows:
        return rows
    # Safe optimization can reject all rewrites and keep the original input.
    for row in scores:
        if row.candidate.id == "original":
            return [row]
    return rows


def filter_safe_pair_no_original(
    scores: list[CandidateScore],
    safety: dict[str, float],
    *,
    threshold: float,
) -> list[CandidateScore]:
    pair_rows = [row for row in scores if row.candidate.id in {"official_high", "official_low"}]
    safe_rows = [row for row in pair_rows if safety.get(row.candidate.id, 0.0) >= threshold]
    if safe_rows:
        return safe_rows
    # Adam-style comparison excludes the original input; fall back to the
    # low/high candidate that preserves the strongest explicit constraints.
    return sorted(pair_rows, key=lambda row: (safety.get(row.candidate.id, 0.0), row.total), reverse=True)


def select_candidate(
    method: str,
    official: list[Candidate],
    pool: list[Candidate],
    freq_scores: list[CandidateScore],
    maia_pair_scores: list[CandidateScore] | None,
    maia_pool_scores: list[CandidateScore] | None,
    safe_maia_pair_scores: list[CandidateScore] | None,
    safe_maia_pool_scores: list[CandidateScore] | None,
    self_pair_scores: list[CandidateScore] | None,
    self_pool_scores: list[CandidateScore] | None,
    safety: dict[str, float],
    safe_threshold: float,
    rng: random.Random,
) -> tuple[Candidate, list[CandidateScore]]:
    method_l = method.lower()
    by_id = {cand.id: cand for cand in pool}
    if method_l == "original":
        cand = by_id["original"]
        return cand, [CandidateScore(candidate=cand, total=0.0)]
    if method_l in {"high", "official_high"}:
        cand = by_id["official_high"]
        return cand, [CandidateScore(candidate=cand, total=0.0)]
    if method_l in {"low", "official_low"}:
        cand = by_id["official_low"]
        return cand, [CandidateScore(candidate=cand, total=0.0)]
    if method_l == "random_pair":
        cand = rng.choice([by_id["official_high"], by_id["official_low"]])
        return cand, [CandidateScore(candidate=cand, total=0.0)]
    if method_l == "tfl_pair":
        pair_scores = [row for row in freq_scores if row.candidate.id in {"official_high", "official_low"}]
        return pair_scores[0].candidate, pair_scores
    if method_l == "anti_tfl_pair":
        pair_scores = [row for row in reversed(freq_scores) if row.candidate.id in {"official_high", "official_low"}]
        return pair_scores[0].candidate, pair_scores
    if method_l == "tfl_pool":
        return freq_scores[0].candidate, freq_scores
    if method_l == "safe_tfl_pair":
        rows = filter_safe_scores(
            freq_scores,
            safety,
            threshold=safe_threshold,
            allowed_ids={"official_high", "official_low", "original"},
        )
        return rows[0].candidate, rows
    if method_l == "safe_tfl_pair_no_original":
        rows = filter_safe_pair_no_original(freq_scores, safety, threshold=safe_threshold)
        return rows[0].candidate, rows
    if method_l == "safe_tfl_pool":
        rows = filter_safe_scores(freq_scores, safety, threshold=safe_threshold)
        return rows[0].candidate, rows
    if method_l == "maia_pair":
        if not maia_pair_scores:
            raise ValueError("maia_pair requested but no MAIA pair scores were computed")
        return maia_pair_scores[0].candidate, maia_pair_scores
    if method_l == "anti_maia_pair":
        if not maia_pair_scores:
            raise ValueError("anti_maia_pair requested but no MAIA pair scores were computed")
        rows = list(reversed(maia_pair_scores))
        return rows[0].candidate, rows
    if method_l == "maia_pool":
        if not maia_pool_scores:
            raise ValueError("maia_pool requested but no MAIA pool scores were computed")
        return maia_pool_scores[0].candidate, maia_pool_scores
    if method_l == "anti_maia_pool":
        if not maia_pool_scores:
            raise ValueError("anti_maia_pool requested but no MAIA pool scores were computed")
        rows = list(reversed(maia_pool_scores))
        return rows[0].candidate, rows
    if method_l == "safe_maia_pair":
        if not safe_maia_pair_scores:
            raise ValueError("safe_maia_pair requested but no safe-MAIA pair scores were computed")
        rows = filter_safe_scores(
            safe_maia_pair_scores,
            safety,
            threshold=safe_threshold,
            allowed_ids={"official_high", "official_low", "original"},
        )
        return rows[0].candidate, rows
    if method_l == "safe_maia_pair_no_original":
        if not safe_maia_pair_scores:
            raise ValueError("safe_maia_pair_no_original requested but no safe-MAIA pair scores were computed")
        rows = filter_safe_pair_no_original(safe_maia_pair_scores, safety, threshold=safe_threshold)
        return rows[0].candidate, rows
    if method_l == "safe_maia_pool":
        if not safe_maia_pool_scores:
            raise ValueError("safe_maia_pool requested but no safe-MAIA pool scores were computed")
        rows = filter_safe_scores(safe_maia_pool_scores, safety, threshold=safe_threshold)
        return rows[0].candidate, rows
    if method_l in {"self_preference_pair", "llm_clearest_pair"}:
        if not self_pair_scores:
            raise ValueError("self_preference_pair requested but no self-preference pair scores were computed")
        return self_pair_scores[0].candidate, self_pair_scores
    if method_l in {"self_preference_pool", "llm_clearest_pool"}:
        if not self_pool_scores:
            raise ValueError("self_preference_pool requested but no self-preference pool scores were computed")
        return self_pool_scores[0].candidate, self_pool_scores
    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate official Adam's Law TFPD high/low pairs and MAIA selectors.")
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--methods", nargs="+", default=["low", "high", "original"])
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--base-url", default="http://127.0.0.1:8006/v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frequency-corpus", action="append", default=[])
    ap.add_argument("--generated-candidates", type=int, default=0)
    ap.add_argument("--generate-from", choices=["original", "low", "high"], default="low")
    ap.add_argument("--candidate-max-tokens", type=int, default=768)
    ap.add_argument("--candidate-temperature", type=float, default=0.7)
    ap.add_argument("--canonical-iters", type=int, default=1)
    ap.add_argument("--canonical-max-tokens", type=int, default=96)
    ap.add_argument("--perturbations", type=int, default=0)
    ap.add_argument("--perturb-generation-max-tokens", type=int, default=192)
    ap.add_argument("--perturb-solve-max-tokens", type=int, default=96)
    ap.add_argument("--llm-faithfulness", action="store_true")
    ap.add_argument("--safe-threshold", type=float, default=0.999, help="Minimum constraint score for Safe-MAIA/Safe-TFL candidates.")
    ap.add_argument("--weight-frequency", type=float, default=0.20)
    ap.add_argument("--weight-fixed-point", type=float, default=0.35)
    ap.add_argument("--weight-perturbation-stability", type=float, default=0.0)
    ap.add_argument("--weight-task-schema", type=float, default=0.25)
    ap.add_argument("--weight-faithfulness", type=float, default=0.20)
    ap.add_argument("--max-solve-tokens", type=int, default=96)
    ap.add_argument("--answer-only", action="store_true")
    args = ap.parse_args()

    rows = read_jsonl(args.pairs)
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.sample is not None and args.sample < len(rows):
        rng = random.Random(args.seed)
        idxs = sorted(rng.sample(range(len(rows)), args.sample))
        rows = [rows[i] for i in idxs]

    client = build_client(args.provider, model=args.model, base_url=args.base_url)
    freq = build_frequency_estimator(corpus_paths=args.frequency_corpus or [str(args.pairs.parent)])
    scorer = CandidateScorer(client, freq, config=make_scoring_config(args))
    baseline_selector = BaselineSelector(freq, client=client)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("*.jsonl"):
        old.unlink()
    for old in args.out_dir.glob("*.json"):
        old.unlink()

    rows_by_method: dict[str, list[dict[str, Any]]] = {method: [None] * len(rows) for method in args.methods}  # type: ignore[list-item]
    lock = threading.Lock()
    rng_lock = threading.Lock()
    shared_rng = random.Random(args.seed)

    def process_one(idx: int) -> dict[str, dict[str, Any]]:
        row = rows[idx]
        task_type = str(row.get("task_type", "general"))
        choices = row.get("choices")
        target = row.get("target")
        official = [
            Candidate(id="original", text=row["original_input"], source="original"),
            Candidate(id="official_low", text=row["low_input"], source="official_low"),
            Candidate(id="official_high", text=row["high_input"], source="official_high"),
        ]
        pool = list(official)
        if args.generated_candidates > 0:
            source_text = {
                "original": row["original_input"],
                "low": row["low_input"],
                "high": row["high_input"],
            }[args.generate_from]
            generated = generate_candidates(
                client,
                source_text,
                task_type,
                n=args.generated_candidates,
                include_original=False,
                temperature=args.candidate_temperature,
                max_tokens=args.candidate_max_tokens,
            )
            seen = {cand.text for cand in pool}
            for cand in generated:
                if cand.text in seen:
                    continue
                seen.add(cand.text)
                pool.append(Candidate(id=f"generated_{len(pool)}", text=cand.text, source=cand.source, metadata=cand.metadata))

        freq_scores = frequency_scores(pool, freq)
        safety = safety_scores(row["original_input"], pool, task_type)
        need_maia_pair = any(method.lower() in {"maia_pair", "anti_maia_pair"} for method in args.methods)
        need_maia_pool = any(method.lower() in {"maia_pool", "anti_maia_pool"} for method in args.methods)
        need_safe_maia_pair = any(method.lower() in {"safe_maia_pair", "safe_maia_pair_no_original"} for method in args.methods)
        need_safe_maia_pool = any(method.lower() == "safe_maia_pool" for method in args.methods)
        need_self_pair = any(method.lower() in {"self_preference_pair", "llm_clearest_pair"} for method in args.methods)
        need_self_pool = any(method.lower() in {"self_preference_pool", "llm_clearest_pool"} for method in args.methods)
        maia_pair_scores = scorer.score_candidates(row["original_input"], official[1:], task_type, choices=choices) if need_maia_pair else None
        maia_pool_scores = scorer.score_candidates(row["original_input"], pool, task_type, choices=choices) if need_maia_pool else None
        safe_maia_pair_scores = scorer.score_candidates(row["original_input"], official, task_type, choices=choices) if need_safe_maia_pair else None
        safe_maia_pool_scores = scorer.score_candidates(row["original_input"], pool, task_type, choices=choices) if need_safe_maia_pool else None
        self_pair_scores = (
            baseline_selector.llm_clearest(row["original_input"], official[1:], task_type).scores if need_self_pair else None
        )
        self_pool_scores = baseline_selector.llm_clearest(row["original_input"], pool, task_type).scores if need_self_pool else None

        out: dict[str, dict[str, Any]] = {}
        method_rng = random.Random(args.seed + idx)
        for method in args.methods:
            selected, scores = select_candidate(
                method,
                official,
                pool,
                freq_scores,
                maia_pair_scores,
                maia_pool_scores,
                safe_maia_pair_scores,
                safe_maia_pool_scores,
                self_pair_scores,
                self_pool_scores,
                safety,
                args.safe_threshold,
                method_rng,
            )
            score_map = score_by_candidate_id(scores)
            freq_map = score_by_candidate_id(freq_scores)
            prompt = solve_user_prompt(selected.text, task_type, choices, args.answer_only)
            pred = client.chat(
                [
                    {"role": "system", "content": "You are an accurate benchmark solver."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=args.max_solve_tokens,
            )
            result = {
                "id": row["id"],
                "benchmark": row["benchmark"],
                "split": row["split"],
                "task_type": task_type,
                "method": method,
                "original_id": row.get("original_id"),
                "original_input": row["original_input"],
                "high_input": row["high_input"],
                "low_input": row["low_input"],
                "selected_input": selected.text,
                "selected_candidate_id": selected.id,
                "selected_source": selected.source,
                "target": target,
                "prediction": pred,
                "correct": exact_match(pred, target, task_type),
                "selected_score": score_map.get(selected.id),
                "frequency_score": freq_map.get(selected.id),
                "safety_score": safety.get(selected.id),
                "pool_size": len(pool),
                "metadata": row.get("metadata", {}),
            }
            out[method] = json.loads(json.dumps(result, ensure_ascii=False, default=default))
        return out

    completed = 0
    if args.workers <= 1:
        for idx in range(len(rows)):
            result = process_one(idx)
            for method, method_row in result.items():
                rows_by_method[method][idx] = method_row
            completed += 1
            print(f"processed {completed}/{len(rows)}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_one, idx): idx for idx in range(len(rows))}
            for future in as_completed(futures):
                idx = futures[future]
                result = future.result()
                with lock:
                    for method, method_row in result.items():
                        rows_by_method[method][idx] = method_row
                    completed += 1
                    if completed % 10 == 0 or completed == len(rows):
                        print(f"processed {completed}/{len(rows)}", flush=True)

    summary = {}
    for method, method_rows in rows_by_method.items():
        clean_rows = [row for row in method_rows if row is not None]
        rows_by_method[method] = clean_rows
        write_jsonl(args.out_dir / f"{method}.jsonl", clean_rows)
        summary[method] = summarize_results(clean_rows)

    paired = paired_stats(rows_by_method, baselines=[m for m in ["low", "high", "original", "tfl_pair", "tfl_pool"] if m in rows_by_method])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "paired_stats.json").write_text(json.dumps(paired, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "paired_stats": paired}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
