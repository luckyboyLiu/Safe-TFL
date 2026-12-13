#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maia.baselines import BaselineSelector
from maia.candidates import generate_candidates
from maia.evaluation import exact_match, summarize_results
from maia.faithfulness import numeric_constraint_score
from maia.frequency import build_frequency_estimator
from maia.io import load_examples
from maia.llm import build_client
from maia.prompts import solve_prompt
from maia.scoring import CandidateScorer, ScoringConfig
from maia.text import minmax
from maia.types import Candidate, CandidateScore


def default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(type(obj).__name__)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=default) + "\n")
        f.flush()


def candidate_rank(scores: list[CandidateScore], candidate: Candidate) -> int | None:
    for rank, score in enumerate(scores, 1):
        if score.candidate.id == candidate.id:
            return rank
    return None


def score_by_candidate_id(scores: list[CandidateScore]) -> dict[str, CandidateScore]:
    return {score.candidate.id: score for score in scores}


def pick_original(original: str, task_type: str) -> Candidate:
    return Candidate(id="original", text=original, source="original")


def pick_random_paraphrase(candidates: list[Candidate], rng: random.Random) -> Candidate:
    paraphrases = [cand for cand in candidates if cand.id != "original"]
    return rng.choice(paraphrases or candidates)


def pick_tfl(candidates: list[Candidate], freq_scores: list[CandidateScore], reverse: bool = False) -> Candidate:
    if not freq_scores:
        return candidates[0]
    ordered = sorted(freq_scores, key=lambda row: row.total, reverse=not reverse)
    return ordered[0].candidate


def pick_maia(candidates: list[Candidate], maia_scores: list[CandidateScore], reverse: bool = False) -> Candidate:
    if not maia_scores:
        return candidates[0]
    ordered = sorted(maia_scores, key=lambda row: row.total, reverse=not reverse)
    return ordered[0].candidate


_ENTITY_STOPWORDS = {
    "A",
    "An",
    "Are",
    "Can",
    "Could",
    "Did",
    "Do",
    "Does",
    "Find",
    "Given",
    "How",
    "If",
    "Is",
    "Return",
    "Task",
    "The",
    "User",
    "What",
    "When",
    "Where",
    "Which",
    "Who",
    "Why",
    "Would",
}


def _named_entity_phrases(text: str) -> list[str]:
    phrases: list[str] = []
    pattern = re.compile(r"\b[A-Z][A-Za-z0-9'.-]*(?:\s+(?:of|the|and|&|[A-Z][A-Za-z0-9'.-]*))*")
    for match in pattern.finditer(text):
        phrase = " ".join(match.group(0).split())
        if phrase in _ENTITY_STOPWORDS:
            continue
        if len(phrase) < 3:
            continue
        # Keep single-token entities only when they look like proper names,
        # not sentence-initial common words.
        if " " not in phrase and phrase in _ENTITY_STOPWORDS:
            continue
        if phrase not in phrases:
            phrases.append(phrase)
    return phrases


def _tool_schema_constraints(text: str) -> list[str]:
    constraints: list[str] = []
    # BFCL prompts contain JSON tool schemas. Function and required argument
    # names are hard constraints; a fluent rewrite that drops them is unsafe.
    for pattern in [
        r'"name"\s*:\s*"([^"]+)"',
        r'"required"\s*:\s*\[([^\]]*)\]',
    ]:
        for match in re.finditer(pattern, text):
            if pattern.startswith('"required"'):
                constraints.extend(re.findall(r'"([^"]+)"', match.group(1)))
            else:
                constraints.append(match.group(1))
    return list(dict.fromkeys(c for c in constraints if c))


def constraint_preservation_score(
    original: str,
    candidate: str,
    task_type: str,
    *,
    use_numeric: bool = True,
    use_protected: bool = True,
) -> float:
    scores = [1.0]
    if use_numeric:
        scores.append(numeric_constraint_score(original, candidate, task_type))
    task_l = task_type.lower()
    if not use_protected:
        task_l = "_protected_disabled"
    if task_l in {"tool", "tool_calling"}:
        protected = _tool_schema_constraints(original)
    elif task_l in {"commonsense", "multiple_choice"}:
        protected = _named_entity_phrases(original)
    else:
        protected = []
    if protected:
        cand_l = candidate.lower()
        kept = sum(1 for phrase in protected if phrase.lower() in cand_l)
        scores.append(kept / len(protected))
    return min(scores)


def safety_scores(
    original: str,
    candidates: list[Candidate],
    task_type: str,
    *,
    use_numeric: bool = True,
    use_protected: bool = True,
) -> dict[str, float]:
    return {
        cand.id: 1.0
        if cand.id == "original"
        else constraint_preservation_score(
            original, cand.text, task_type, use_numeric=use_numeric, use_protected=use_protected
        )
        for cand in candidates
    }


# Leave-one-out safety variants for the component ablation study.
ABLATION_VARIANTS: dict[str, dict[str, bool]] = {
    "no_numeric": {"use_numeric": False},
    "no_protected": {"use_protected": False},
}

LENGTH_MATCH_TOLERANCE = 0.15


def length_matched_ids(candidates: list[Candidate], original_text: str) -> set[str]:
    """Candidates whose word count is within ±15% of the original's.

    Falls back to all candidates when nothing matches, so the length-controlled
    methods always have a pool to select from.
    """
    n0 = max(1, len(original_text.split()))
    pool = {
        c.id
        for c in candidates
        if abs(len(c.text.split()) - n0) <= LENGTH_MATCH_TOLERANCE * n0
    }
    return pool if pool else {c.id for c in candidates}


def filter_safe_scores(
    scores: list[CandidateScore],
    safety: dict[str, float],
    *,
    threshold: float,
    allow_original: bool,
) -> list[CandidateScore]:
    candidates = [row for row in scores if allow_original or row.candidate.id != "original"]
    safe = [row for row in candidates if safety.get(row.candidate.id, 0.0) >= threshold]
    if safe:
        return safe
    if allow_original:
        for row in scores:
            if row.candidate.id == "original":
                return [row]
    # Adam-style no-original ablation: still force a rewrite, but choose the
    # least unsafe one before applying the normal selector score.
    return sorted(candidates, key=lambda row: (safety.get(row.candidate.id, 0.0), row.total), reverse=True)


def frequency_scores(candidates: list[Candidate], freq) -> list[CandidateScore]:
    raw = [freq.score(c.text) for c in candidates]
    norm = minmax(raw)
    scores = [
        CandidateScore(candidate=c, total=s, frequency=s, details={"frequency_raw": r})
        for c, s, r in zip(candidates, norm, raw)
    ]
    scores.sort(key=lambda row: row.total, reverse=True)
    return scores


def maia_score_method(method: str) -> str:
    method_l = method.lower()
    if method_l.startswith("anti_"):
        method_l = method_l[len("anti_") :]
    if method_l.startswith("safe_"):
        method_l = method_l[len("safe_") :]
    if method_l.endswith("_no_original"):
        method_l = method_l[: -len("_no_original")]
    return method_l


def make_scoring_config(args: argparse.Namespace, method: str) -> ScoringConfig:
    config = ScoringConfig(
        canonical_iters=args.canonical_iters,
        canonical_max_tokens=args.canonical_max_tokens,
        perturbations=args.perturbations,
        perturb_generation_max_tokens=args.perturb_generation_max_tokens,
        perturb_solve_max_tokens=args.perturb_solve_max_tokens,
        use_llm_faithfulness=args.llm_faithfulness,
    )
    if method in {"maia_fast", "anti_maia_fast"}:
        config.perturbations = 0
        config.weight_perturbation_stability = 0.0
        config.weight_frequency = 0.20
        config.weight_fixed_point = 0.35
        config.weight_task_schema = 0.25
        config.weight_faithfulness = 0.20
    if method in {"maia_no_frequency", "anti_maia_no_frequency"}:
        config.include_frequency = False
        config.weight_frequency = 0.0
    return config


def solve_user_prompt(input_text: str, task_type: str, choices: list[dict[str, str]] | None, answer_only: bool) -> str:
    if answer_only and task_type in {"math", "math_reasoning"}:
        return (
            "Solve the math problem and return only the final numeric answer in this exact format:\n"
            "Final: <answer>\n\n"
            f"Problem:\n{input_text}"
        )
    return solve_prompt(input_text, task_type, choices=choices)


def mcnemar_exact(a_only: int, b_only: int) -> float | None:
    n = a_only + b_only
    if n == 0:
        return None
    k = min(a_only, b_only)
    # Exact two-sided binomial test under p=0.5. n is small enough for comb.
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


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run same-candidate selector studies for MAIA/TFL-style input optimization."
    )
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["original", "random_paraphrase", "tfl", "maia_fast", "anti_maia_fast"],
    )
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--base-url", default="http://127.0.0.1:8006/v1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--candidate-count", type=int, default=6)
    ap.add_argument("--candidate-max-tokens", type=int, default=1024)
    ap.add_argument("--candidate-temperature", type=float, default=0.7)
    ap.add_argument("--frequency-corpus", action="append", default=[])
    ap.add_argument("--canonical-iters", type=int, default=1)
    ap.add_argument("--canonical-max-tokens", type=int, default=128)
    ap.add_argument("--perturbations", type=int, default=0)
    ap.add_argument("--perturb-generation-max-tokens", type=int, default=192)
    ap.add_argument("--perturb-solve-max-tokens", type=int, default=96)
    ap.add_argument("--llm-faithfulness", action="store_true")
    ap.add_argument("--safe-threshold", type=float, default=0.999)
    ap.add_argument("--max-solve-tokens", type=int, default=96)
    ap.add_argument("--answer-only", action="store_true")
    args = ap.parse_args()

    examples = load_examples(args.data)
    if args.limit is not None:
        examples = examples[: args.limit]
    if args.sample is not None and args.sample < len(examples):
        rng = random.Random(args.seed)
        idxs = sorted(rng.sample(range(len(examples)), args.sample))
        examples = [examples[i] for i in idxs]

    client = build_client(args.provider, model=args.model, base_url=args.base_url)
    freq = build_frequency_estimator(corpus_paths=args.frequency_corpus or [str(args.data.parent)])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("*.jsonl"):
        old.unlink()
    for old in args.out_dir.glob("*.json"):
        old.unlink()

    rng = random.Random(args.seed)
    rows_by_method: dict[str, list[dict[str, Any]]] = {method: [] for method in args.methods}
    selector = BaselineSelector(freq, client=client)

    for i, ex in enumerate(examples, 1):
        candidates = generate_candidates(
            client,
            ex.input,
            ex.task_type,
            n=args.candidate_count,
            include_original=True,
            temperature=args.candidate_temperature,
            max_tokens=args.candidate_max_tokens,
        )
        freq_scores = frequency_scores(candidates, freq)
        freq_by_id = score_by_candidate_id(freq_scores)
        safety = safety_scores(ex.input, candidates, ex.task_type)
        ablation_safety: dict[str, dict[str, float]] = {
            variant: safety_scores(ex.input, candidates, ex.task_type, **kwargs)
            for variant, kwargs in ABLATION_VARIANTS.items()
            if any(m.lower() == f"safe_tfl_abl_{variant}" for m in args.methods)
        }

        maia_scores_by_method: dict[str, list[CandidateScore]] = {}
        needs_maia = any("maia" in method for method in args.methods)
        if needs_maia:
            # One MAIA score table is reused by anti-MAIA if both use the same config.
            for method in sorted({maia_score_method(m) for m in args.methods if "maia" in m}):
                scorer = CandidateScorer(client, freq, config=make_scoring_config(args, method))
                maia_scores_by_method[method] = scorer.score_candidates(
                    ex.input, candidates, ex.task_type, choices=ex.choices
                )

        candidate_row = {
            "id": ex.id,
            "benchmark": ex.benchmark,
            "task_type": ex.task_type,
            "original_input": ex.input,
            "target": ex.target,
            "candidates": candidates,
            "frequency_scores": freq_scores,
            "safety_scores": safety,
            "maia_scores": maia_scores_by_method,
        }
        append_jsonl(args.out_dir / f"{ex.benchmark}_candidate_pool.jsonl", candidate_row)

        for method in args.methods:
            method_l = method.lower()
            if method_l == "original":
                selected = pick_original(ex.input, ex.task_type)
                score_rows = [CandidateScore(candidate=selected, total=0.0)]
            elif method_l in {"random", "random_paraphrase"}:
                selected = pick_random_paraphrase(candidates, rng)
                score_rows = [
                    CandidateScore(candidate=c, total=1.0 if c.id == selected.id else 0.0)
                    for c in candidates
                ]
            elif method_l == "tfl":
                selected = pick_tfl(candidates, freq_scores)
                score_rows = freq_scores
            elif method_l in {"anti_tfl", "low_frequency"}:
                selected = pick_tfl(candidates, freq_scores, reverse=True)
                score_rows = list(reversed(freq_scores))
            elif method_l in {"safe_tfl", "safe_tfl_pool"}:
                score_rows = filter_safe_scores(
                    freq_scores,
                    safety,
                    threshold=args.safe_threshold,
                    allow_original=True,
                )
                selected = score_rows[0].candidate
            elif method_l in {"safe_tfl_no_original", "safe_tfl_pool_no_original"}:
                score_rows = filter_safe_scores(
                    freq_scores,
                    safety,
                    threshold=args.safe_threshold,
                    allow_original=False,
                )
                selected = score_rows[0].candidate
            elif method_l in {"tfl_len_matched", "anti_tfl_len_matched"}:
                pool_ids = length_matched_ids(candidates, ex.input)
                pool_scores = [row for row in freq_scores if row.candidate.id in pool_ids]
                if method_l.startswith("anti_"):
                    pool_scores = list(reversed(pool_scores))
                score_rows = pool_scores
                selected = score_rows[0].candidate
            elif method_l == "shortest":
                selected = min(candidates, key=lambda c: len(c.text.split()))
                score_rows = [CandidateScore(candidate=selected, total=0.0)]
            elif method_l.startswith("safe_tfl_abl_"):
                variant = method_l[len("safe_tfl_abl_") :]
                if variant not in ablation_safety:
                    raise ValueError(f"Unknown ablation variant: {method}")
                score_rows = filter_safe_scores(
                    freq_scores,
                    ablation_safety[variant],
                    threshold=args.safe_threshold,
                    allow_original=True,
                )
                selected = score_rows[0].candidate
            elif method_l in {"llm_clearest", "clearest", "self_preference"}:
                result = selector.llm_clearest(ex.input, candidates, ex.task_type)
                selected = result.best_candidate
                score_rows = result.scores
            elif method_l in {"maia", "maia_fast", "maia_no_frequency"}:
                score_rows = maia_scores_by_method[method_l]
                selected = pick_maia(candidates, score_rows)
            elif method_l in {"anti_maia", "anti_maia_fast", "anti_maia_no_frequency"}:
                base_method = maia_score_method(method_l)
                score_rows = maia_scores_by_method[base_method]
                selected = pick_maia(candidates, score_rows, reverse=True)
            elif method_l in {"safe_maia", "safe_maia_fast", "safe_maia_no_frequency"}:
                base_method = maia_score_method(method_l)
                score_rows = filter_safe_scores(
                    maia_scores_by_method[base_method],
                    safety,
                    threshold=args.safe_threshold,
                    allow_original=True,
                )
                selected = score_rows[0].candidate
            elif method_l in {
                "safe_maia_no_original",
                "safe_maia_fast_no_original",
                "safe_maia_no_frequency_no_original",
            }:
                base_method = maia_score_method(method_l)
                score_rows = filter_safe_scores(
                    maia_scores_by_method[base_method],
                    safety,
                    threshold=args.safe_threshold,
                    allow_original=False,
                )
                selected = score_rows[0].candidate
            else:
                raise ValueError(f"Unknown method: {method}")

            user_prompt = solve_user_prompt(selected.text, ex.task_type, ex.choices, args.answer_only)
            pred = client.chat(
                [
                    {"role": "system", "content": "You are an accurate benchmark solver."},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=args.max_solve_tokens,
            )
            score_map = score_by_candidate_id(score_rows)
            selected_score = score_map.get(selected.id)
            row = {
                "id": ex.id,
                "benchmark": ex.benchmark,
                "split": ex.split,
                "task_type": ex.task_type,
                "method": method,
                "original_input": ex.input,
                "selected_input": selected.text,
                "selected_candidate_id": selected.id,
                "selected_source": selected.source,
                "selected_rank": candidate_rank(score_rows, selected),
                "target": ex.target,
                "prediction": pred,
                "correct": exact_match(pred, ex.target, ex.task_type),
                "selected_safety_score": safety.get(selected.id),
                "selected_score": selected_score,
                "frequency_score": freq_by_id.get(selected.id),
            }
            serial = json.loads(json.dumps(row, ensure_ascii=False, default=default))
            append_jsonl(args.out_dir / f"{ex.benchmark}_{method}.jsonl", serial)
            rows_by_method[method].append(serial)
        print(f"processed {i}/{len(examples)}", flush=True)

    summary = {method: summarize_results(rows) for method, rows in rows_by_method.items()}
    paired = paired_stats(rows_by_method, baselines=["original", "tfl", "maia_fast"])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "paired_stats.json").write_text(json.dumps(paired, ensure_ascii=False, indent=2), encoding="utf-8")
    for method, stats in summary.items():
        (args.out_dir / f"{method}.summary.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps({"summary": summary, "paired_stats": paired}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
