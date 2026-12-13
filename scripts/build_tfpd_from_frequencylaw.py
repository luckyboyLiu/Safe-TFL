#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import asdict, is_dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maia.io import load_examples
from maia.text import normalize_space, tokenize


def default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(type(obj).__name__)


def read_lines(path: Path) -> list[str]:
    return [normalize_space(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "half": "0.5",
    "quarter": "0.25",
    "quarters": "0.25",
    "third": "0.333333",
    "thirds": "0.333333",
}


STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "from",
    "with",
    "by",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "do",
    "does",
    "did",
    "how",
    "what",
    "when",
    "where",
    "why",
    "which",
    "who",
    "whom",
    "whose",
    "if",
    "then",
    "than",
    "into",
    "onto",
    "per",
    "each",
    "every",
    "all",
    "any",
    "some",
    "many",
    "much",
    "more",
    "less",
    "most",
    "least",
    "total",
    "together",
    "remaining",
    "rest",
    "have",
    "has",
    "had",
    "he",
    "she",
    "it",
    "they",
    "them",
    "his",
    "her",
    "their",
    "him",
    "you",
    "i",
    "we",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "can",
    "could",
    "would",
    "should",
    "will",
    "may",
    "might",
    "not",
    "no",
    "yes",
    "after",
    "before",
    "during",
    "over",
    "under",
    "out",
    "up",
    "down",
    "about",
    "against",
    "between",
    "among",
    "through",
}
STOPWORDS.discard("out")


def extract_numbers(text: str) -> list[str]:
    nums = [n.replace(",", "") for n in re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)]
    for tok in tokenize(text.replace("-", " ")):
        value = NUMBER_WORDS.get(tok)
        if value is not None:
            nums.append(value)
    return nums


def numeric_similarity(a: str, b: str) -> float:
    a_nums = extract_numbers(a)
    b_nums = extract_numbers(b)
    if not a_nums and not b_nums:
        return 0.5
    if not a_nums or not b_nums:
        return 0.0
    a_set = set(a_nums)
    b_set = set(b_nums)
    overlap = len(a_set & b_set)
    return (2 * overlap) / (len(a_set) + len(b_set))


def text_similarity(a: str, b: str) -> float:
    a_norm = normalize_space(a.lower())
    b_norm = normalize_space(b.lower())
    seq = SequenceMatcher(None, a_norm, b_norm).ratio()
    at = set(tokenize(a))
    bt = set(tokenize(b))
    jac = len(at & bt) / len(at | bt) if at and bt else 0.0
    num = numeric_similarity(a, b)
    return 0.45 * seq + 0.25 * jac + 0.30 * num


def pair_similarity(high: str, low: str, original: str) -> float:
    high_score = text_similarity(high, original)
    low_score = text_similarity(low, original)
    pair_num = max(numeric_similarity(high, original), numeric_similarity(low, original))
    return 0.40 * max(high_score, low_score) + 0.25 * ((high_score + low_score) / 2) + 0.35 * pair_num


def token_f1(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens and not b_tokens:
        return 0.5
    if not a_tokens or not b_tokens:
        return 0.0
    overlap = len(a_tokens & b_tokens)
    return (2 * overlap) / (len(a_tokens) + len(b_tokens))


def numeric_f1(a_nums: set[str], b_nums: set[str]) -> float:
    if not a_nums and not b_nums:
        return 0.5
    if not a_nums or not b_nums:
        return 0.0
    overlap = len(a_nums & b_nums)
    return (2 * overlap) / (len(a_nums) + len(b_nums))


def content_tokens(text: str) -> set[str]:
    def normalize_token(tok: str) -> str:
        if len(tok) > 5 and tok.endswith("ies"):
            return tok[:-3] + "y"
        if len(tok) > 5 and tok.endswith("ing"):
            stem = tok[:-3]
            return stem[:-1] if len(stem) > 3 and stem[-1] == stem[-2] else stem
        if len(tok) > 4 and tok.endswith("ed"):
            stem = tok[:-2]
            return stem[:-1] if len(stem) > 3 and stem[-1] == stem[-2] else stem
        if len(tok) > 4 and tok.endswith("s"):
            return tok[:-1]
        return tok

    return {
        normalize_token(tok)
        for tok in tokenize(text.replace("-", " "))
        if tok not in STOPWORDS
        and tok not in NUMBER_WORDS
        and not tok.isdigit()
        and len(tok) > 1
    }


def weighted_sum(tokens: set[str], idf: dict[str, float], unknown_weight: float) -> float:
    return sum(idf.get(tok, unknown_weight) for tok in tokens)


def weighted_f1(
    a_tokens: set[str],
    a_weight: float,
    b_tokens: set[str],
    b_weight: float,
    idf: dict[str, float],
    unknown_weight: float,
) -> float:
    if not a_tokens and not b_tokens:
        return 0.5
    if not a_tokens or not b_tokens:
        return 0.0
    overlap_weight = weighted_sum(a_tokens & b_tokens, idf, unknown_weight)
    denom = a_weight + b_weight
    return (2.0 * overlap_weight / denom) if denom else 0.0


def weighted_jaccard(
    a_tokens: set[str],
    b_tokens: set[str],
    idf: dict[str, float],
    unknown_weight: float,
) -> float:
    if not a_tokens and not b_tokens:
        return 0.5
    if not a_tokens or not b_tokens:
        return 0.0
    numerator = weighted_sum(a_tokens & b_tokens, idf, unknown_weight)
    denominator = weighted_sum(a_tokens | b_tokens, idf, unknown_weight)
    return numerator / denominator if denominator else 0.0


def align_pair_to_examples(
    high: str,
    low: str,
    examples,
    start_idx: int,
    window: int,
    remaining_pairs: int,
) -> tuple[int, float]:
    if start_idx >= len(examples):
        raise IndexError(f"Alignment start index {start_idx} exceeds {len(examples)} examples")
    best_idx = start_idx
    best_score = -1.0
    max_start = len(examples) - remaining_pairs
    upper = min(len(examples), start_idx + window, max_start + 1)
    if upper <= start_idx:
        upper = min(len(examples), start_idx + 1)
    for idx in range(start_idx, upper):
        score = pair_similarity(high, low, examples[idx].input)
        if score > best_score:
            best_idx = idx
            best_score = score
    return best_idx, best_score


def align_pairs_beam(
    high_lines: list[str],
    low_lines: list[str],
    examples,
    *,
    window: int,
    beam_width: int,
    local_top_k: int,
    skip_penalty: float,
) -> list[tuple[int, float]]:
    """Monotonic alignment with beam search.

    The official release stores only paired paraphrases, not original example
    indices. TFPD preserves source order, so a monotonic beam avoids greedy
    local mistakes while still allowing discarded source examples to be skipped.
    """
    n_pairs = len(high_lines)
    n_examples = len(examples)
    beams: list[tuple[float, int, list[tuple[int, float]]]] = [(0.0, -1, [])]
    score_cache: dict[tuple[int, int], float] = {}
    for pair_idx, (high, low) in enumerate(zip(high_lines, low_lines)):
        remaining_pairs = n_pairs - pair_idx
        next_beams: list[tuple[float, int, list[tuple[int, float]]]] = []
        for total_score, last_idx, path in beams:
            start = last_idx + 1
            if start >= n_examples:
                continue
            max_start = n_examples - remaining_pairs
            upper = min(n_examples, start + window, max_start + 1)
            if upper <= start:
                continue
            local: list[tuple[float, int]] = []
            for idx in range(start, upper):
                key = (pair_idx, idx)
                score = score_cache.get(key)
                if score is None:
                    score = pair_similarity(high, low, examples[idx].input)
                    score_cache[key] = score
                local.append((score, idx))
            local.sort(key=lambda item: item[0], reverse=True)
            for score, idx in local[:local_top_k]:
                skipped = idx - last_idx - 1
                adjusted = score - skip_penalty * skipped
                next_beams.append((total_score + adjusted, idx, path + [(idx, score)]))
        if not next_beams:
            raise RuntimeError(f"Beam alignment failed at pair {pair_idx}")
        next_beams.sort(key=lambda item: item[0], reverse=True)
        beams = next_beams[:beam_width]
    best = max(beams, key=lambda item: item[0])
    return best[2]


def build_idf_score_matrix(high_lines: list[str], low_lines: list[str], examples):
    import numpy as np

    def alignment_text(ex) -> str:
        choice_text = " ".join(str(c.get("text", "")) for c in (ex.choices or []))
        return f"{ex.input} {choice_text}"

    example_texts = [alignment_text(ex) for ex in examples]
    example_tokens = [content_tokens(text) for text in example_texts]
    example_nums = [set(extract_numbers(text)) for text in example_texts]
    df: Counter[str] = Counter()
    for toks in example_tokens:
        df.update(toks)
    n_examples = len(examples)
    idf = {tok: math.log((n_examples + 1) / (count + 1)) + 1.0 for tok, count in df.items()}
    unknown_weight = math.log(n_examples + 1) + 1.0
    example_weights = [weighted_sum(toks, idf, unknown_weight) for toks in example_tokens]

    pair_features = []
    for high, low in zip(high_lines, low_lines):
        high_tokens = content_tokens(high)
        low_tokens = content_tokens(low)
        pair_tokens = high_tokens | low_tokens
        high_nums = set(extract_numbers(high))
        low_nums = set(extract_numbers(low))
        pair_features.append(
            {
                "high_tokens": high_tokens,
                "low_tokens": low_tokens,
                "pair_tokens": pair_tokens,
                "high_weight": weighted_sum(high_tokens, idf, unknown_weight),
                "low_weight": weighted_sum(low_tokens, idf, unknown_weight),
                "pair_weight": weighted_sum(pair_tokens, idf, unknown_weight),
                "high_nums": high_nums,
                "low_nums": low_nums,
                "pair_nums": high_nums | low_nums,
            }
        )

    def score_pair(pair_idx: int, ex_idx: int) -> float:
        feat = pair_features[pair_idx]
        ex_tokens = example_tokens[ex_idx]
        ex_weight = example_weights[ex_idx]
        tok = max(
            weighted_f1(feat["high_tokens"], feat["high_weight"], ex_tokens, ex_weight, idf, unknown_weight),
            weighted_f1(feat["low_tokens"], feat["low_weight"], ex_tokens, ex_weight, idf, unknown_weight),
            weighted_f1(feat["pair_tokens"], feat["pair_weight"], ex_tokens, ex_weight, idf, unknown_weight),
        )
        jac = weighted_jaccard(feat["pair_tokens"], ex_tokens, idf, unknown_weight)
        num = max(
            numeric_f1(feat["high_nums"], example_nums[ex_idx]),
            numeric_f1(feat["low_nums"], example_nums[ex_idx]),
            numeric_f1(feat["pair_nums"], example_nums[ex_idx]),
        )
        # IDF-weighted content tokens stop common numbers and names from
        # swamping rare anchors such as objects and task-specific nouns.
        return 0.78 * tok + 0.12 * jac + 0.10 * num

    matrix = np.empty((len(high_lines), len(examples)), dtype=np.float32)
    for pair_idx in range(len(high_lines)):
        for ex_idx in range(len(examples)):
            matrix[pair_idx, ex_idx] = score_pair(pair_idx, ex_idx)
    return matrix


def align_pairs_independent(
    high_lines: list[str],
    low_lines: list[str],
    examples,
    *,
    top_k: int,
) -> list[tuple[int, float]]:
    matrix = build_idf_score_matrix(high_lines, low_lines, examples)
    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-matrix)
        assigned = [(-1, -1.0)] * len(high_lines)
        for row, col in zip(row_ind, col_ind):
            assigned[int(row)] = (int(col), float(matrix[row, col]))
        if any(idx < 0 for idx, _score in assigned):
            raise RuntimeError("Hungarian assignment did not cover every pair")
        return assigned
    except Exception:
        pass

    candidates_by_pair: list[list[tuple[float, int]]] = []
    for pair_idx in range(len(high_lines)):
        local = [(float(matrix[pair_idx, ex_idx]), ex_idx) for ex_idx in range(len(examples))]
        local.sort(key=lambda item: item[0], reverse=True)
        candidates_by_pair.append(local[:top_k])

    assignment: list[tuple[int, float] | None] = [None] * len(high_lines)
    used: set[int] = set()
    edges: list[tuple[float, int, int]] = []
    for pair_idx, local in enumerate(candidates_by_pair):
        for score, ex_idx in local:
            edges.append((score, pair_idx, ex_idx))
    edges.sort(reverse=True)
    for score, pair_idx, ex_idx in edges:
        if assignment[pair_idx] is None and ex_idx not in used:
            assignment[pair_idx] = (ex_idx, score)
            used.add(ex_idx)

    for pair_idx, value in enumerate(assignment):
        if value is not None:
            continue
        best_idx = -1
        best_score = -1.0
        for ex_idx in range(len(examples)):
            if ex_idx in used:
                continue
            score = float(matrix[pair_idx, ex_idx])
            if score > best_score:
                best_idx = ex_idx
                best_score = score
        if best_idx < 0:
            raise RuntimeError(f"Could not assign pair {pair_idx}")
        assignment[pair_idx] = (best_idx, best_score)
        used.add(best_idx)
    return [value for value in assignment if value is not None]


def align_pairs_monotonic(
    high_lines: list[str],
    low_lines: list[str],
    examples,
    *,
    skip_penalty: float,
) -> list[tuple[int, float]]:
    """Exact increasing-order alignment using IDF scores.

    Official TFPD text files preserve source order but omit source IDs. This DP
    keeps that monotonic constraint and avoids global Hungarian swaps on CSQA.
    """
    import numpy as np

    matrix = build_idf_score_matrix(high_lines, low_lines, examples)
    n_pairs, n_examples = matrix.shape
    neg = -1e9
    prev = np.full(n_examples, neg, dtype=np.float32)
    back = np.full((n_pairs, n_examples), -1, dtype=np.int32)

    max_j = n_examples - n_pairs
    for j in range(0, max_j + 1):
        prev[j] = matrix[0, j] - skip_penalty * j

    for pair_idx in range(1, n_pairs):
        curr = np.full(n_examples, neg, dtype=np.float32)
        best_val = neg
        best_idx = -1
        lo = pair_idx
        hi = n_examples - (n_pairs - pair_idx)
        for j in range(lo, hi + 1):
            k = j - 1
            candidate = float(prev[k]) + skip_penalty * k
            if candidate > best_val:
                best_val = candidate
                best_idx = k
            if best_idx >= 0:
                curr[j] = matrix[pair_idx, j] - skip_penalty * (j - 1) + best_val
                back[pair_idx, j] = best_idx
        prev = curr

    last_idx = int(prev.argmax())
    if float(prev[last_idx]) <= neg / 2:
        raise RuntimeError("Monotonic alignment failed")
    alignment: list[tuple[int, float]] = [(-1, -1.0)] * n_pairs
    cur = last_idx
    for pair_idx in range(n_pairs - 1, -1, -1):
        alignment[pair_idx] = (cur, float(matrix[pair_idx, cur]))
        cur = int(back[pair_idx, cur]) if pair_idx > 0 else -1
    return alignment


def build_tfpd(
    *,
    benchmark: str,
    task_type: str,
    split_name: str,
    high_path: Path,
    low_path: Path,
    source_paths: list[Path],
    out_dir: Path,
    window: int,
    min_score: float,
    use_beam: bool,
    independent: bool,
    monotonic: bool,
    beam_width: int,
    local_top_k: int,
    skip_penalty: float,
) -> None:
    high_lines = read_lines(high_path)
    low_lines = read_lines(low_path)
    if len(high_lines) != len(low_lines):
        raise ValueError(f"High/low line counts differ: {len(high_lines)} vs {len(low_lines)}")

    examples = []
    for path in source_paths:
        examples.extend(load_examples(path))

    out_dir.mkdir(parents=True, exist_ok=True)
    paired_path = out_dir / f"{benchmark}_tfpd_pairs.jsonl"
    high_jsonl = out_dir / f"{benchmark}_tfpd_high.jsonl"
    low_jsonl = out_dir / f"{benchmark}_tfpd_low.jsonl"
    report_path = out_dir / f"{benchmark}_tfpd_alignment_report.json"

    if monotonic:
        alignment = align_pairs_monotonic(
            high_lines,
            low_lines,
            examples,
            skip_penalty=skip_penalty,
        )
    elif independent:
        alignment = align_pairs_independent(
            high_lines,
            low_lines,
            examples,
            top_k=max(local_top_k, 32),
        )
    elif use_beam:
        alignment = align_pairs_beam(
            high_lines,
            low_lines,
            examples,
            window=window,
            beam_width=beam_width,
            local_top_k=local_top_k,
            skip_penalty=skip_penalty,
        )
    else:
        alignment = []
        current = 0
        total_pairs = len(high_lines)
        for pair_idx, (high, low) in enumerate(zip(high_lines, low_lines)):
            remaining_pairs = total_pairs - pair_idx
            match_idx, score = align_pair_to_examples(high, low, examples, current, window, remaining_pairs)
            alignment.append((match_idx, score))
            current = match_idx + 1

    rows: list[dict[str, Any]] = []
    weak: list[dict[str, Any]] = []
    used: set[int] = set()
    for pair_idx, (high, low) in enumerate(zip(high_lines, low_lines)):
        match_idx, score = alignment[pair_idx]
        if match_idx in used:
            raise RuntimeError(f"Duplicate alignment index {match_idx} at pair {pair_idx}")
        used.add(match_idx)
        ex = examples[match_idx]
        row = {
            "id": f"{benchmark}_tfpd_{pair_idx}",
            "benchmark": benchmark,
            "split": split_name,
            "task_type": task_type,
            "original_id": ex.id,
            "original_input": ex.input,
            "high_input": high,
            "low_input": low,
            "target": ex.target,
            "choices": ex.choices,
            "metadata": {
                **ex.metadata,
                "frequencylaw_high_path": str(high_path),
                "frequencylaw_low_path": str(low_path),
                "aligned_source_index": match_idx,
                "alignment_score": score,
            },
        }
        rows.append(row)
        if score < min_score:
            weak.append(row)

    with paired_path.open("w", encoding="utf-8") as f_pair, high_jsonl.open("w", encoding="utf-8") as f_high, low_jsonl.open("w", encoding="utf-8") as f_low:
        for row in rows:
            f_pair.write(json.dumps(row, ensure_ascii=False, default=default) + "\n")
            base = {
                "id": row["id"],
                "benchmark": benchmark,
                "split": split_name,
                "task_type": task_type,
                "target": row["target"],
                "choices": row["choices"],
                "metadata": row["metadata"],
            }
            f_high.write(json.dumps({**base, "input": row["high_input"], "frequency_partition": "high"}, ensure_ascii=False, default=default) + "\n")
            f_low.write(json.dumps({**base, "input": row["low_input"], "frequency_partition": "low"}, ensure_ascii=False, default=default) + "\n")

    scores = [row["metadata"]["alignment_score"] for row in rows]
    report = {
        "benchmark": benchmark,
        "pairs": len(rows),
        "source_examples": len(examples),
        "min_score": min(scores) if scores else None,
        "avg_score": sum(scores) / len(scores) if scores else None,
        "weak_count": len(weak),
        "weak_examples": [
            {
                "id": row["id"],
                "original_id": row["original_id"],
                "score": row["metadata"]["alignment_score"],
                "high_input": row["high_input"],
                "low_input": row["low_input"],
                "original_input": row["original_input"],
            }
            for row in weak[:20]
        ],
        "outputs": {
            "pairs": str(paired_path),
            "high": str(high_jsonl),
            "low": str(low_jsonl),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build normalized TFPD JSONL files from the official frequencylaw text files.")
    ap.add_argument("--frequencylaw-dir", type=Path, default=Path("data/frequencylaw_release"))
    ap.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/tfpd_frequencylaw"))
    ap.add_argument("--benchmark", choices=["gsm8k", "csqa", "all"], default="all")
    ap.add_argument("--window", type=int, default=80)
    ap.add_argument("--min-score", type=float, default=0.38)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--independent", action="store_true")
    ap.add_argument("--monotonic", action="store_true", help="Use exact monotonic IDF alignment.")
    ap.add_argument("--beam-width", type=int, default=200)
    ap.add_argument("--local-top-k", type=int, default=16)
    ap.add_argument("--skip-penalty", type=float, default=0.002)
    args = ap.parse_args()

    if args.benchmark in {"gsm8k", "all"}:
        build_tfpd(
            benchmark="gsm8k",
            task_type="math_reasoning",
            split_name="tfpd_frequencylaw",
            high_path=args.frequencylaw_dir / "datasets/gsm8k-highfrequency.txt",
            low_path=args.frequencylaw_dir / "datasets/gsm8k-lowfrequency.txt",
            source_paths=[args.processed_root / "gsm8k/test.jsonl"],
            out_dir=args.out_dir,
            window=args.window,
            min_score=args.min_score,
            use_beam=not args.greedy,
            independent=args.independent,
            monotonic=args.monotonic,
            beam_width=args.beam_width,
            local_top_k=args.local_top_k,
            skip_penalty=args.skip_penalty,
        )
    if args.benchmark in {"csqa", "all"}:
        build_tfpd(
            benchmark="commonsenseqa",
            task_type="commonsense",
            split_name="tfpd_frequencylaw",
            high_path=args.frequencylaw_dir / "datasets/csqa-highfrequency.txt",
            low_path=args.frequencylaw_dir / "datasets/csqa-lowfrequency.txt",
            source_paths=[args.processed_root / "commonsenseqa/train.jsonl"],
            out_dir=args.out_dir,
            window=max(args.window, 140),
            min_score=args.min_score,
            use_beam=not args.greedy,
            independent=args.independent,
            monotonic=args.monotonic,
            beam_width=args.beam_width,
            local_top_k=args.local_top_k,
            skip_penalty=args.skip_penalty,
        )


if __name__ == "__main__":
    main()
