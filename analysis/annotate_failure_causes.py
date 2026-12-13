#!/usr/bin/env python3
"""Annotate failure causes for frequency-driven rewrite selection.

For every benchmark case where a frequency method (tfl) is wrong but the
original input is right, classify what the selected rewrite lost relative to
the original: numeric constraints, named entities, tool-schema arguments, or
aggressive compression. Same analysis for FLORES high_frequency rows with a
large chrF drop. Pure offline; reuses the safety heuristics from
run_selector_study.py.
"""
import argparse
import collections
import glob
import importlib.util
import json
import os
import sys

MAIA = "."
sys.path.insert(0, os.path.join(MAIA, "src"))
spec = importlib.util.spec_from_file_location(
    "selector_study", os.path.join(MAIA, "scripts", "run_selector_study.py")
)
selector_study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector_study)

from maia.faithfulness import numeric_constraint_score  # noqa: E402

COMPRESSION_RATIO = 0.65


def classify(original: str, selected: str, task_type: str) -> list[str]:
    causes = []
    if numeric_constraint_score(original, selected, task_type) < 0.999:
        causes.append("numeric_loss")
    task_l = task_type.lower()
    if task_l in {"tool", "tool_calling"}:
        protected = selector_study._tool_schema_constraints(original)
        label = "tool_arg_loss"
    else:
        protected = selector_study._named_entity_phrases(original)
        label = "entity_loss"
    if protected:
        sel_l = selected.lower()
        kept = sum(1 for p in protected if p.lower() in sel_l)
        if kept < len(protected):
            causes.append(label)
    if len(selected.split()) < COMPRESSION_RATIO * len(original.split()):
        causes.append("condition_compression")
    if not causes:
        causes.append("other")
    return causes


def benchmark_failures(method: str) -> tuple[dict, list[dict]]:
    stats = collections.defaultdict(collections.Counter)
    cases = []
    for d in sorted(glob.glob(f"{MAIA}/runs/selector_*_generated_safe_*")):
        run = os.path.basename(d)
        files = glob.glob(f"{d}/*_{method}.jsonl")
        orig_files = glob.glob(f"{d}/*_original.jsonl")
        if not files or not orig_files:
            continue
        orig_by_id = {}
        for f in orig_files:
            for line in open(f):
                r = json.loads(line)
                orig_by_id[r["id"]] = r
        for f in files:
            for line in open(f):
                r = json.loads(line)
                o = orig_by_id.get(r["id"])
                if o is None or r.get("correct") is not False or o.get("correct") is not True:
                    continue
                causes = classify(r["original_input"], r["selected_input"], r["task_type"])
                key = (r["benchmark"], r["task_type"])
                stats[key].update(causes)
                stats[key]["_total_failures"] += 1
                cases.append({
                    "run": run, "id": r["id"], "benchmark": r["benchmark"],
                    "task_type": r["task_type"], "causes": causes,
                    "original_input": r["original_input"],
                    "selected_input": r["selected_input"],
                })
    return stats, cases


def flores_failures(min_drop: float = 10.0) -> tuple[dict, list[dict]]:
    stats = collections.defaultdict(collections.Counter)
    cases = []
    for d in sorted(glob.glob(f"{MAIA}/runs/flores_mt_safe_100lang5_*")):
        rows_path = os.path.join(d, "rows.jsonl")
        if not os.path.exists(rows_path):
            continue
        rows = [json.loads(l) for l in open(rows_path)]
        if not rows or sum(1 for r in rows if not (r["prediction"] or "").strip()) > len(rows) / 2:
            continue  # skip the broken 4b run
        model = rows[0]["model"]
        by_key = collections.defaultdict(dict)
        for r in rows:
            by_key[(r["target_lang"], r["idx"])][r["method"]] = r
        for (lang, idx), methods in by_key.items():
            hf, orig = methods.get("high_frequency"), methods.get("original")
            if not hf or not orig:
                continue
            if orig["chrf"] - hf["chrf"] < min_drop:
                continue
            causes = classify(hf["source_text"], hf["selected_source_text"], "translation")
            stats[model].update(causes)
            stats[model]["_total_failures"] += 1
            cases.append({
                "model": model, "lang": lang, "idx": idx, "causes": causes,
                "chrf_drop": round(orig["chrf"] - hf["chrf"], 2),
                "original_source": hf["source_text"],
                "selected_source": hf["selected_source_text"],
            })
    return stats, cases


def fmt_section(title: str, stats: dict) -> list[str]:
    lines = [f"## {title}", ""]
    lines.append("| group | failures | numeric_loss | entity_loss | tool_arg_loss | condition_compression | other |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key in sorted(stats, key=str):
        c = stats[key]
        n = c["_total_failures"]
        name = key if isinstance(key, str) else " / ".join(key)
        lines.append(
            f"| {name} | {n} | "
            + " | ".join(
                f"{c[cause]} ({100 * c[cause] / n:.0f}%)" if n else "0"
                for cause in ["numeric_loss", "entity_loss", "tool_arg_loss", "condition_compression", "other"]
            )
            + " |"
        )
    lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default="./reports/failure_cause_annotation")
    args = ap.parse_args()

    bench_stats, bench_cases = benchmark_failures("tfl")
    flores_stats, flores_cases = flores_failures()

    lines = ["# Failure-cause annotation (heuristic, multi-label)", "",
             "Failure = frequency-selected rewrite wrong while original right "
             "(benchmarks, method=tfl) or chrF drop >= 10 vs original (FLORES, method=high_frequency).", ""]
    lines += fmt_section("Benchmarks (tfl failures, all models/seeds pooled)", bench_stats)
    lines += fmt_section("FLORES high_frequency failures (per model)", flores_stats)
    report = "\n".join(lines)

    with open(f"{args.out_prefix}.md", "w") as f:
        f.write(report)
    with open(f"{args.out_prefix}_cases.jsonl", "w") as f:
        for c in bench_cases + flores_cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(report)
    print(f"cases: {len(bench_cases)} benchmark + {len(flores_cases)} flores -> {args.out_prefix}_cases.jsonl")


if __name__ == "__main__":
    main()
