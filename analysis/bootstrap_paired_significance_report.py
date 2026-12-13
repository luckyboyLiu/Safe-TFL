#!/usr/bin/env python3
"""Build bootstrap CI and paired significance reports from completed runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


RUN_ROOT = Path("runs")
REPORT_ROOT = Path("./reports")


@dataclass(frozen=True)
class RunSpec:
    family: str
    model: str
    benchmark: str
    path: Path


def read_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def canonical_method_name(jsonl_path: Path) -> str:
    stem = jsonl_path.stem
    for prefix in (
        "gsm8k_",
        "commonsenseqa_",
        "csqa_",
        "svamp_",
        "strategyqa_",
        "bfcl_",
    ):
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def row_id(row: dict[str, Any], idx: int) -> str:
    for key in ("id", "original_id", "question_id"):
        val = row.get(key)
        if val is not None:
            return str(val)
    return str(idx)


def correctness_map(rows: list[dict[str, Any]]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for i, row in enumerate(rows):
        if row.get("correct") is None:
            continue
        out[row_id(row, i)] = bool(row["correct"])
    return out


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    vals = sorted(vals)
    pos = (len(vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def deterministic_seed(*parts: str) -> int:
    h = hashlib.sha256("||".join(parts).encode()).hexdigest()
    return int(h[:16], 16)


def bootstrap_mean_ci(values: list[float], *, iters: int, seed: int) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    samples = []
    for _ in range(iters):
        samples.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    return (percentile(samples, 0.025), percentile(samples, 0.975))


def mcnemar_exact_p(method_only: int, baseline_only: int) -> float | None:
    n = method_only + baseline_only
    if n == 0:
        return None
    k = min(method_only, baseline_only)
    # Two-sided exact binomial test under p=0.5.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def summarize_accuracy(
    method: str,
    cmap: dict[str, bool],
    *,
    iters: int,
    seed_prefix: str,
) -> dict[str, Any]:
    values = [1.0 if v else 0.0 for _, v in sorted(cmap.items())]
    n = len(values)
    acc = sum(values) / n if n else float("nan")
    lo, hi = bootstrap_mean_ci(
        values, iters=iters, seed=deterministic_seed(seed_prefix, method, "acc")
    )
    return {
        "method": method,
        "n": n,
        "correct": int(sum(values)),
        "accuracy": acc,
        "bootstrap_95_ci": [lo, hi],
    }


def paired_delta(
    method: str,
    baseline: str,
    maps: dict[str, dict[str, bool]],
    *,
    iters: int,
    seed_prefix: str,
) -> dict[str, Any] | None:
    if method not in maps or baseline not in maps:
        return None
    ids = sorted(set(maps[method]) & set(maps[baseline]))
    if not ids:
        return None
    diffs = [
        (1.0 if maps[method][item_id] else 0.0)
        - (1.0 if maps[baseline][item_id] else 0.0)
        for item_id in ids
    ]
    delta = sum(diffs) / len(diffs)
    lo, hi = bootstrap_mean_ci(
        diffs,
        iters=iters,
        seed=deterministic_seed(seed_prefix, method, baseline, "delta"),
    )
    method_only = sum(
        bool(maps[method][item_id]) and not bool(maps[baseline][item_id])
        for item_id in ids
    )
    baseline_only = sum(
        bool(maps[baseline][item_id]) and not bool(maps[method][item_id])
        for item_id in ids
    )
    return {
        "method": method,
        "baseline": baseline,
        "n": len(ids),
        "method_correct": sum(bool(maps[method][item_id]) for item_id in ids),
        "baseline_correct": sum(bool(maps[baseline][item_id]) for item_id in ids),
        "delta_accuracy": delta,
        "delta_correct": method_only - baseline_only,
        "bootstrap_95_ci": [lo, hi],
        "method_only": method_only,
        "baseline_only": baseline_only,
        "mcnemar_exact_p": mcnemar_exact_p(method_only, baseline_only),
    }


def parse_run(path: Path) -> RunSpec | None:
    name = path.name
    if not (path / "summary.json").exists():
        return None
    if "adamstyle_safe_tfl_offline" in name:
        bench = "commonsenseqa" if "commonsenseqa" in name else "gsm8k"
        model = re.search(r"offline_(.+?)_202", name)
        return RunSpec("official_safe_tfl", model.group(1) if model else "unknown", bench, path)
    if "safe_maia_pair_full" in name:
        bench = "commonsenseqa" if "commonsenseqa" in name else "gsm8k"
        model = re.search(r"full_(.+?)_202", name)
        return RunSpec("official_safe_maia", model.group(1) if model else "unknown", bench, path)
    if name.startswith("selector_") and "generated_safe" in name:
        model = re.search(r"generated_safe_(.+?)_202", name)
        if "bfcl_simple" in name:
            bench = "bfcl_simple"
        elif "bfcl_multiple" in name:
            bench = "bfcl_multiple"
        elif "bfcl_parallel" in name:
            bench = "bfcl_parallel"
        elif "strategyqa" in name:
            bench = "strategyqa"
        elif "svamp" in name:
            bench = "svamp"
        else:
            bench = "generated"
        return RunSpec("generated_safe", model.group(1) if model else "unknown", bench, path)
    return None


def discover_runs(run_root: Path) -> list[RunSpec]:
    specs = []
    for path in sorted(run_root.iterdir()):
        if path.is_dir():
            spec = parse_run(path)
            if spec is not None:
                specs.append(spec)
    return specs


def load_method_maps(path: Path) -> dict[str, dict[str, bool]]:
    maps: dict[str, dict[str, bool]] = {}
    for jsonl in sorted(path.glob("*.jsonl")):
        if jsonl.name.endswith("candidate_pool.jsonl"):
            continue
        method = canonical_method_name(jsonl)
        try:
            rows = read_jsonl(jsonl)
        except json.JSONDecodeError:
            continue
        cmap = correctness_map(rows)
        if cmap:
            maps[method] = cmap
    return maps


def comparison_plan(family: str, maps: dict[str, dict[str, bool]]) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]]
    if family == "official_safe_tfl":
        candidates = [
            ("high", "low"),
            ("tfl_pair_offline", "low"),
            ("safe_tfl_pair_offline", "tfl_pair_offline"),
            ("safe_tfl_pair_offline", "low"),
            ("safe_tfl_pair_offline", "high"),
            ("safe_tfl_pair_offline", "original"),
            ("safe_tfl_pair_no_original_offline", "safe_tfl_pair_offline"),
        ]
    elif family == "official_safe_maia":
        candidates = [
            ("safe_maia_pair", "maia_pair"),
            ("safe_maia_pair", "anti_maia_pair"),
            ("safe_maia_pair", "original"),
            ("safe_maia_pair_no_original", "safe_maia_pair"),
        ]
    else:
        candidates = [
            ("tfl", "original"),
            ("safe_tfl", "tfl"),
            ("safe_tfl", "original"),
            ("safe_tfl_no_original", "safe_tfl"),
            ("maia_fast", "original"),
            ("safe_maia_fast", "maia_fast"),
            ("safe_maia_fast", "original"),
            ("safe_maia_fast_no_original", "safe_maia_fast"),
        ]
    return [(m, b) for m, b in candidates if m in maps and b in maps]


def format_pct(x: float) -> str:
    if math.isnan(x):
        return "nan"
    return f"{100 * x:.2f}"


def p_to_str(p: float | None) -> str:
    if p is None:
        return "-"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def report_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Statistical rigor report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Bootstrap iterations: {report['bootstrap_iters']}",
        f"- Runs included: {len(report['runs'])}",
        "",
        "## Paired comparisons",
        "",
        "| Family | Model | Benchmark | Method vs baseline | n | Delta acc | 95% CI | McNemar p |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    comparisons: list[dict[str, Any]] = []
    for run in report["runs"]:
        for comp in run["paired_comparisons"]:
            row = {
                "family": run["family"],
                "model": run["model"],
                "benchmark": run["benchmark"],
                **comp,
            }
            comparisons.append(row)
    comparisons.sort(
        key=lambda r: (
            r["family"],
            r["model"],
            r["benchmark"],
            r["baseline"],
            r["method"],
        )
    )
    for comp in comparisons:
        lo, hi = comp["bootstrap_95_ci"]
        lines.append(
            "| {family} | {model} | {benchmark} | {method} - {baseline} | {n} | {delta} | [{lo}, {hi}] | {p} |".format(
                family=comp["family"],
                model=comp["model"],
                benchmark=comp["benchmark"],
                method=comp["method"],
                baseline=comp["baseline"],
                n=comp["n"],
                delta=format_pct(comp["delta_accuracy"]),
                lo=format_pct(lo),
                hi=format_pct(hi),
                p=p_to_str(comp["mcnemar_exact_p"]),
            )
        )
    lines.extend(
        [
            "",
            "## Accuracy CIs",
            "",
            "| Family | Model | Benchmark | Method | correct/n | Accuracy | 95% CI |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    accuracy_rows = []
    for run in report["runs"]:
        for acc in run["accuracy"]:
            accuracy_rows.append(
                {
                    "family": run["family"],
                    "model": run["model"],
                    "benchmark": run["benchmark"],
                    **acc,
                }
            )
    accuracy_rows.sort(
        key=lambda r: (r["family"], r["model"], r["benchmark"], r["method"])
    )
    for acc in accuracy_rows:
        lo, hi = acc["bootstrap_95_ci"]
        lines.append(
            "| {family} | {model} | {benchmark} | {method} | {correct}/{n} | {acc} | [{lo}, {hi}] |".format(
                family=acc["family"],
                model=acc["model"],
                benchmark=acc["benchmark"],
                method=acc["method"],
                correct=acc["correct"],
                n=acc["n"],
                acc=format_pct(acc["accuracy"]),
                lo=format_pct(lo),
                hi=format_pct(hi),
            )
        )
    lines.append("")
    return "\n".join(lines)


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    runs = []
    for spec in discover_runs(args.run_root):
        maps = load_method_maps(spec.path)
        if not maps:
            continue
        seed_prefix = f"{spec.family}/{spec.model}/{spec.benchmark}/{spec.path.name}"
        accuracy = [
            summarize_accuracy(method, cmap, iters=args.bootstrap_iters, seed_prefix=seed_prefix)
            for method, cmap in sorted(maps.items())
        ]
        paired = [
            comp
            for method, baseline in comparison_plan(spec.family, maps)
            if (
                comp := paired_delta(
                    method,
                    baseline,
                    maps,
                    iters=args.bootstrap_iters,
                    seed_prefix=seed_prefix,
                )
            )
            is not None
        ]
        runs.append(
            {
                "family": spec.family,
                "model": spec.model,
                "benchmark": spec.benchmark,
                "path": str(spec.path),
                "accuracy": accuracy,
                "paired_comparisons": paired,
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bootstrap_iters": args.bootstrap_iters,
        "runs": runs,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--report-root", type=Path, default=REPORT_ROOT)
    parser.add_argument("--bootstrap-iters", type=int, default=2000)
    args = parser.parse_args(list(argv) if argv is not None else None)

    args.report_root.mkdir(parents=True, exist_ok=True)
    report = build_report(args)
    ts = time.strftime("%Y%m%d_%H%M%S")
    json_path = args.report_root / f"statistical_rigor_{ts}.json"
    md_path = args.report_root / f"statistical_rigor_{ts}.md"
    latest_json = args.report_root / "latest_statistical_rigor_report.json"
    latest_md = args.report_root / "latest_statistical_rigor_report.md"
    json_text = json.dumps(report, indent=2, ensure_ascii=False)
    md_text = report_markdown(report)
    json_path.write_text(json_text + "\n")
    md_path.write_text(md_text)
    latest_json.write_text(json_text + "\n")
    latest_md.write_text(md_text)
    print(md_path)
    print(latest_md)
    print(f"runs={len(report['runs'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
