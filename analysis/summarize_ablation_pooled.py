#!/usr/bin/env python3
"""Pooled summary + McNemar significance for the Safe-TFL component ablation.

Pairs safe_tfl against each leave-one-out variant on the same example, pooled
across models and datasets (and broken out by task family, since each safety
component only binds on its own task type).
"""
import collections
import glob
import json
import math

MAIA_RUNS = "runs"
MODELS = ["qwen3_4b", "qwen3_8b", "qwen3_32b", "llama31_8b", "llama33_70b"]


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(0, k + 1)) * 2 / (2 ** n))


def load(d: str, bench: str, method: str) -> dict:
    f = glob.glob(f"{d}/{bench}_{method}.jsonl")
    if not f:
        return {}
    return {json.loads(l)["id"]: json.loads(l).get("correct") is True for l in open(f[0])}


def main() -> None:
    fams = {"svamp": "math", "strategyqa": "commonsense", "bfcl": "tool"}
    acc = collections.defaultdict(lambda: collections.Counter())   # (family, method) -> ok/n
    pairs = collections.defaultdict(lambda: collections.Counter()) # (family, comparison) -> b/c

    for model in MODELS:
        for d in sorted(glob.glob(f"{MAIA_RUNS}/ablation_*_{model}_seed42_*")):
            bench = next(b for b in fams if f"_{b}" in d or f"/{'ablation_'+b}" in d or b in d)
            fam = fams[bench]
            data = {m: load(d, bench, m) for m in
                    ["original", "safe_tfl", "safe_tfl_abl_no_numeric", "safe_tfl_abl_no_protected"]}
            for m, rows in data.items():
                if rows:
                    acc[(fam, m)]["ok"] += sum(rows.values())
                    acc[(fam, m)]["n"] += len(rows)
            base = data["safe_tfl"]
            for other_name in ["safe_tfl_abl_no_numeric", "safe_tfl_abl_no_protected", "original"]:
                other = data[other_name]
                for i in set(base) & set(other):
                    key = (fam, f"safe_tfl vs {other_name}")
                    pairs[key]["safe_only"] += base[i] and not other[i]
                    pairs[key]["other_only"] += other[i] and not base[i]
                    pairs[key]["n"] += 1

    lines = ["# Safe-TFL component ablation: pooled across 3 models (seed42)", "",
             "## Accuracy by task family", "",
             "| family | method | accuracy | n |", "|---|---|---:|---:|"]
    for (fam, m), c in sorted(acc.items()):
        lines.append(f"| {fam} | {m} | {c['ok']/c['n']:.3f} | {c['n']} |")
    lines += ["", "## Paired McNemar: safe_tfl vs each variant (pooled over models)", "",
              "| family | comparison | pairs | safe_tfl-only wins | variant-only wins | p |",
              "|---|---|---:|---:|---:|---:|"]
    for (fam, comp), c in sorted(pairs.items()):
        p = mcnemar_p(c["safe_only"], c["other_only"])
        lines.append(f"| {fam} | {comp} | {c['n']} | {c['safe_only']} | {c['other_only']} | {p:.3g} |")
    report = "\n".join(lines)
    path = "./reports/ablation_pooled_mcnemar.md"
    open(path, "w").write(report)
    print(report)
    print("\nsaved to", path)


if __name__ == "__main__":
    main()
