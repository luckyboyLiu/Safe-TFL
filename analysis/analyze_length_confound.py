#!/usr/bin/env python3
"""Offline length-confound analysis.

Reviewer concern: "high-frequency rewrites win just because they are shorter /
simpler, not because they are more frequent." Rebuttal from existing data:
tfl and anti_tfl select from the SAME candidate pool per example, so we can
restrict to pairs whose selected sentences have similar length and check
whether the frequency effect survives.

Benchmarks: paired accuracy of tfl vs anti_tfl on the length-matched subset.
FLORES: paired chrF of high_frequency vs low_frequency rows, same restriction.
Also reports length-ratio strata so the effect can be seen within each stratum.
"""
import collections
import glob
import json
import math

MAIA_RUNS = "runs"
TOL = 0.15  # |len_hf - len_lf| <= TOL * len_original


def wc(s: str) -> int:
    return max(1, len((s or "").split()))


def mcnemar_p(b: int, c: int) -> float:
    """Exact binomial McNemar p (two-sided) on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) * 2 / (2 ** n)
    return min(1.0, p)


def benchmarks() -> list[str]:
    lines = ["## Benchmarks: tfl vs anti_tfl, paired on the same example", ""]
    pooled = collections.Counter()
    table = ["| subset | pairs | tfl acc | anti_tfl acc | tfl-only wins | anti-only wins | McNemar p |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for matched_only in (False, True):
        agg = collections.Counter()
        for d in sorted(glob.glob(f"{MAIA_RUNS}/selector_*_generated_safe_*")):
            tfl_f = glob.glob(f"{d}/*_tfl.jsonl")
            anti_f = glob.glob(f"{d}/*_anti_tfl.jsonl")
            if not tfl_f or not anti_f:
                continue
            tfl = {json.loads(l)["id"]: json.loads(l) for l in open(tfl_f[0])}
            anti = {json.loads(l)["id"]: json.loads(l) for l in open(anti_f[0])}
            for i in set(tfl) & set(anti):
                t, a = tfl[i], anti[i]
                if matched_only:
                    n0 = wc(t["original_input"])
                    if abs(wc(t["selected_input"]) - wc(a["selected_input"])) > TOL * n0:
                        continue
                tc, ac = t.get("correct") is True, a.get("correct") is True
                agg["n"] += 1
                agg["t_ok"] += tc
                agg["a_ok"] += ac
                agg["t_only"] += tc and not ac
                agg["a_only"] += ac and not tc
        label = "length-matched (|Δlen| ≤ 15% of original)" if matched_only else "all pairs"
        n = agg["n"] or 1
        table.append(
            f"| {label} | {agg['n']} | {agg['t_ok']/n:.3f} | {agg['a_ok']/n:.3f} "
            f"| {agg['t_only']} | {agg['a_only']} | {mcnemar_p(agg['t_only'], agg['a_only']):.2e} |"
        )
        pooled[label] = agg["n"]
    return lines + table + [""]


def flores() -> list[str]:
    lines = ["## FLORES: high_frequency vs low_frequency, paired per sentence", ""]
    table = ["| model | subset | pairs | mean chrF HF | mean chrF LF | HF - LF |",
             "|---|---|---:|---:|---:|---:|"]
    strata_lines = ["", "### chrF delta vs original, by length-ratio stratum of the selected rewrite (high_frequency rows, all models)", "",
                    "| length ratio vs original | rows | mean ΔchrF vs original | mean frequency score |",
                    "|---|---:|---:|---:|"]
    strata = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for d in sorted(glob.glob(f"{MAIA_RUNS}/flores_mt_safe_100lang5_*")):
        try:
            rows = [json.loads(l) for l in open(f"{d}/rows.jsonl")]
        except FileNotFoundError:
            continue
        if not rows or sum(1 for r in rows if not (r["prediction"] or "").strip()) > len(rows) / 2:
            continue  # skip the broken first 4b run
        model = rows[0]["model"]
        by_key = collections.defaultdict(dict)
        for r in rows:
            by_key[(r["target_lang"], r["idx"])][r["method"]] = r
        for matched_only in (False, True):
            hf_s = lf_s = 0.0
            n = 0
            for v in by_key.values():
                hf, lf = v.get("high_frequency"), v.get("low_frequency")
                if not hf or not lf:
                    continue
                if matched_only:
                    n0 = wc(hf["source_text"])
                    if abs(wc(hf["selected_source_text"]) - wc(lf["selected_source_text"])) > TOL * n0:
                        continue
                hf_s += hf["chrf"]
                lf_s += lf["chrf"]
                n += 1
            label = "length-matched" if matched_only else "all pairs"
            if n:
                table.append(f"| {model} | {label} | {n} | {hf_s/n:.2f} | {lf_s/n:.2f} | {hf_s/n - lf_s/n:+.2f} |")
        for v in by_key.values():
            hf, orig = v.get("high_frequency"), v.get("original")
            if not hf or not orig:
                continue
            ratio = wc(hf["selected_source_text"]) / wc(hf["source_text"])
            bin_ = "<0.7" if ratio < 0.7 else "0.7-0.9" if ratio < 0.9 else "0.9-1.1" if ratio < 1.1 else ">=1.1"
            s = strata[bin_]
            s[0] += 1
            s[1] += hf["chrf"] - orig["chrf"]
            s[2] += hf.get("frequency") or 0.0
    for b in ["<0.7", "0.7-0.9", "0.9-1.1", ">=1.1"]:
        if strata[b][0]:
            n, dsum, fsum = strata[b]
            strata_lines.append(f"| {b} | {n} | {dsum/n:+.2f} | {fsum/n:.3f} |")
    return lines + table + strata_lines + [""]


def main() -> None:
    out = ["# Length-confound analysis (offline, from existing runs)", "",
           f"Pairing rule: tfl/HF vs anti_tfl/LF selections from the same candidate pool; "
           f"length-matched subset keeps pairs with |len(HF) - len(LF)| <= {TOL:.0%} of the original length.", ""]
    out += benchmarks()
    out += flores()
    report = "\n".join(out)
    path = "./reports/length_confound_analysis.md"
    open(path, "w").write(report)
    print(report)
    print("saved to", path)


if __name__ == "__main__":
    main()
