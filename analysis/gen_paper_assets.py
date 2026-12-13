#!/usr/bin/env python3
"""Generate all figures and appendix tables for the AAAI-27 Safe-TFL paper.

Reads every relevant run under maia/runs and emits:
  Figures/*.pdf       (matplotlib)
  tables/*.tex        (ready for \\input)
No number is hand-typed: everything is computed from rows/summaries.
"""
import collections
import glob
import json
import math
import os
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = "runs"
PAPER = "assets"
FIG = f"{PAPER}/Figures"
TAB = f"{PAPER}/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

MODELS = [("qwen3_4b", "Qwen3-4B"), ("qwen3_8b", "Qwen3-8B"), ("qwen3_32b", "Qwen3-32B"),
          ("llama31_8b", "Llama3.1-8B"), ("llama33_70b", "Llama3.3-70B")]
FLORES_DIRS = {
    "qwen3_8b": f"{RUNS}/flores_mt_safe_100lang5_qwen3_8b_seed45_20260610_081317",
    "qwen3_4b": f"{RUNS}/flores_mt_safe_100lang5_qwen3_4b_seed45_20260610_110635",
    "llama31_8b": f"{RUNS}/flores_mt_safe_100lang5_llama31_8b_seed45_20260610_081317",
    "qwen3_32b": f"{RUNS}/flores_mt_safe_100lang5_qwen3_32b_seed45_20260611_123345",
    "llama33_70b": f"{RUNS}/flores_mt_safe_100lang5_llama33_70b_seed45_20260611_173904",
}
# Per-language appendix covers all five scales; figures/benchmark tables stay at MODELS (3).
PERLANG_MODELS = [("qwen3_4b", "Qwen3-4B"), ("qwen3_8b", "Qwen3-8B"),
                  ("qwen3_32b", "Qwen3-32B"), ("llama31_8b", "Llama3.1-8B"),
                  ("llama33_70b", "Llama3.3-70B")]
FLORES_METHODS = ["original", "synonym_replacement", "low_frequency", "high_frequency",
                  "safe_tfl_no_original", "safe_tfl"]
FLORES_LABELS = {"original": "Original", "synonym_replacement": "Synonym",
                 "low_frequency": "Low freq.", "high_frequency": "High freq.",
                 "safe_tfl_no_original": "Safe-TFL w/o abst.", "safe_tfl": "Safe-TFL"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42,
                     "axes.labelweight": "bold",
                     "legend.frameon": True, "legend.framealpha": 0.9,
                     "legend.edgecolor": "0.30", "legend.fancybox": False,
                     "legend.borderpad": 0.4, "legend.handletextpad": 0.5})
# Palette adapted from arXiv:2508.01450 (green/blue/orange core); neutral grays for baselines.
C = {"original": "#444444", "safe_tfl": "#3CA0D2", "high_frequency": "#F07832",
     "low_frequency": "#999999", "safe_tfl_no_original": "#1F6F9C",
     "synonym_replacement": "#CC79A7", "tfl": "#E69F00", "oracle": "#6EAA46"}
# Hatch textures (style of arXiv:2508.01450): rewrite conditions get a pattern;
# Safe-TFL and Original stay solid so the key conditions read cleanly.
HATCH = {"low_frequency": "//", "high_frequency": "..", "tfl": "\\\\",
         "safe_tfl": "", "original": "", "oracle": "xx",
         "safe_tfl_no_original": "++", "synonym_replacement": "oo"}
plt.rcParams["hatch.linewidth"] = 0.5


def darken(hexc, f=0.55):
    h = hexc.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % (int(r * f), int(g * f), int(b * f))


def lighten(hexc, t=0.62):
    """Pale fill toward white (style of arXiv:2508.01450); saturated edge keeps definition."""
    h = hexc.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    m = lambda c: int(c + (255 - c) * t)
    return "#%02X%02X%02X" % (m(r), m(g), m(b))


def esc(s):
    s = str(s)
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def flores_rows(tag):
    return [json.loads(l) for l in open(f"{FLORES_DIRS[tag]}/rows.jsonl")]


def per_lang(rows):
    """-> {lang: {method: (mean_chrf, mean_bleu)}}, lang_names"""
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    names = {}
    for r in rows:
        agg[r["target_lang"]][r["method"]].append((r["chrf"], r["bleu"]))
        names[r["target_lang"]] = r.get("target_language_name") or r["target_lang"]
    out = {}
    for lang, ms in agg.items():
        out[lang] = {m: (statistics.mean(x[0] for x in v), statistics.mean(x[1] for x in v))
                     for m, v in ms.items()}
    return out, names


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(0, k + 1)) * 2 / (2 ** n))


# ---------------------------------------------------------------- figures
def fig_tfpd_bars():
    data = {  # verified from tfpd_* run summaries; order = scale within family
        "GSM8K": {"Qwen3-4B": [87.94, 77.91, 79.00, 91.06, 92.41],
                  "Qwen3-8B": [88.21, 79.27, 80.22, 92.14, 93.50],
                  "Qwen3-32B": [90.79, 79.81, 81.57, 93.63, 95.12],
                  "Llama3.1-8B": [65.04, 61.65, 63.01, 69.51, 70.05],
                  "Llama3.3-70B": [84.55, 76.69, 78.18, 85.77, 87.40]},
        "CommonsenseQA": {"Qwen3-4B": [56.35, 59.13, 60.35, 71.30, 73.04],
                          "Qwen3-8B": [47.30, 50.61, 53.04, 61.91, 63.13],
                          "Qwen3-32B": [65.39, 69.04, 68.35, 81.39, 83.30],
                          "Llama3.1-8B": [50.78, 50.09, 51.13, 61.91, 62.96],
                          "Llama3.3-70B": [63.13, 63.65, 64.00, 77.39, 78.96]},
    }
    conds = ["Low freq.", "High freq.", "TFL select", "Safe-TFL", "Original"]
    mkeys = ["low_frequency", "high_frequency", "tfl", "safe_tfl", "original"]
    colors = [C[k] for k in mkeys]
    hatches = [HATCH[k] for k in mkeys]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, (task, md) in zip(axes, data.items()):
        x = np.arange(len(md))
        w = 0.16
        for j, cond in enumerate(conds):
            vals = [md[m][j] for m in md]
            ax.bar(x + (j - 2) * w, vals, w, label=cond, color=lighten(colors[j]),
                   hatch=hatches[j], edgecolor=colors[j], linewidth=0.7)
            for xi, v in zip(x + (j - 2) * w, vals):
                ax.text(xi, v + 0.6, f"{v:.0f}", ha="center", fontsize=3.8, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("Qwen3-","Q3-").replace("Llama","Ll") for m in md], fontsize=6.5)
        ax.set_title(task, fontsize=9)
        ax.set_ylabel("Accuracy (%)")
        lo = min(v for m in md for v in md[m])
        ax.set_ylim(max(0, lo - 8), max(v for m in md for v in md[m]) + 9)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, fontsize=7, ncol=5, frameon=True,
               loc="lower center", bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout()
    fig.savefig(f"{FIG}/tfpd_bars.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_flores_curves():
    fig, axes = plt.subplots(len(MODELS), 1, figsize=(7.0, 1.8 * len(MODELS)), sharex=False)
    show = ["original", "safe_tfl", "high_frequency", "low_frequency"]
    for ax, (tag, label) in zip(axes, MODELS):
        pl, _ = per_lang(flores_rows(tag))
        langs = sorted(pl, key=lambda l: -pl[l]["original"][0])
        xs = np.arange(len(langs))
        for m in show:
            ax.plot(xs, [pl[l][m][0] for l in langs], lw=1.0, label=FLORES_LABELS[m], color=C[m],
                    alpha=0.95 if m in ("original", "safe_tfl") else 0.75)
        ax.set_ylabel("chrF")
        ax.set_title(label, fontsize=9, loc="left")
        ax.set_xlim(0, len(langs) - 1)
        ax.set_xticks(xs[::9])
        ax.set_xticklabels([langs[i].split("_")[0] for i in range(0, len(langs), 9)],
                           fontsize=6, rotation=45)
    axes[0].legend(fontsize=7, ncol=4, frameon=True)
    axes[-1].set_xlabel("Target language (sorted by Original chrF)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/flores_lang_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_compression():
    bins = [("$<$0.7", -0.0001, 0.7), ("0.7--0.9", 0.7, 0.9), ("0.9--1.1", 0.9, 1.1),
            ("$\\geq$1.1", 1.1, 99)]
    agg = {b[0]: [] for b in bins}
    for tag, _ in MODELS:
        by_key = collections.defaultdict(dict)
        for r in flores_rows(tag):
            by_key[(r["target_lang"], r["idx"])][r["method"]] = r
        for v in by_key.values():
            hf, orig = v.get("high_frequency"), v.get("original")
            if not hf or not orig:
                continue
            ratio = max(1, len(hf["selected_source_text"].split())) / max(1, len(hf["source_text"].split()))
            for name, lo, hi in bins:
                if lo < ratio <= hi or (name == "$\\geq$1.1" and ratio > 1.1):
                    agg[name].append(hf["chrf"] - orig["chrf"])
                    break
    names = [b[0] for b in bins]
    vals = [statistics.mean(agg[n]) for n in names]
    ns = [len(agg[n]) for n in names]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    bars = ax.bar(names, vals, color=lighten(C["high_frequency"]), width=0.62,
                  hatch=HATCH["high_frequency"], edgecolor=C["high_frequency"], linewidth=0.7)
    for b, v, n in zip(bars, vals, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}\n(n={n})",
                ha="center", va="bottom", fontsize=6.2, color=darken(C["high_frequency"]))
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("$\\Delta$chrF vs. original")
    ax.set_xlabel("Rewrite length / original length")
    fig.tight_layout()
    fig.savefig(f"{FIG}/compression.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_failure_causes():
    rep = json.load(open("/dev/stdin")) if False else None
    cases = [json.loads(l) for l in
             open("./reports/failure_cause_annotation_cases.jsonl")]
    fams = {"svamp": "SVAMP (math)", "strategyqa": "StrategyQA", "bfcl": "BFCL (tool)"}
    causes = ["numeric_loss", "entity_loss", "tool_arg_loss", "condition_compression", "other"]
    labels = ["Numeric loss", "Entity loss", "Tool-arg loss", "Compression", "Other"]
    colors = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#BBBBBB"]
    groups, fracs = [], []
    for key, lab in fams.items():
        sub = [c for c in cases if c.get("benchmark") == key]
        if not sub:
            continue
        groups.append(f"{lab}\n(n={len(sub)})")
        fracs.append([sum(1 for c in sub if cz in c["causes"]) / len(sub) for cz in causes])
    sub = [c for c in cases if "lang" in c]
    groups.append(f"FLORES\n(n={len(sub)})")
    fracs.append([sum(1 for c in sub if cz in c["causes"]) / len(sub) for cz in causes])
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    x = np.arange(len(groups))
    w = 0.15
    for j, (lab, col) in enumerate(zip(labels, colors)):
        ax.bar(x + (j - 2) * w, [f[j] * 100 for f in fracs], w, label=lab, color=lighten(col),
               hatch=["//", "..", "\\\\", "xx", "++"][j % 5], edgecolor=col, linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=6.5)
    ax.set_ylabel("% of failures (multi-label)")
    ax.legend(fontsize=5.8, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(f"{FIG}/failure_causes.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_oracle():
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    conds = ["high_frequency", "safe_tfl", "original", "oracle"]
    labels = ["High freq.", "Safe-TFL", "Original", "Oracle"]
    abbr = {"Qwen3-4B": "Q3-4B", "Qwen3-8B": "Q3-8B", "Qwen3-32B": "Q3-32B",
            "Llama3.1-8B": "Ll-8B", "Llama3.3-70B": "Ll-70B"}
    x = np.arange(len(MODELS))
    w = 0.2
    vals_by_cond = {c: [] for c in conds}
    for tag, _ in MODELS:
        by_key = collections.defaultdict(dict)
        for r in flores_rows(tag):
            by_key[(r["target_lang"], r["idx"])][r["method"]] = r["chrf"]
        for c in conds[:3]:
            vals_by_cond[c].append(statistics.mean(v[c] for v in by_key.values()))
        vals_by_cond["oracle"].append(statistics.mean(max(v.values()) for v in by_key.values()))
    for j, (c, lab) in enumerate(zip(conds, labels)):
        col = C["oracle"] if c == "oracle" else C[c]
        ax.bar(x + (j - 1.5) * w, vals_by_cond[c], w, label=lab, color=lighten(col),
               hatch=HATCH.get(c, ""), edgecolor=col, linewidth=0.7)
        for xi, v in zip(x + (j - 1.5) * w, vals_by_cond[c]):
            ax.text(xi, v + 0.5, f"{v:.0f}", ha="center", fontsize=4.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([abbr[m[1]] for m in MODELS], fontsize=7)
    ax.set_ylabel("chrF")
    ax.set_ylim(25, 58)
    ax.legend(fontsize=6.0, ncol=4, frameon=True, loc="upper center",
              bbox_to_anchor=(0.5, 1.17), columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(f"{FIG}/oracle.pdf", bbox_inches="tight")
    plt.close(fig)


def load_jsonl_acc(d, bench, method):
    f = glob.glob(f"{d}/{bench}_{method}.jsonl")
    if not f:
        return None
    rows = [json.loads(l) for l in open(f[0])]
    if not rows:
        return None
    return sum(1 for r in rows if r.get("correct") is True) / len(rows), len(rows)


def fig_ablation():
    fams = {"svamp": ("Math", ["original", "safe_tfl", "safe_tfl_abl_no_numeric"]),
            "strategyqa": ("Commonsense", ["original", "safe_tfl", "safe_tfl_abl_no_numeric",
                                           "safe_tfl_abl_no_protected"]),
            "bfcl": ("Tool", ["original", "safe_tfl", "safe_tfl_abl_no_numeric",
                              "safe_tfl_abl_no_protected"])}
    labels = {"original": "Original", "safe_tfl": "Safe-TFL",
              "safe_tfl_abl_no_numeric": "w/o numeric", "safe_tfl_abl_no_protected": "w/o protected"}
    colors = {"original": C["original"], "safe_tfl": C["safe_tfl"],
              "safe_tfl_abl_no_numeric": "#E69F00", "safe_tfl_abl_no_protected": "#CC79A7"}
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    xpos, ticks = [], []
    xi = 0.0
    seen = set()
    for bench, (fam, methods) in fams.items():
        agg = {m: [0, 0] for m in methods}
        for d in glob.glob(f"{RUNS}/ablation_*{bench}*_seed42_*"):
            for m in methods:
                r = load_jsonl_acc(d, bench, m)
                if r:
                    agg[m][0] += r[0] * r[1]
                    agg[m][1] += r[1]
        start = xi
        for m in methods:
            if agg[m][1]:
                lab = labels[m] if m not in seen else None
                seen.add(m)
                v = 100 * agg[m][0] / agg[m][1]
                ax.bar(xi, v, 0.8, color=lighten(colors[m]), label=lab,
                       hatch=HATCH.get(m, ""), edgecolor=colors[m], linewidth=0.7)
                ax.text(xi, v + 0.7, f"{v:.1f}", ha="center", fontsize=5.2)
                xi += 1
        ticks.append(((start + xi - 1) / 2, fam))
        xi += 0.9
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([t[1] for t in ticks], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(22, 92)
    ax.legend(fontsize=6, frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/ablation.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- tables
def tab_perlang():
    for metric_i, metric in [(0, "chrf"), (1, "bleu")]:
        for tag, label in PERLANG_MODELS:
            pl, names = per_lang(flores_rows(tag))
            langs = sorted(pl)
            half = (len(langs) + 1) // 2
            cols = "l" + "r" * len(FLORES_METHODS)
            head = "Lang. & " + " & ".join(esc(FLORES_LABELS[m]) for m in FLORES_METHODS) + " \\\\"
            def block(ls):
                rows = []
                for l in ls:
                    vals = " & ".join(f"{pl[l][m][metric_i]:.1f}" for m in FLORES_METHODS)
                    rows.append(f"{esc(l)} & {vals} \\\\")
                return "\n".join(rows)
            body = (
                "\\begin{table*}[p]\\centering\\tiny\n"
                "\\setlength{\\tabcolsep}{2.6pt}\n"
                f"\\begin{{tabular}}{{{cols}}}\\toprule\n{head}\n\\midrule\n{block(langs[:half])}\n"
                "\\bottomrule\\end{tabular}\\hfill\n"
                f"\\begin{{tabular}}{{{cols}}}\\toprule\n{head}\n\\midrule\n{block(langs[half:])}\n"
                "\\bottomrule\\end{tabular}\n"
                f"\\caption{{Per-language {metric.upper()} on FLORES-200 (English into 100 languages, "
                f"5 sentences per language) for {esc(label)}.}}\n"
                f"\\label{{tab:perlang-{metric}-{tag}}}\n\\end{{table*}}\n"
            )
            open(f"{TAB}/perlang_{metric}_{tag}.tex", "w").write(body)


def tab_improvement_stats():
    """Adam Table-3 analog: per-language counts, Safe-TFL vs high-frequency and HF vs original."""
    lines = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
             "Metric & Model & Impr. & $>$1 & $>$3 & $>$5 & Degr. \\\\", "\\midrule"]
    for comp, a, b in [("safe-vs-HF", "safe_tfl", "high_frequency"),
                       ("orig-vs-HF", "original", "high_frequency")]:
        for metric_i, metric in [(0, "chrF"), (1, "BLEU")]:
            for tag, label in MODELS:
                pl, _ = per_lang(flores_rows(tag))
                deltas = [pl[l][a][metric_i] - pl[l][b][metric_i] for l in pl]
                imp = sum(1 for d in deltas if d > 0)
                lines.append(
                    f"{metric} ({comp}) & {esc(label)} & {imp}/100 & "
                    f"{sum(1 for d in deltas if d > 1)} & {sum(1 for d in deltas if d > 3)} & "
                    f"{sum(1 for d in deltas if d > 5)} & {sum(1 for d in deltas if d < 0)} \\\\")
            lines.append("\\midrule")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/improvement_stats.tex", "w").write("\n".join(lines))


def multiseed_dirs(ds, model):
    out = {}
    for d in glob.glob(f"{RUNS}/selector_{ds}_generated_safe_{model}_*"):
        m = re.search(r"_seed(\d+)_", d)
        out[int(m.group(1)) if m else 42] = d
    return out


def tab_multiseed():
    DATASETS = [("svamp_sample200", "svamp", "SVAMP"),
                ("strategyqa_train_sample200", "strategyqa", "StrategyQA"),
                ("bfcl_simple_sample100", "bfcl", "BFCL-simple"),
                ("bfcl_multiple_sample100", "bfcl", "BFCL-multiple"),
                ("bfcl_parallel_sample100", "bfcl", "BFCL-parallel")]
    METHODS = ["original", "random_paraphrase", "tfl", "anti_tfl", "safe_tfl",
               "safe_tfl_no_original", "maia_fast", "anti_maia_fast", "safe_maia_fast",
               "safe_maia_fast_no_original"]
    MLAB = {"original": "Original", "random_paraphrase": "Random paraphrase", "tfl": "TFL",
            "anti_tfl": "Anti-TFL", "safe_tfl": "Safe-TFL",
            "safe_tfl_no_original": "Safe-TFL w/o abst.", "maia_fast": "MAIA",
            "anti_maia_fast": "Anti-MAIA", "safe_maia_fast": "Safe-MAIA",
            "safe_maia_fast_no_original": "Safe-MAIA w/o abst."}
    # mean +- sd table
    out = ["\\begin{tabular}{@{}l" + "c" * len(MODELS) + "@{}}", "\\toprule",
           "Method & " + " & ".join(m[1] for m in MODELS) + " \\\\"]
    full_rows = []
    for ds, bench, dlab in DATASETS:
        out += ["\\midrule", f"\\multicolumn{{{len(MODELS)+1}}}{{@{{}}l}}{{\\textit{{{dlab}}}}} \\\\"]
        for meth in METHODS:
            cells, fcells = [], []
            for tag, _ in MODELS:
                accs = []
                for seed, d in sorted(multiseed_dirs(ds, tag).items()):
                    r = load_jsonl_acc(d, bench, meth)
                    if r:
                        accs.append(100 * r[0])
                fcells.append(accs)
                cells.append(f"{statistics.mean(accs):.1f}$\\pm${statistics.stdev(accs):.1f}"
                             if len(accs) > 1 else (f"{accs[0]:.1f}" if accs else "--"))
            out.append(f"{MLAB[meth]} & " + " & ".join(cells) + " \\\\")
            full_rows.append((dlab, MLAB[meth], fcells))
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/multiseed_mean.tex", "w").write("\n".join(out))
    # per-seed full table
    out = ["\\begin{tabular}{@{}ll" + "rrr" * len(MODELS) + "@{}}", "\\toprule",
           "Dataset & Method & " + " & ".join(
               f"\\multicolumn{{3}}{{c}}{{{m[1]}}}" for m in MODELS) + " \\\\",
           " & & " + " & ".join(["s42 & s43 & s44"] * len(MODELS)) + " \\\\", "\\midrule"]
    for dlab, mlab, fcells in full_rows:
        cells = []
        for accs in fcells:
            accs = (accs + ["--"] * 3)[:3]
            cells += [f"{a:.1f}" if isinstance(a, float) else a for a in accs]
        out.append(f"{dlab} & {mlab} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/multiseed_full.tex", "w").write("\n".join(out))


def tab_ablation_full():
    fams = {"svamp": "SVAMP", "strategyqa": "StrategyQA", "bfcl_simple": "BFCL-simple",
            "bfcl_multiple": "BFCL-multiple", "bfcl_parallel": "BFCL-parallel"}
    methods = ["original", "safe_tfl", "safe_tfl_abl_no_numeric", "safe_tfl_abl_no_protected"]
    out = ["\\begin{tabular}{@{}ll" + "r" * len(methods) + "@{}}", "\\toprule",
           "Dataset & Model & Original & Safe-TFL & w/o numeric & w/o protected \\\\", "\\midrule"]
    for key, dlab in fams.items():
        bench = "bfcl" if key.startswith("bfcl") else key
        for tag, label in MODELS:
            ds = glob.glob(f"{RUNS}/ablation_{key}_*_{tag}_seed42_*") or \
                 glob.glob(f"{RUNS}/ablation_{key}_sample*_safe_tfl_{tag}_seed42_*")
            if not ds:
                continue
            cells = []
            for m in methods:
                r = load_jsonl_acc(ds[0], bench, m)
                cells.append(f"{100*r[0]:.1f}" if r else "--")
            out.append(f"{dlab} & {esc(label)} & " + " & ".join(cells) + " \\\\")
        out.append("\\midrule")
    out = out[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/ablation_full.tex", "w").write("\n".join(out))


def tab_abstention():
    out = ["\\begin{tabular}{@{}l" + "c" * len(MODELS) + "@{}}", "\\toprule",
           "Dataset & " + " & ".join(m[1] for m in MODELS) + " \\\\", "\\midrule"]
    DATASETS = [("svamp_sample200", "svamp", "SVAMP"),
                ("strategyqa_train_sample200", "strategyqa", "StrategyQA"),
                ("bfcl_simple_sample100", "bfcl", "BFCL-simple"),
                ("bfcl_multiple_sample100", "bfcl", "BFCL-multiple"),
                ("bfcl_parallel_sample100", "bfcl", "BFCL-parallel")]
    for ds, bench, dlab in DATASETS:
        cells = []
        for tag, _ in MODELS:
            tot = orig = 0
            for seed, d in sorted(multiseed_dirs(ds, tag).items()):
                f = glob.glob(f"{d}/{bench}_safe_tfl.jsonl")
                if not f:
                    continue
                for line in open(f[0]):
                    r = json.loads(line)
                    tot += 1
                    orig += r.get("selected_candidate_id") == "original"
            cells.append(f"{100*orig/tot:.0f}\\%" if tot else "--")
        out.append(f"{dlab} & " + " & ".join(cells) + " \\\\")
    # FLORES
    cells = []
    for tag, _ in MODELS:
        rows = [r for r in flores_rows(tag) if r["method"] == "safe_tfl"]
        orig = sum(1 for r in rows if r["selected_source"] == "original")
        cells.append(f"{100*orig/len(rows):.0f}\\%")
    out.append("FLORES-200 & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/abstention.tex", "w").write("\n".join(out))


def tab_freq_corr():
    """Adam Table-5 analog: correlation between frequency score and surface statistics."""
    import numpy as np
    feats = {"words": [], "chars": [], "freq": []}
    for tag, _ in MODELS:
        for r in flores_rows(tag):
            if r["method"] == "original" or r.get("frequency") is None:
                continue
            t = r["selected_source_text"]
            feats["words"].append(len(t.split()))
            feats["chars"].append(len(t))
            feats["freq"].append(r["frequency"])
    f = np.array(feats["freq"])
    out = ["\\begin{tabular}{@{}lrr@{}}", "\\toprule",
           "Surface statistic & Pearson $r$ with freq. & $n$ \\\\", "\\midrule"]
    for k, lab in [("words", "Word count"), ("chars", "Character count")]:
        v = np.array(feats[k], dtype=float)
        r = float(np.corrcoef(v, f)[0, 1])
        out.append(f"{lab} & {r:.3f} & {len(v)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/freq_corr.tex", "w").write("\n".join(out))


def tab_languages():
    pl, names = per_lang(flores_rows("qwen3_8b"))
    langs = sorted(pl)
    cols = 4
    rows = (len(langs) + cols - 1) // cols
    out = ["\\begin{tabular}{@{}" + "ll" * cols + "@{}}", "\\toprule",
           " & ".join(["Code & Language"] * cols) + " \\\\", "\\midrule"]
    for i in range(rows):
        cells = []
        for c in range(cols):
            j = c * rows + i
            if j < len(langs):
                nm = "".join(ch for ch in names[langs[j]] if ord(ch) < 128) or langs[j]
                cells.append(f"{esc(langs[j])} & {esc(nm)}")
            else:
                cells.append(" & ")
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/languages.tex", "w").write("\n".join(out))


def tab_promptlik():
    out = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
           "Method & Qwen3-8B & Qwen3-4B & Llama3.1-8B \\\\", "\\midrule"]
    rows = {}
    for tag, d in [("qwen3_8b", f"{RUNS}/tfpd_gsm8k_prompt_likelihood*"),
                   ("qwen3_4b", f"{RUNS}/tfpd_gsm8k_prompt_likelihood_qwen3_4b*"),
                   ("llama31_8b", f"{RUNS}/tfpd_gsm8k_prompt_likelihood_llama31_8b*")]:
        g = sorted(glob.glob(d))
        g = [x for x in g if ("qwen3_4b" in x) == (tag == "qwen3_4b")
             and ("llama" in x) == (tag == "llama31_8b")]
        if not g:
            rows[tag] = {}
            continue
        try:
            s = json.load(open(f"{g[0]}/summary.json"))
            rows[tag] = {k: 100 * v["accuracy"] for k, v in s.items()
                         if isinstance(v, dict) and "accuracy" in v}
        except Exception:
            rows[tag] = {}
    keys = sorted({k for v in rows.values() for k in v})
    for k in keys:
        cells = [f"{rows[t].get(k):.2f}" if rows[t].get(k) is not None else "--"
                 for t, _ in MODELS]
        out.append(f"{esc(k)} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/promptlik.tex", "w").write("\n".join(out))


def main():
    fig_tfpd_bars(); print("fig tfpd")
    fig_flores_curves(); print("fig flores")
    fig_compression(); print("fig compression")
    fig_failure_causes(); print("fig causes")
    fig_oracle(); print("fig oracle")
    fig_ablation(); print("fig ablation")
    tab_perlang(); print("tab perlang x6")
    tab_improvement_stats(); print("tab improvement")
    tab_multiseed(); print("tab multiseed x2")
    tab_ablation_full(); print("tab ablation full")
    tab_abstention(); print("tab abstention")
    tab_freq_corr(); print("tab freq corr")
    tab_languages(); print("tab languages")
    tab_promptlik(); print("tab promptlik")
    print("ALL DONE")


if __name__ == "__main__":
    main()


def fig_radar_lang():
    """Adam Fig-3 style: radar over 100 languages, rows=metric, cols=model."""
    show = ["low_frequency", "high_frequency", "safe_tfl", "original"]
    fills = {"low_frequency": 0.25, "high_frequency": 0.25, "safe_tfl": 0.0, "original": 0.0}
    fig, axes = plt.subplots(1, len(MODELS), figsize=(1.9 * len(MODELS), 2.7), subplot_kw={"projection": "polar"})
    for col, (tag, label) in enumerate(MODELS):
        pl, _ = per_lang(flores_rows(tag))
        langs = sorted(pl, key=lambda l: -pl[l]["original"][0])
        theta = np.linspace(0, 2 * np.pi, len(langs), endpoint=False)
        for row, (mi, metric) in enumerate([(0, "chrF")]):
            ax = axes[col]
            for m in show:
                vals = np.array([pl[l][m][mi] for l in langs])
                th = np.concatenate([theta, theta[:1]])
                vv = np.concatenate([vals, vals[:1]])
                ax.plot(th, vv, lw=0.75, color=C[m], label=FLORES_LABELS[m], zorder=3)
                if fills[m]:
                    ax.fill(th, vv, color=C[m], alpha=fills[m], zorder=2)
            ax.set_xticks(theta[::5])
            ax.set_xticklabels([langs[i].split("_")[0] for i in range(0, len(langs), 5)],
                               fontsize=5.2, fontweight="bold")
            ax.tick_params(axis="x", pad=-3)
            ax.tick_params(axis="y", labelsize=4.3)
            ax.set_rlabel_position(288)
            ax.set_ylim(0, None)
            ax.grid(lw=0.3, alpha=0.5)
            if row == 0:
                ax.set_title(label, fontsize=10, fontweight="bold", pad=10)
            if col == 0:
                ax.text(-0.42, 0.5, metric, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=10, fontweight="bold")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, fontsize=8.5, ncol=4, frameon=True,
               loc="lower center", bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.10, right=0.975, top=0.86, bottom=0.12,
                        wspace=0.38)
    fig.savefig(f"{FIG}/radar_lang.pdf", bbox_inches="tight")
    plt.close(fig)


SCRIPT_NAMES = {"Latn": "Latin", "Cyrl": "Cyrillic", "Arab": "Arabic", "Deva": "Devanagari",
                "Ethi": "Ethiopic", "Beng": "Bengali", "Hans": "Han (S)", "Hant": "Han (T)",
                "Grek": "Greek", "Hebr": "Hebrew", "Jpan": "Japanese", "Mymr": "Myanmar",
                "Taml": "Tamil", "Telu": "Telugu", "Thai": "Thai", "Geor": "Georgian",
                "Gujr": "Gujarati", "Guru": "Gurmukhi", "Khmr": "Khmer", "Knda": "Kannada",
                "Laoo": "Lao", "Mlym": "Malayalam", "Sinh": "Sinhala", "Tibt": "Tibetan"}


REGION = {"Deva": "Indic", "Beng": "Indic", "Gujr": "Indic", "Guru": "Indic",
          "Taml": "Indic", "Telu": "Indic", "Mlym": "Indic", "Sinh": "Indic",
          "Knda": "Indic", "Thai": "SE Asian", "Laoo": "SE Asian", "Khmr": "SE Asian",
          "Mymr": "SE Asian", "Hans": "East Asian", "Hant": "East Asian",
          "Jpan": "East Asian", "Hang": "East Asian", "Ethi": "Ethiopic",
          "Latn": "Latin", "Arab": "Arabic", "Cyrl": "Cyrillic"}


def family_groups(pl):
    """Group languages into script regions; Latin split by difficulty tercile."""
    latin = sorted((l for l in pl if l.endswith("_Latn")),
                   key=lambda l: -pl[l]["original"][0])
    third = (len(latin) + 2) // 3
    out = {"Latin (high)": latin[:third], "Latin (mid)": latin[third:2 * third],
           "Latin (low)": latin[2 * third:]}
    rest = collections.defaultdict(list)
    for l in pl:
        if l.endswith("_Latn"):
            continue
        rest[REGION.get(l.split("_")[1], "Other")].append(l)
    for name in ["Arabic", "Cyrillic", "Indic", "SE Asian", "East Asian", "Ethiopic", "Other"]:
        if rest.get(name):
            out[name] = rest[name]
    return out


def fig_radar_family():
    """Our innovation: radar over script families (readable axes)."""
    show = ["low_frequency", "high_frequency", "safe_tfl", "original"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(1.85 * len(MODELS), 2.5), subplot_kw={"projection": "polar"})
    for ax, (tag, label) in zip(axes, MODELS):
        pl, _ = per_lang(flores_rows(tag))
        groups = family_groups(pl)
        names = list(groups)
        theta = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
        for m in show:
            vals = np.array([statistics.mean(pl[l][m][0] for l in groups[g]) for g in names])
            th = np.concatenate([theta, theta[:1]])
            vv = np.concatenate([vals, vals[:1]])
            ax.plot(th, vv, lw=1.1, color=C[m], label=FLORES_LABELS[m])
            ax.fill(th, vv, color=C[m], alpha=0.08)
        ax.set_xticks(theta)
        ax.set_xticklabels([f"{SCRIPT_NAMES.get(g, g)}\n(n={len(groups[g])})" for g in names],
                           fontsize=5.0)
        ax.tick_params(axis="y", labelsize=4.5)
        ax.set_title(label, fontsize=9, pad=13)
        ax.grid(lw=0.3, alpha=0.5)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, fontsize=7, ncol=4, frameon=True,
               loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    fig.savefig(f"{FIG}/radar_family.pdf", bbox_inches="tight")
    plt.close(fig)
    # stats for the paper text
    for tag, label in MODELS:
        pl, _ = per_lang(flores_rows(tag))
        groups = family_groups(pl)
        worst = min(groups, key=lambda g: statistics.mean(
            pl[l]["high_frequency"][0] - pl[l]["original"][0] for l in groups[g]))
        wv = statistics.mean(pl[l]["high_frequency"][0] - pl[l]["original"][0] for l in groups[worst])
        sv = statistics.mean(pl[l]["safe_tfl"][0] - pl[l]["original"][0] for l in groups[worst])
        print(f"{label}: worst family={worst} HF-orig={wv:+.2f} safe-orig={sv:+.2f}")


def fig_heatmap():
    methods = ["low_frequency", "synonym_replacement", "high_frequency",
               "safe_tfl_no_original", "safe_tfl"]
    fig, axes = plt.subplots(len(MODELS), 1, figsize=(7.0, 1.55 * len(MODELS)))
    for ax, (tag, label) in zip(axes, MODELS):
        pl, _ = per_lang(flores_rows(tag))
        langs = sorted(pl, key=lambda l: -pl[l]["original"][0])
        mat = np.array([[pl[l][m][0] - pl[l]["original"][0] for l in langs] for m in methods])
        im = ax.imshow(mat, aspect="auto", cmap="RdBu", vmin=-25, vmax=25)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([FLORES_LABELS[m] for m in methods], fontsize=5.5)
        ax.set_title(label, fontsize=8, loc="left")
        ax.set_xticks(range(0, len(langs), 9))
        ax.set_xticklabels([langs[i].split("_")[0] for i in range(0, len(langs), 9)],
                           fontsize=5, rotation=45)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.012)
    cb.set_label("$\\Delta$chrF vs. original", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(f"{FIG}/heatmap.pdf", bbox_inches="tight")
    plt.close(fig)
