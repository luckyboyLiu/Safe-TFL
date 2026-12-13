#!/usr/bin/env python3
"""③ Frequency-proxy invariance check, fully offline.

For every cached candidate pool, rebuild the unigram counts under variants:
  A  inputs+targets of the shipped corpus file (reproduces the run)
  B  inputs only (answer strings excluded)
  C  train-split inputs only (disjoint from eval where applicable)
  D  wordfreq Zipf external estimator (if installed)
and measure how often the frequency-argmax (TFL choice) and the safe-set
argmax (Safe-TFL choice) change vs variant A.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, "src")
from maia.text import tokenize  # same tokenizer as the runs

RUNS = Path("runs")
DATA = Path("data/processed")
MODELS = ["qwen3_4b", "qwen3_8b", "qwen3_32b", "llama31_8b", "llama33_70b"]
SEEDS = ["42", "43", "44"]
TAU = 0.999

CORPUS = {  # dataset -> (shipped corpus file, disjoint-split variant or None)
    "svamp_sample200": (DATA/"svamp/test.jsonl", None),
    "strategyqa_train_sample200": (DATA/"strategyqa/train.jsonl", DATA/"strategyqa/test.jsonl"),
    "bfcl_simple_sample100": (DATA/"bfcl", None),
    "bfcl_multiple_sample100": (DATA/"bfcl", None),
    "bfcl_parallel_sample100": (DATA/"bfcl", None),
}
BENCH = {"svamp_sample200": "svamp", "strategyqa_train_sample200": "strategyqa",
         "bfcl_simple_sample100": "bfcl", "bfcl_multiple_sample100": "bfcl",
         "bfcl_parallel_sample100": "bfcl"}

def texts_from(path: Path, include_target: bool):
    keys = ("input", "question", "text", "prompt") + (("target",) if include_target else ())
    files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in keys:
                v = row.get(k)
                if isinstance(v, str):
                    yield v

def build_counts(path: Path, include_target: bool) -> Counter:
    c = Counter()
    for t in texts_from(path, include_target):
        c.update(tokenize(t))
    return c

class Est:
    def __init__(self, counts: Counter, alpha=0.1):
        self.c, self.a = counts, alpha
        self.total = sum(counts.values()); self.vocab = max(len(counts), 1)
    def score(self, text: str) -> float:
        toks = tokenize(text)
        if not toks: return 0.0
        den = self.total + self.a * self.vocab
        return sum(math.log((self.c.get(t, 0) + self.a) / den) for t in toks) / len(toks)

def wordfreq_est():
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return None
    class W:
        def score(self, text):
            toks = tokenize(text)
            return sum(zipf_frequency(t, "en") for t in toks) / len(toks) if toks else 0.0
    return W()

def selector_dir(ds, m, s):
    pats = list(RUNS.glob(f"selector_{ds}_generated_safe_{m}_seed{s}_*"))
    if not pats and s == "42":
        pats = [p for p in RUNS.glob(f"selector_{ds}_generated_safe_{m}_2*") if "_seed" not in p.name]
    return sorted(pats)[-1] if pats else None

def choices(pool_rows, est):
    """(tfl_choice_id, safe_choice_id) per example under estimator est."""
    out = {}
    for r in pool_rows:
        cands = r["candidates"]
        safety = r.get("safety_scores") or {}
        scores = {c["id"]: est.score(c["text"]) for c in cands}
        tfl = max(scores, key=lambda i: scores[i])
        safe_ids = [c["id"] for c in cands if float(safety.get(c["id"], 0.0)) >= TAU or c["id"] == "original"]
        safe = max(safe_ids, key=lambda i: scores[i]) if safe_ids else "original"
        out[r["id"]] = (tfl, safe)
    return out

def main():
    wf = wordfreq_est()
    agg = defaultdict(lambda: [0, 0, 0])  # variant -> [tfl_changed, safe_changed, n]
    repro = [0, 0]  # A vs cached tfl selection: same, total
    for ds, (shipfile, trainfile) in CORPUS.items():
        bench = BENCH[ds]
        cA = build_counts(shipfile, include_target=True)
        cB = build_counts(shipfile, include_target=False)
        cC = build_counts(trainfile, include_target=False) if trainfile else None
        eA, eB = Est(cA), Est(cB)
        eC = Est(cC) if cC else None
        for m in MODELS:
            for s in SEEDS:
                d = selector_dir(ds, m, s)
                if not d: continue
                poolf = d / f"{bench}_candidate_pool.jsonl"
                if not poolf.exists(): continue
                pool = [json.loads(l) for l in poolf.read_text().splitlines() if l.strip()]
                chA = choices(pool, eA)
                # reproduction sanity vs cached tfl file
                tflf = d / f"{bench}_tfl.jsonl"
                if tflf.exists():
                    cached = {json.loads(l)["id"]: json.loads(l).get("selected_candidate_id")
                              for l in tflf.read_text().splitlines() if l.strip()}
                    for i, cid in cached.items():
                        if i in chA and cid:
                            repro[1] += 1
                            repro[0] += (chA[i][0] == cid)
                for name, est in (("B input-only", eB), ("C disjoint-split", eC), ("D wordfreq", wf)):
                    if est is None: continue
                    ch = choices(pool, est)
                    for i in chA:
                        agg[name][2] += 1
                        agg[name][0] += (ch[i][0] != chA[i][0])
                        agg[name][1] += (ch[i][1] != chA[i][1])
    print(f"reproduction (A vs cached TFL choice): {repro[0]}/{repro[1]} = {100*repro[0]/max(repro[1],1):.2f}%")
    for name, (t, sfe, n) in agg.items():
        print(f"variant {name:14s}: TFL choice changed {t}/{n} ({100*t/n:.2f}%) | Safe-TFL changed {sfe}/{n} ({100*sfe/n:.2f}%)")

main()
