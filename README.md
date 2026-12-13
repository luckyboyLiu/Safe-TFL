# The Boundary of Familiarity: Semantic Compression Limits Frequency-Based Input Optimization for Large Language Models

Haoyue Liu, Yu Huo, Kun Zeng, Xiaoyu Ma, Xiaoying Tang

Accepted at AAAI-27.

**Extended version (main paper + technical appendix):** [Safe-TFL_full.pdf](Safe-TFL_full.pdf)

arXiv: coming soon.

## Code

This repository contains the experiment code (Safe-TFL). No datasets, model weights, or run outputs are
bundled. Models are served through an OpenAI-compatible endpoint; we used
vLLM.

## Layout

    src/maia/       candidate generation, safety scoring, frequency
                    estimation, selection methods, answer evaluation
    scripts/        data preparation and the two main experiment entry points
    experiments/    shell drivers for the seeded benchmark suite and the
                    component ablation, plus the FLORES-200 study
    analysis/       failure-cause annotation, length control, significance
                    tests, and figure/table generation

## Setup

Python 3.10 or newer.

    pip install -e .
    pip install -r requirements.txt

## Data

    python scripts/download_benchmarks.py --root data

downloads and preprocesses GSM8K, SVAMP, StrategyQA, CommonsenseQA, BFCL and
FLORES-200 into data/processed. The official TFPD pairs are rebuilt from the
released TFPD files:

    python scripts/build_tfpd_from_frequencylaw.py \
        --frequencylaw-dir data/frequencylaw_release \
        --processed-root data/processed --out-dir data/tfpd_frequencylaw

## Experiments

Official TFPD pairs (Table 1; GSM8K and CSQA columns of Table 2):

    PYTHONPATH=src python scripts/run_tfpd_eval.py --help

Self-generated pools, all ten selectors, one seed per invocation (Table 2;
multi-seed appendix tables). The driver runs SVAMP, StrategyQA and the three
BFCL splits in sequence:

    bash experiments/run_benchmark_suite_seeded.sh <model_tag> <model_name> <base_url> <seed>

Component ablation, seed 42 (Figure 6, Table 8):

    bash experiments/run_ablation_suite.sh <model_tag> <model_name> <base_url>

FLORES-200 into 100 languages (Tables 3, 4, 7; Figures 4, 5):

    python experiments/run_flores_mt_safe_study.py --help

Seeds are passed explicitly to the drivers; the paper uses 42, 43 and 44, and
the FLORES language sample uses seed 45. All selection rules for one run share
the same candidate pool, so method differences reflect the choice of
candidate only.

## Analysis

All analysis scripts read the run directories produced above (under runs/).

    python analysis/annotate_failure_causes.py         # Figure 2
    python analysis/analyze_length_confound.py         # Table 5
    python analysis/summarize_ablation_pooled.py       # pooled McNemar counts
    python analysis/bootstrap_paired_significance_report.py
    python analysis/freq_invariance_check.py           # frequency-proxy checks
    python analysis/gen_paper_assets.py                # figures and tables

gen_paper_assets.py writes figures and tables into assets/.
