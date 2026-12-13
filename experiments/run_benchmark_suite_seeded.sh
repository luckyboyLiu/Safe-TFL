#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY

MODEL_TAG="$1"
MODEL_NAME="$2"
BASE_URL="$3"
SEED="$4"
TS="${5:-$(date +%Y%m%d_%H%M%S)}"

cd "$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p runs
MANIFEST="runs/${MODEL_TAG}_generated_safe_benchmark_suite_seed${SEED}_${TS}.manifest.txt"
METHODS=(
  original
  random_paraphrase
  tfl
  anti_tfl
  safe_tfl
  safe_tfl_no_original
  maia_fast
  anti_maia_fast
  safe_maia_fast
  safe_maia_fast_no_original
)

{
  echo "timestamp=$TS"
  echo "model_tag=$MODEL_TAG"
  echo "model_name=$MODEL_NAME"
  echo "base_url=$BASE_URL"
  echo "seed=$SEED"
  echo "methods=${METHODS[*]}"
  echo "candidate_count=6"
  echo "canonical_iters=1"
  echo "perturbations=0"
} | tee "$MANIFEST"

wait_model() {
  for i in $(seq 1 60); do
    if curl -sS --max-time 5 "${BASE_URL%/}/models" >/dev/null 2>&1; then
      return 0
    fi
    echo "waiting_model ${MODEL_TAG} seed=${SEED} try=${i}"
    sleep 10
  done
  echo "model_not_ready ${MODEL_TAG} ${BASE_URL}" >&2
  return 1
}

run_dataset() {
  local dataset="$1"
  local data="$2"
  local corpus="$3"
  local sample="$4"
  local max_tokens="$5"
  local answer_only="$6"
  local out="runs/selector_${dataset}_generated_safe_${MODEL_TAG}_seed${SEED}_${TS}"

  wait_model
  echo "== ${dataset}: generated-candidate Safe selector seed=${SEED} -> ${out} =="
  local answer_args=()
  if [ "$answer_only" = "yes" ]; then
    answer_args=(--answer-only)
  fi

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/run_selector_study.py \
    --data "$data" \
    --out-dir "$out" \
    --methods "${METHODS[@]}" \
    --provider vllm \
    --model "$MODEL_NAME" \
    --base-url "$BASE_URL" \
    --sample "$sample" \
    --seed "$SEED" \
    --candidate-count 6 \
    --candidate-max-tokens 768 \
    --candidate-temperature 0.7 \
    --frequency-corpus "$corpus" \
    --canonical-iters 1 \
    --canonical-max-tokens 96 \
    --perturbations 0 \
    --max-solve-tokens "$max_tokens" \
    "${answer_args[@]}"

  echo "${dataset}_selector=$out" | tee -a "$MANIFEST"
}

run_dataset \
  "svamp_sample200" \
  "data/processed/svamp/test.jsonl" \
  "data/processed/svamp/test.jsonl" \
  200 \
  512 \
  yes

run_dataset \
  "strategyqa_train_sample200" \
  "data/processed/strategyqa/train.jsonl" \
  "data/processed/strategyqa/train.jsonl" \
  200 \
  256 \
  no

run_dataset \
  "bfcl_simple_sample100" \
  "data/processed/bfcl/simple.jsonl" \
  "data/processed/bfcl" \
  100 \
  512 \
  no

run_dataset \
  "bfcl_multiple_sample100" \
  "data/processed/bfcl/multiple.jsonl" \
  "data/processed/bfcl" \
  100 \
  512 \
  no

run_dataset \
  "bfcl_parallel_sample100" \
  "data/processed/bfcl/parallel.jsonl" \
  "data/processed/bfcl" \
  100 \
  512 \
  no

echo "== done ${MODEL_TAG} generated Safe benchmark suite seed=${SEED} =="
