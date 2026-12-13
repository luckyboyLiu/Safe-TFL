#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY

MODEL_TAG="$1"
MODEL_NAME="$2"
BASE_URL="$3"
SEED="${4:-42}"
TS="${5:-$(date +%Y%m%d_%H%M%S)}"

cd "$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p runs
MANIFEST="runs/${MODEL_TAG}_safe_tfl_ablation_suite_seed${SEED}_${TS}.manifest.txt"

{
  echo "timestamp=$TS"
  echo "model_tag=$MODEL_TAG"
  echo "model_name=$MODEL_NAME"
  echo "base_url=$BASE_URL"
  echo "seed=$SEED"
  echo "study=safe_tfl_component_ablation"
  echo "note=safe_tfl_no_original (rewrite-rejection ablation) already covered by main multiseed runs"
} | tee "$MANIFEST"

wait_model() {
  for i in $(seq 1 60); do
    if curl -sS --max-time 5 "${BASE_URL%/}/models" >/dev/null 2>&1; then
      return 0
    fi
    echo "waiting_model ${MODEL_TAG} try=${i}"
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
  shift 6
  local methods=("$@")
  local out="runs/ablation_${dataset}_safe_tfl_${MODEL_TAG}_seed${SEED}_${TS}"

  wait_model
  echo "== ${dataset}: safe_tfl component ablation -> ${out} =="
  local answer_args=()
  if [ "$answer_only" = "yes" ]; then
    answer_args=(--answer-only)
  fi

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/run_selector_study.py \
    --data "$data" \
    --out-dir "$out" \
    --methods "${methods[@]}" \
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

  echo "${dataset}_ablation=$out" | tee -a "$MANIFEST"
}

# math: only the numeric filter applies (protected list is empty for math tasks)
run_dataset \
  "svamp_sample200" \
  "data/processed/svamp/test.jsonl" \
  "data/processed/svamp/test.jsonl" \
  200 512 yes \
  original safe_tfl safe_tfl_abl_no_numeric

# commonsense: numeric + named-entity protection
run_dataset \
  "strategyqa_train_sample200" \
  "data/processed/strategyqa/train.jsonl" \
  "data/processed/strategyqa/train.jsonl" \
  200 256 no \
  original safe_tfl safe_tfl_abl_no_numeric safe_tfl_abl_no_protected

# tool calling: numeric + tool-schema protection
for split in simple multiple parallel; do
  run_dataset \
    "bfcl_${split}_sample100" \
    "data/processed/bfcl/${split}.jsonl" \
    "data/processed/bfcl" \
    100 512 no \
    original safe_tfl safe_tfl_abl_no_numeric safe_tfl_abl_no_protected
done

echo "ablation suite done for ${MODEL_TAG}"
