#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
set -euo pipefail

# Evaluate only the held-out pairs listed in DATA_ROOT/splits/test_{lq,hq}.txt.
# Example:
#   DATA_ROOT=$(pwd -P)/data/Cyberpunk-DOVE \
#   MODEL_PATH=$(pwd -P)/pretrained_models/DOVE \
#   CHECKPOINT_DIR=$(pwd -P)/data/checkpoint/Cyberpunk-DOVE/checkpoint-500 \
#   OUTPUT_DIR=$(pwd -P)/data/results/Cyberpunk-DOVE/test \
#   bash finetune/evaluate_paired_dove_test.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the prepared paired dataset root}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the base DOVE model directory}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to a LoRA checkpoint directory}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for generated videos and metrics}"

LQ_MANIFEST="$DATA_ROOT/splits/test_lq.txt"
HQ_MANIFEST="$DATA_ROOT/splits/test_hq.txt"
HQ_DIR="$DATA_ROOT/videos/HQ"

for path in "$LQ_MANIFEST" "$HQ_MANIFEST" "$HQ_DIR" "$CHECKPOINT_DIR/pytorch_lora_weights.safetensors"; do
  if [[ ! -e "$path" ]]; then
    echo "Required path does not exist: $path" >&2
    exit 1
  fi
done

STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/dove-test-lq.XXXXXX")"
cleanup() {
  rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

count=0
while IFS= read -r relative_path || [[ -n "$relative_path" ]]; do
  [[ -z "$relative_path" ]] && continue
  source_path="$DATA_ROOT/$relative_path"
  if [[ ! -f "$source_path" ]]; then
    echo "Test LQ video listed in manifest does not exist: $source_path" >&2
    exit 1
  fi
  ln -s "$source_path" "$STAGING_DIR/$(basename "$source_path")"
  ((count += 1))
done < "$LQ_MANIFEST"

if (( count == 0 )); then
  echo "No test videos found in $LQ_MANIFEST" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

python inference_script.py \
  --input_dir "$STAGING_DIR" \
  --model_path "$MODEL_PATH" \
  --lora_path "$CHECKPOINT_DIR" \
  --output_path "$OUTPUT_DIR" \
  --fps 30 \
  --is_vae_st \
  --save_format yuv420p

python eval_metrics.py \
  --gt "$HQ_DIR" \
  --pred "$OUTPUT_DIR" \
  --metrics psnr,ssim,lpips,dists,clipiqa \
  --out "$OUTPUT_DIR"
