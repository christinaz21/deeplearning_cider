#!/usr/bin/env bash
# Sweep context length with per-frame latents (one VAE latent per frame, cached; only the new
# frame is decoded). Compare against the clip-VAE ablation from ablate_condition_frames_val.sh.
#
# Usage (same env as export_lora_s1s2_val_test_sliding.sh):
#   CONDITION_FRAME_LIST="1 2 4 8" bash finetune/ablate_per_frame_latents_val.sh
# Per-frame results go to RESULT_ROOT/ctx<N>/val, with log.txt for timing.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${DATA_ROOT:?Set DATA_ROOT}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR}"

CONDITION_FRAME_LIST="${CONDITION_FRAME_LIST:-1 2 4 8}"
RESULT_ROOT="${RESULT_ROOT:-$REPO_ROOT/results/s2-lora-x8-depth-motion-nn-s1s2-pfl}"
CLIP_ROOT="${CLIP_ROOT:-$REPO_ROOT/results/s2-lora-x8-depth-motion-nn-s1s2-ctx}"
GT_DIR="${GT_DIR:-$DATA_ROOT/videos/HQ}"
SCORE_METRICS="${SCORE_METRICS:-1}"

summary_args=()
for frames in $CONDITION_FRAME_LIST; do
  out="$RESULT_ROOT/ctx${frames}"
  mkdir -p "$out"
  echo "==== per-frame latents, condition frames: $frames -> $out ===="
  SPLITS=val CONDITION_FRAMES="$frames" PER_FRAME_LATENTS=1 SKIP_EXISTING=1 OUTPUT_DIR="$out" \
    bash finetune/export_lora_s1s2_val_test_sliding.sh 2>&1 | tee -a "$out/log.txt"
  if [[ "$SCORE_METRICS" == "1" && -d "$GT_DIR" ]]; then
    python -u eval_metrics.py --gt "$GT_DIR" --pred "$out/val" --out "$out/val" --metrics psnr,ssim,lpips,dists --stream
  fi
  summary_args+=("pfl-ctx${frames}=$out/val")
done

for frames in $CONDITION_FRAME_LIST; do
  [[ -d "$CLIP_ROOT/ctx${frames}/val" ]] && summary_args+=("clip-ctx${frames}=$CLIP_ROOT/ctx${frames}/val")
done
[[ -d "$CLIP_ROOT/ctx8/val" ]] && summary_args+=("clip-ctx8=$CLIP_ROOT/ctx8/val")
echo
python tools/summarize_metrics.py "${summary_args[@]}"
