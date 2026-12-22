#!/usr/bin/env bash
# Sweep how many previous frames the causal window conditions on.
#
# Stage 2 of this checkpoint was trained on 2-frame clips. The default export
# uses 8 previous frames plus the new frame. This runs the same checkpoint on
# the val split at several shorter histories so the drop-off is visible.
#
# The DOVE VAE only accepts lengths of the form 8k+1. Shorter windows repeat
# the newest frame out to 9:
#   0 previous -> 1 real frame, no repeat
#   1 previous -> 2 real frames, 7 repeats of the new frame
#   2 previous -> 3 real frames, 6 repeats
#   4 previous -> 5 real frames, 4 repeats
#   8 previous -> 9 real frames, no repeat (the export already running)
#
# Usage (same env as export_lora_s1s2_val_test_sliding.sh):
#   CONDITION_FRAME_LIST="0 1 2 4" bash finetune/ablate_condition_frames_val.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${DATA_ROOT:?Set DATA_ROOT}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR}"

CONDITION_FRAME_LIST="${CONDITION_FRAME_LIST:-0 1 2 4}"
RESULT_ROOT="${RESULT_ROOT:-$REPO_ROOT/results/s2-lora-x8-depth-motion-nn-s1s2-ctx}"
CTX8_VAL="${CTX8_VAL:-$REPO_ROOT/results/s2-lora-x8-depth-motion-nn-s1s2-valtest/val}"
GT_DIR="${GT_DIR:-$DATA_ROOT/videos/HQ}"
SCORE_METRICS="${SCORE_METRICS:-1}"

echo "Context lengths: $CONDITION_FRAME_LIST"
echo "Result root: $RESULT_ROOT"
echo "8-frame reference (not regenerated): $CTX8_VAL"

if [[ -d "$CTX8_VAL" ]]; then
  mkdir -p "$RESULT_ROOT/ctx8/val"
  for video in "$CTX8_VAL"/*; do
    [[ -f "$video" ]] || continue
    link="$RESULT_ROOT/ctx8/val/$(basename "$video")"
    [[ -e "$link" ]] || ln -s "$video" "$link"
  done
fi

for frames in $CONDITION_FRAME_LIST; do
  out="$RESULT_ROOT/ctx${frames}"
  echo "==== condition frames: $frames -> $out ===="
  SPLITS=val \
  CONDITION_FRAMES="$frames" \
  SKIP_EXISTING=1 \
  OUTPUT_DIR="$out" \
  bash finetune/export_lora_s1s2_val_test_sliding.sh

  if [[ "$SCORE_METRICS" == "1" && -d "$GT_DIR" ]]; then
    python -u eval_metrics.py \
      --gt "$GT_DIR" \
      --pred "$out/val" \
      --out "$out/val" \
      --metrics psnr,ssim,lpips,dists
  fi
done

echo "Context-length ablation finished: $RESULT_ROOT"
