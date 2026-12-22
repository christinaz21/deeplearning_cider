#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Stage-2 depth cross-attn on raw 848x480 depth. Each video patch attends to
# 16 keys, and each key is a projection of its own 4x4 depth pixels. There is
# no convolution and no pooling, so a pixel is never mixed into a neighboring cell.
#
# Usage:
#   bash finetune/train_depthcross_hr_raw_from_nodepth.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_480p_grid}"
MODEL_PATH="${MODEL_PATH:-$(pwd -P)/pretrained_models/DOVE}"
NODEPTH_S2_CKPT="${NODEPTH_S2_CKPT:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-nodepth/checkpoint-200}"
S2_OUTPUT_DIR="${S2_OUTPUT_DIR:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-depthcross-hr-raw}"
S2_TRAIN_STEPS="${S2_TRAIN_STEPS:-800}"

DEPTH_SCALE="${DEPTH_SCALE:-0.052764892578125}"
DEPTH_DROPOUT="${DEPTH_DROPOUT:-0}"
DEPTH_CROSS_HIDDEN="${DEPTH_CROSS_HIDDEN:-32}"
DEPTH_CROSS_SCALE_INIT="${DEPTH_CROSS_SCALE_INIT:-2.0}"
DEPTH_CROSS_WINDOW="${DEPTH_CROSS_WINDOW:-0}"
DEPTH_CROSS_SUBPATCH="${DEPTH_CROSS_SUBPATCH:-4}"
DEPTH_CROSS_RAW="${DEPTH_CROSS_RAW:-true}"

[[ -f "$NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" ]] || {
  echo "Nodepth LoRA not found: $NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" >&2
  exit 2
}
[[ -f "$DATA_ROOT/splits/train_depth_hr.txt" ]] || {
  echo "Missing $DATA_ROOT/splits/train_depth_hr.txt. Export HR depth before training." >&2
  exit 2
}

echo "Raw HR depthcross from: $NODEPTH_S2_CKPT"
echo "Output: $S2_OUTPUT_DIR  (S2 steps=$S2_TRAIN_STEPS, subpatch=$DEPTH_CROSS_SUBPATCH, raw=$DEPTH_CROSS_RAW)"

DATA_ROOT="$DATA_ROOT" \
MODEL_PATH="$MODEL_PATH" \
RGBD=0 \
DEPTH_RESIDUAL=0 \
DEPTH_CROSS_ATTN=1 \
DEPTH_SCALE="$DEPTH_SCALE" \
DEPTH_DROPOUT="$DEPTH_DROPOUT" \
DEPTH_CROSS_HIDDEN="$DEPTH_CROSS_HIDDEN" \
DEPTH_CROSS_SCALE_INIT="$DEPTH_CROSS_SCALE_INIT" \
DEPTH_CROSS_WINDOW="$DEPTH_CROSS_WINDOW" \
DEPTH_CROSS_SUBPATCH="$DEPTH_CROSS_SUBPATCH" \
DEPTH_CROSS_RAW="$DEPTH_CROSS_RAW" \
DEPTH_AT_HR=true \
DEPTH_SPLIT_NAME=depth_hr \
RUN_STAGE1=0 \
S1_CHECKPOINT="$NODEPTH_S2_CKPT" \
S2_OUTPUT_DIR="$S2_OUTPUT_DIR" \
S2_TRAIN_STEPS="$S2_TRAIN_STEPS" \
bash finetune/train_paired_dove_s1_s2.sh

echo
echo "Done. Eval with the same raw 4x4 setting and the HR depth directory:"
echo "  CHECKPOINT_DIR=$S2_OUTPUT_DIR/checkpoint-$S2_TRAIN_STEPS"
echo "  OUTPUT_DIR=$REPO_ROOT/results/s2-lora-depthcross-hr-raw-valtest"
echo "  RGBD=0 DEPTH_RESIDUAL=0 DEPTH_CROSS_ATTN=1 DEPTH_CROSS_ATTN_PATH=\$CHECKPOINT_DIR \\"
echo "  DEPTH_DIR=$DATA_ROOT/conditions/depth_hr \\"
echo "  DEPTH_CROSS_WINDOW=0 DEPTH_CROSS_SUBPATCH=4 DEPTH_CROSS_RAW=true DEPTH_SCALE=$DEPTH_SCALE \\"
echo "  bash finetune/export_lora_s1s2_val_test_sliding.sh"
