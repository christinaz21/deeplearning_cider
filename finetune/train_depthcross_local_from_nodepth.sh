#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Local depth cross-attn, warm-started from the trained RGB (nodepth) LoRA.
# Skips Stage 1. Stage 2 loads the nodepth LoRA and trains a fresh depth module.
# Each video patch attends to its own depth token and the 8 spatial neighbors.
# A clip-level depth token is added afterwards with its own scale.
#
# Usage:
#   bash finetune/train_depthcross_local_from_nodepth.sh
#
# Optional overrides:
#   S2_TRAIN_STEPS=800 bash finetune/train_depthcross_local_from_nodepth.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_480p_grid}"
MODEL_PATH="${MODEL_PATH:-$(pwd -P)/pretrained_models/DOVE}"
NODEPTH_S2_CKPT="${NODEPTH_S2_CKPT:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-nodepth/checkpoint-200}"
S2_OUTPUT_DIR="${S2_OUTPUT_DIR:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-depthcross-local}"
S2_TRAIN_STEPS="${S2_TRAIN_STEPS:-800}"

DEPTH_SCALE="${DEPTH_SCALE:-0.052764892578125}"
DEPTH_DROPOUT="${DEPTH_DROPOUT:-0}"
DEPTH_CROSS_HIDDEN="${DEPTH_CROSS_HIDDEN:-32}"
DEPTH_CROSS_SCALE_INIT="${DEPTH_CROSS_SCALE_INIT:-2.0}"
DEPTH_CROSS_WINDOW="${DEPTH_CROSS_WINDOW:-1}"

[[ -f "$NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" ]] || {
  echo "Nodepth LoRA not found: $NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" >&2
  exit 2
}

echo "Local depthcross from: $NODEPTH_S2_CKPT"
echo "Output: $S2_OUTPUT_DIR  (S2 steps=$S2_TRAIN_STEPS, window=$DEPTH_CROSS_WINDOW, scale_init=$DEPTH_CROSS_SCALE_INIT)"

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
RUN_STAGE1=0 \
S1_CHECKPOINT="$NODEPTH_S2_CKPT" \
S2_OUTPUT_DIR="$S2_OUTPUT_DIR" \
S2_TRAIN_STEPS="$S2_TRAIN_STEPS" \
bash finetune/train_paired_dove_s1_s2.sh

echo
echo "Done. Eval with:"
echo "  CHECKPOINT_DIR=$S2_OUTPUT_DIR/checkpoint-$S2_TRAIN_STEPS"
echo "  OUTPUT_DIR=$REPO_ROOT/results/s2-lora-depthcross-local-valtest"
echo "  RGBD=0 DEPTH_RESIDUAL=0 DEPTH_CROSS_ATTN=1 DEPTH_CROSS_ATTN_PATH=\$CHECKPOINT_DIR \\"
echo "  DEPTH_CROSS_WINDOW=$DEPTH_CROSS_WINDOW DEPTH_SCALE=$DEPTH_SCALE \\"
echo "  bash finetune/export_lora_s1s2_val_test_sliding.sh"
