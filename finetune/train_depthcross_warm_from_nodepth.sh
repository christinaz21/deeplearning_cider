#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Warm-start depth cross-attn from the trained RGB (nodepth) LoRA.
# Skips Stage 1: Stage 2 loads nodepth LoRA weights and trains a fresh
# depth-cross module with a stronger signal (64 tokens, scale_init=2).
#
# Usage:
#   bash finetune/train_depthcross_warm_from_nodepth.sh
#
# Optional overrides:
#   S2_TRAIN_STEPS=800 DEPTH_CROSS_TOKENS=128 bash finetune/train_depthcross_warm_from_nodepth.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_480p_grid}"
MODEL_PATH="${MODEL_PATH:-$(pwd -P)/pretrained_models/DOVE}"
NODEPTH_S2_CKPT="${NODEPTH_S2_CKPT:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-nodepth/checkpoint-200}"
S2_OUTPUT_DIR="${S2_OUTPUT_DIR:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-depthcross-warm}"
S2_TRAIN_STEPS="${S2_TRAIN_STEPS:-800}"

DEPTH_SCALE="${DEPTH_SCALE:-0.052764892578125}"
DEPTH_DROPOUT="${DEPTH_DROPOUT:-0}"
DEPTH_CROSS_TOKENS="${DEPTH_CROSS_TOKENS:-64}"
DEPTH_CROSS_HIDDEN="${DEPTH_CROSS_HIDDEN:-32}"
DEPTH_CROSS_SCALE_INIT="${DEPTH_CROSS_SCALE_INIT:-2.0}"

[[ -f "$NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" ]] || {
  echo "Nodepth LoRA not found: $NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" >&2
  exit 2
}

echo "Warm-start depthcross from: $NODEPTH_S2_CKPT"
echo "Output: $S2_OUTPUT_DIR  (S2 steps=$S2_TRAIN_STEPS, tokens=$DEPTH_CROSS_TOKENS, scale_init=$DEPTH_CROSS_SCALE_INIT)"

DATA_ROOT="$DATA_ROOT" \
MODEL_PATH="$MODEL_PATH" \
RGBD=0 \
DEPTH_RESIDUAL=0 \
DEPTH_CROSS_ATTN=1 \
DEPTH_SCALE="$DEPTH_SCALE" \
DEPTH_DROPOUT="$DEPTH_DROPOUT" \
DEPTH_CROSS_TOKENS="$DEPTH_CROSS_TOKENS" \
DEPTH_CROSS_HIDDEN="$DEPTH_CROSS_HIDDEN" \
DEPTH_CROSS_SCALE_INIT="$DEPTH_CROSS_SCALE_INIT" \
RUN_STAGE1=0 \
S1_CHECKPOINT="$NODEPTH_S2_CKPT" \
S2_OUTPUT_DIR="$S2_OUTPUT_DIR" \
S2_TRAIN_STEPS="$S2_TRAIN_STEPS" \
bash finetune/train_paired_dove_s1_s2.sh

echo
echo "Done. Eval with:"
echo "  CHECKPOINT_DIR=$S2_OUTPUT_DIR/checkpoint-$S2_TRAIN_STEPS"
echo "  OUTPUT_DIR=$REPO_ROOT/results/s2-lora-depthcross-warm-valtest"
echo "  RGBD=0 DEPTH_RESIDUAL=0 DEPTH_CROSS_ATTN=1 DEPTH_CROSS_ATTN_PATH=\$CHECKPOINT_DIR \\"
echo "  DEPTH_CROSS_TOKENS=$DEPTH_CROSS_TOKENS DEPTH_SCALE=$DEPTH_SCALE \\"
echo "  bash finetune/export_lora_s1s2_val_test_sliding.sh"
