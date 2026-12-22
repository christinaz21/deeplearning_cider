#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Train the raw 4x4 high-resolution depth model, then generate val and test.
# Generation starts only after training exits successfully.
#
# Usage:
#   bash finetune/train_depthcross_hr_raw_then_generate.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_480p_grid}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/pretrained_models/DOVE}"
S2_OUTPUT_DIR="${S2_OUTPUT_DIR:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-depthcross-hr-raw}"
S2_TRAIN_STEPS="${S2_TRAIN_STEPS:-800}"
DEPTH_SCALE="${DEPTH_SCALE:-0.052764892578125}"

bash finetune/train_depthcross_hr_raw_from_nodepth.sh

CHECKPOINT_DIR="$S2_OUTPUT_DIR/checkpoint-$S2_TRAIN_STEPS"
OUTPUT_DIR="$REPO_ROOT/results/s2-lora-depthcross-hr-raw-valtest"

echo "Training finished. Generating val and test from $CHECKPOINT_DIR"

DATA_ROOT="$DATA_ROOT" \
MODEL_PATH="$MODEL_PATH" \
CHECKPOINT_DIR="$CHECKPOINT_DIR" \
OUTPUT_DIR="$OUTPUT_DIR" \
RGBD=0 \
DEPTH_RESIDUAL=0 \
DEPTH_CROSS_ATTN=1 \
DEPTH_CROSS_ATTN_PATH="$CHECKPOINT_DIR" \
DEPTH_DIR="$DATA_ROOT/conditions/depth_hr" \
DEPTH_CROSS_WINDOW=0 \
DEPTH_CROSS_SUBPATCH=4 \
DEPTH_CROSS_RAW=true \
DEPTH_SCALE="$DEPTH_SCALE" \
bash finetune/export_lora_s1s2_val_test_sliding.sh
