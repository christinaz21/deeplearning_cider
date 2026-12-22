#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Train a low-resolution velocity branch with no depth, matching the local
# low-resolution depth ablation: conv encoder, one token per 4x4 block,
# 3x3 neighborhood, and a clip token. Then generate val and test with the
# causal sliding window (8 context frames, 1 new frame).
# Generation starts only after training exits successfully.
#
# Usage:
#   bash finetune/train_motion_lr_then_generate.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_480p_grid}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/pretrained_models/DOVE}"
NODEPTH_S2_CKPT="${NODEPTH_S2_CKPT:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-nodepth/checkpoint-200}"
S2_OUTPUT_DIR="${S2_OUTPUT_DIR:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-motion-local}"
S2_TRAIN_STEPS="${S2_TRAIN_STEPS:-800}"
MOTION_DROPOUT="${MOTION_DROPOUT:-0}"
MOTION_CROSS_SCALE_INIT="${MOTION_CROSS_SCALE_INIT:-2.0}"
DEPTH_CROSS_HIDDEN="${DEPTH_CROSS_HIDDEN:-32}"
DEPTH_CROSS_WINDOW="${DEPTH_CROSS_WINDOW:-1}"
DEPTH_CROSS_SUBPATCH="${DEPTH_CROSS_SUBPATCH:-1}"
CONDITION_FRAMES="${CONDITION_FRAMES:-8}"
PREDICT_FRAMES="${PREDICT_FRAMES:-1}"
CONDITION_SOURCE="${CONDITION_SOURCE:-lowres}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results/s2-lora-motion-local-valtest}"

[[ -f "$NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" ]] || {
  echo "Nodepth LoRA not found: $NODEPTH_S2_CKPT/pytorch_lora_weights.safetensors" >&2
  exit 2
}
for split in train val; do
  [[ -f "$DATA_ROOT/splits/${split}_motion.txt" ]] || {
    echo "Missing $DATA_ROOT/splits/${split}_motion.txt" >&2
    echo "Prepare velocity buffers without --depth-only, then rerun this script." >&2
    exit 2
  }
done
[[ -d "$DATA_ROOT/conditions/motion" ]] || {
  echo "Missing $DATA_ROOT/conditions/motion" >&2
  exit 2
}

if [[ -z "${MOTION_SCALE:-}" ]]; then
  MOTION_SCALE="$(python - "$DATA_ROOT/conditioning_stats.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Missing {path}")
scale = json.loads(path.read_text()).get("motion_scale_abs_p99_5")
if not scale:
    raise SystemExit(f"{path} has no motion_scale_abs_p99_5. Re-prepare without --depth-only.")
print(scale)
PY
)"
fi

# Do not use expandable_segments here. On this GPU it makes the stage-2 VAE
# refuse a ~40MB conv-cache clone while tens of GB are still free, and the
# OOM text then reports a wrapped 2^64 "GiB in use" figure. The parent
# launcher only fills this in when it is unset, so set it before that call.
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

echo "Motion-only Stage 2 from: $NODEPTH_S2_CKPT"
echo "Output: $S2_OUTPUT_DIR  (steps=$S2_TRAIN_STEPS, window=$DEPTH_CROSS_WINDOW, subpatch=$DEPTH_CROSS_SUBPATCH, scale_init=$MOTION_CROSS_SCALE_INIT, motion_scale=$MOTION_SCALE)"

export VIDEO_COLUMN="$DATA_ROOT/splits/train_hq_motion.txt"
export LQ_VIDEO_COLUMN="$DATA_ROOT/splits/train_lq_motion.txt"
DATA_ROOT="$DATA_ROOT" \
MODEL_PATH="$MODEL_PATH" \
RGBD=0 \
DEPTH_RESIDUAL=0 \
DEPTH_CROSS_ATTN=0 \
MOTION=1 \
MOTION_SCALE="$MOTION_SCALE" \
MOTION_DROPOUT="$MOTION_DROPOUT" \
MOTION_CROSS_SCALE_INIT="$MOTION_CROSS_SCALE_INIT" \
DEPTH_CROSS_HIDDEN="$DEPTH_CROSS_HIDDEN" \
DEPTH_CROSS_WINDOW="$DEPTH_CROSS_WINDOW" \
DEPTH_CROSS_SUBPATCH="$DEPTH_CROSS_SUBPATCH" \
RUN_STAGE1=0 \
S1_CHECKPOINT="$NODEPTH_S2_CKPT" \
S2_OUTPUT_DIR="$S2_OUTPUT_DIR" \
S2_TRAIN_STEPS="$S2_TRAIN_STEPS" \
bash finetune/train_paired_dove_s1_s2.sh

CHECKPOINT_DIR="$S2_OUTPUT_DIR/checkpoint-$S2_TRAIN_STEPS"
[[ -f "$CHECKPOINT_DIR/motion_cross_attn.pt" ]] || {
  echo "Training did not write $CHECKPOINT_DIR/motion_cross_attn.pt" >&2
  exit 1
}

echo "Training finished. Autoregressive generation from $CHECKPOINT_DIR"
echo "  condition_frames=$CONDITION_FRAMES predict_frames=$PREDICT_FRAMES condition_source=$CONDITION_SOURCE"

DATA_ROOT="$DATA_ROOT" \
MODEL_PATH="$MODEL_PATH" \
CHECKPOINT_DIR="$CHECKPOINT_DIR" \
OUTPUT_DIR="$RESULTS_DIR" \
RGBD=0 \
DEPTH_RESIDUAL=0 \
DEPTH_CROSS_ATTN=0 \
MOTION=1 \
MOTION_DIR="$DATA_ROOT/conditions/motion" \
MOTION_SCALE="$MOTION_SCALE" \
MOTION_CROSS_ATTN_PATH="$CHECKPOINT_DIR" \
MOTION_CROSS_SCALE_INIT="$MOTION_CROSS_SCALE_INIT" \
DEPTH_CROSS_HIDDEN="$DEPTH_CROSS_HIDDEN" \
DEPTH_CROSS_WINDOW="$DEPTH_CROSS_WINDOW" \
DEPTH_CROSS_SUBPATCH="$DEPTH_CROSS_SUBPATCH" \
CONDITION_FRAMES="$CONDITION_FRAMES" \
PREDICT_FRAMES="$PREDICT_FRAMES" \
CONDITION_SOURCE="$CONDITION_SOURCE" \
bash finetune/export_lora_s1s2_val_test_sliding.sh

echo "Done."
echo "  Checkpoint: $CHECKPOINT_DIR"
echo "  Videos:     $RESULTS_DIR/{val,test}"
