#!/usr/bin/env bash
# Run causal sliding-window export, then full-clip (bidirectional) export,
# using the same checkpoint / dataset settings for both.
#
# Example (no-depth LoRA):
#   DATA_ROOT=/path/to/dove_conditioned_480p_grid \
#   MODEL_PATH=/path/to/pretrained_models/DOVE \
#   CHECKPOINT_DIR=/path/to/checkpoint-200 \
#   OUTPUT_ROOT=/path/to/results/s2-lora-nodepth \
#   RGBD=0 \
#   bash finetune/export_lora_s1s2_sliding_then_full.sh
#
# RGBD example: set RGBD=1 and DEPTH_SCALE=...

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the prepared paired dataset root}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the base DOVE model directory}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the trained LoRA checkpoint directory}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT; sliding/full outputs go under this directory}"

RGBD="${RGBD:-0}"
DEPTH_RESIDUAL="${DEPTH_RESIDUAL:-0}"
DEPTH_SCALE="${DEPTH_SCALE:-0.05}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"

# Causal sliding defaults (8 LQ context frames + 1 new frame).
SLIDING_CONDITION_FRAMES="${SLIDING_CONDITION_FRAMES:-8}"
SLIDING_PREDICT_FRAMES="${SLIDING_PREDICT_FRAMES:-1}"
SLIDING_CONDITION_SOURCE="${SLIDING_CONDITION_SOURCE:-lowres}"
SLIDING_OUTPUT_DIR="${SLIDING_OUTPUT_DIR:-$OUTPUT_ROOT/sliding}"

# Full-clip / bidirectional defaults (no temporal context, one giant window).
FULL_CONDITION_FRAMES="${FULL_CONDITION_FRAMES:-0}"
FULL_PREDICT_FRAMES="${FULL_PREDICT_FRAMES:-9999}"
FULL_CONDITION_SOURCE="${FULL_CONDITION_SOURCE:-lowres}"
FULL_OUTPUT_DIR="${FULL_OUTPUT_DIR:-$OUTPUT_ROOT/full}"

EXPORT_SCRIPT="$REPO_ROOT/finetune/export_lora_s1s2_val_test_sliding.sh"
if [[ "$RGBD" == "1" ]]; then
  EXPORT_SCRIPT="$REPO_ROOT/finetune/export_lora_s1s2_rgbd_val_test_sliding.sh"
fi

ulimit -n 65536 2>/dev/null || true
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

run_one() {
  local label="$1"
  local output_dir="$2"
  local condition_frames="$3"
  local predict_frames="$4"
  local condition_source="$5"

  echo "============================================================"
  echo "Starting $label export"
  echo "  Checkpoint: $CHECKPOINT_DIR"
  echo "  Output:     $output_dir"
  echo "  condition_frames=$condition_frames predict_frames=$predict_frames condition_source=$condition_source"
  echo "  RGBD=$RGBD DEPTH_RESIDUAL=$DEPTH_RESIDUAL"
  echo "============================================================"

  env \
    DATA_ROOT="$DATA_ROOT" \
    MODEL_PATH="$MODEL_PATH" \
    CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    OUTPUT_DIR="$output_dir" \
    RGBD="$RGBD" \
    DEPTH_RESIDUAL="$DEPTH_RESIDUAL" \
    DEPTH_SCALE="$DEPTH_SCALE" \
    CPU_OFFLOAD="$CPU_OFFLOAD" \
    SKIP_EXISTING="$SKIP_EXISTING" \
    CONDITION_FRAMES="$condition_frames" \
    PREDICT_FRAMES="$predict_frames" \
    CONDITION_SOURCE="$condition_source" \
    bash "$EXPORT_SCRIPT"

  echo "Finished $label export -> $output_dir"
}

run_one "sliding" "$SLIDING_OUTPUT_DIR" \
  "$SLIDING_CONDITION_FRAMES" "$SLIDING_PREDICT_FRAMES" "$SLIDING_CONDITION_SOURCE"

run_one "full" "$FULL_OUTPUT_DIR" \
  "$FULL_CONDITION_FRAMES" "$FULL_PREDICT_FRAMES" "$FULL_CONDITION_SOURCE"

echo "Queue completed."
echo "  Sliding: $SLIDING_OUTPUT_DIR/{val,test}"
echo "  Full:    $FULL_OUTPUT_DIR/{val,test}"
