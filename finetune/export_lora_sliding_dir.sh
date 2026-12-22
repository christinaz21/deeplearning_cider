#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Run one trained DOVE LoRA over every supported video in INPUT_DIR.
#
# Example:
#   INPUT_DIR=$(pwd -P)/inputs \
#   OUTPUT_DIR=$(pwd -P)/outputs/s2 \
#   MODEL_PATH=$(pwd -P)/pretrained_models/DOVE \
#   CHECKPOINT_DIR=$(pwd -P)/checkpoints/Cyberpunk-DOVE-s2-lora/checkpoint-10500 \
#   bash finetune/export_lora_sliding_dir.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_DIR="${INPUT_DIR:?Set INPUT_DIR to the directory containing videos}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for generated videos}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the base DOVE model directory}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the trained LoRA checkpoint directory}"

CONDITION_FRAMES="${CONDITION_FRAMES:-8}"
PREDICT_FRAMES="${PREDICT_FRAMES:-1}"
CONDITION_SOURCE="${CONDITION_SOURCE:-lowres}"
FPS="${FPS:-0}"
UPSCALE="${UPSCALE:-4}"
DTYPE="${DTYPE:-bfloat16}"
TILE_HEIGHT="${TILE_HEIGHT:-0}"
TILE_WIDTH="${TILE_WIDTH:-0}"
OVERLAP_HEIGHT="${OVERLAP_HEIGHT:-32}"
OVERLAP_WIDTH="${OVERLAP_WIDTH:-32}"
SAVE_FORMAT="${SAVE_FORMAT:-yuv420p}"
CRF="${CRF:-10}"
PRESET="${PRESET:-veryfast}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"
KEEP_AUDIO="${KEEP_AUDIO:-0}"
RECURSIVE="${RECURSIVE:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
OUTPUT_SUFFIX="${OUTPUT_SUFFIX:-_dove_lora_sliding}"
PRESERVE_EXTENSION="${PRESERVE_EXTENSION:-1}"

for required_dir in "$INPUT_DIR" "$MODEL_PATH" "$CHECKPOINT_DIR"; do
  [[ -d "$required_dir" ]] || { echo "Required directory does not exist: $required_dir" >&2; exit 2; }
done
[[ -f "$CHECKPOINT_DIR/pytorch_lora_weights.safetensors" ]] || {
  echo "Trained LoRA weights not found: $CHECKPOINT_DIR/pytorch_lora_weights.safetensors" >&2
  exit 2
}

args=(
  --input-dir "$INPUT_DIR"
  --output-dir "$OUTPUT_DIR"
  --model-path "$MODEL_PATH"
  --lora-path "$CHECKPOINT_DIR"
  --condition-frames "$CONDITION_FRAMES"
  --predict-frames "$PREDICT_FRAMES"
  --condition-source "$CONDITION_SOURCE"
  --fps "$FPS"
  --upscale "$UPSCALE"
  --dtype "$DTYPE"
  --tile-height "$TILE_HEIGHT"
  --tile-width "$TILE_WIDTH"
  --overlap-height "$OVERLAP_HEIGHT"
  --overlap-width "$OVERLAP_WIDTH"
  --save-format "$SAVE_FORMAT"
  --crf "$CRF"
  --preset "$PRESET"
  --output-suffix "$OUTPUT_SUFFIX"
)

add_flag() {
  local value="$1" flag="$2"
  case "$value" in
    0) ;;
    1) args+=("$flag") ;;
    *) echo "$flag must be configured as 0 or 1, got: $value" >&2; exit 2 ;;
  esac
}

add_flag "$CPU_OFFLOAD" --cpu-offload
add_flag "$KEEP_AUDIO" --keep-audio
add_flag "$RECURSIVE" --recursive
add_flag "$SKIP_EXISTING" --skip-existing
add_flag "$PRESERVE_EXTENSION" --preserve-extension

mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"
echo "Input directory: $INPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "LoRA checkpoint: $CHECKPOINT_DIR"
python -u slurm/dove_sliding_window.py "${args[@]}"
