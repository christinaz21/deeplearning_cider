#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Run the unmodified, pretrained DOVE model on every validation LQ video in a
# prepared paired dataset. This script intentionally does not accept LoRA or
# checkpoint inputs.
#
# Example:
#   DATA_ROOT=$(pwd -P)/datasets/Cyberpunk-DOVE \
#   MODEL_PATH=$(pwd -P)/pretrained_models/DOVE \
#   OUTPUT_DIR=$(pwd -P)/results/Cyberpunk-DOVE/original-dove-validation \
#   bash finetune/evaluate_original_dove_validation.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the prepared paired dataset root}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the original pretrained DOVE model directory}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for generated validation videos}"
VALIDATION_MANIFEST="${VALIDATION_MANIFEST:-$DATA_ROOT/splits/val_lq.txt}"
VALIDATION_HQ_MANIFEST="${VALIDATION_HQ_MANIFEST:-$DATA_ROOT/splits/val_hq.txt}"
# Keep model output separate from any metrics/GT files placed under OUTPUT_DIR.
GENERATED_DIR="${GENERATED_DIR:-$OUTPUT_DIR/generated}"

FPS="${FPS:-30}"
UPSCALE="${UPSCALE:-4}"
DTYPE="${DTYPE:-bfloat16}"
SAVE_FORMAT="${SAVE_FORMAT:-yuv420p}"
CHUNK_LEN="${CHUNK_LEN:-0}"
OVERLAP_T="${OVERLAP_T:-8}"
TILE_HEIGHT="${TILE_HEIGHT:-0}"
TILE_WIDTH="${TILE_WIDTH:-0}"
OVERLAP_HEIGHT="${OVERLAP_HEIGHT:-32}"
OVERLAP_WIDTH="${OVERLAP_WIDTH:-32}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"

for required_dir in "$DATA_ROOT" "$MODEL_PATH"; do
  [[ -d "$required_dir" ]] || {
    echo "Required directory does not exist: $required_dir" >&2
    exit 2
  }
done
for manifest in "$VALIDATION_MANIFEST" "$VALIDATION_HQ_MANIFEST"; do
  [[ -f "$manifest" ]] || {
    echo "Validation manifest does not exist: $manifest" >&2
    exit 2
  }
done
command -v ffprobe >/dev/null || {
  echo "ffprobe is required to verify LQ/HQ validation pairs" >&2
  exit 2
}

STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/dove-original-validation.XXXXXX")"
cleanup() {
  rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

mapfile -t lq_paths < <(awk 'NF && $1 !~ /^#/ { print }' "$VALIDATION_MANIFEST")
mapfile -t hq_paths < <(awk 'NF && $1 !~ /^#/ { print }' "$VALIDATION_HQ_MANIFEST")
if (( ${#lq_paths[@]} == 0 )); then
  echo "No validation videos found in $VALIDATION_MANIFEST" >&2
  exit 2
fi
if (( ${#lq_paths[@]} != ${#hq_paths[@]} )); then
  echo "LQ/HQ validation manifest length mismatch: ${#lq_paths[@]} != ${#hq_paths[@]}" >&2
  exit 2
fi

declare -A staged_names
for index in "${!lq_paths[@]}"; do
  relative_path="${lq_paths[$index]}"
  source_path="$DATA_ROOT/$relative_path"
  hq_path="$DATA_ROOT/${hq_paths[$index]}"
  [[ -f "$source_path" ]] || {
    echo "Validation LQ video listed in manifest does not exist: $source_path" >&2
    exit 2
  }
  [[ -f "$hq_path" ]] || {
    echo "Validation HQ video listed in manifest does not exist: $hq_path" >&2
    exit 2
  }
  if [[ "$(readlink -f "$source_path")" == "$(readlink -f "$hq_path")" ]]; then
    echo "Refusing to run: validation LQ and HQ resolve to the same file: $source_path" >&2
    exit 2
  fi
  lq_size="$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=x "$source_path")"
  hq_size="$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=x "$hq_path")"
  IFS=x read -r lq_width lq_height <<< "$lq_size"
  IFS=x read -r hq_width hq_height <<< "$hq_size"
  if [[ "$hq_width" != "$((lq_width * UPSCALE))" || "$hq_height" != "$((lq_height * UPSCALE))" ]]; then
    echo "Refusing to run non-x${UPSCALE} pair: LQ $source_path ($lq_size), HQ $hq_path ($hq_size)" >&2
    exit 2
  fi

  filename="$(basename "$source_path")"
  if [[ -n "${staged_names[$filename]:-}" ]]; then
    echo "Duplicate validation filename cannot be staged safely: $filename" >&2
    echo "  First: ${staged_names[$filename]}" >&2
    echo "  Again: $source_path" >&2
    exit 2
  fi
  staged_names["$filename"]="$source_path"
  ln -s "$source_path" "$STAGING_DIR/$filename"
done
count="${#lq_paths[@]}"

mkdir -p "$GENERATED_DIR"
cd "$REPO_ROOT"

inference_args=(
  --input_dir "$STAGING_DIR"
  --model_path "$MODEL_PATH"
  --output_path "$GENERATED_DIR"
  --fps "$FPS"
  --upscale "$UPSCALE"
  --dtype "$DTYPE"
  --is_vae_st
  --save_format "$SAVE_FORMAT"
)

if [[ "$CPU_OFFLOAD" == "1" ]]; then
  inference_args+=(--is_cpu_offload)
elif [[ "$CPU_OFFLOAD" != "0" ]]; then
  echo "CPU_OFFLOAD must be 0 or 1, got: $CPU_OFFLOAD" >&2
  exit 2
fi

if (( CHUNK_LEN > 0 )); then
  inference_args+=(--chunk_len "$CHUNK_LEN" --overlap_t "$OVERLAP_T")
fi

if (( TILE_HEIGHT > 0 && TILE_WIDTH > 0 )); then
  inference_args+=(
    --tile_size_hw "$TILE_HEIGHT" "$TILE_WIDTH"
    --overlap_hw "$OVERLAP_HEIGHT" "$OVERLAP_WIDTH"
  )
fi

echo "Running original pretrained DOVE on $count validation video(s)."
echo "Validation manifest: $VALIDATION_MANIFEST"
echo "Validation HQ manifest: $VALIDATION_HQ_MANIFEST"
echo "Model: $MODEL_PATH"
echo "Generated-video directory: $GENERATED_DIR"
python -u inference_script.py "${inference_args[@]}"
