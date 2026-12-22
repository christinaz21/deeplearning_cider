#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Turn 60p clips into 120p, then run the existing 120p→480p LoRA.
#
# The 60p→120p step is a 2× bilinear resize (106×60 → 212×120). That is the
# size the 120p model was trained on. There is no learned 2× checkpoint yet.
#
# Example:
#   bash finetune/cascade_60p_then_120p.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_480p_grid_x8}"
SPLIT="${SPLIT:-val}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/pretrained_models/DOVE}"
X4_CHECKPOINT="${X4_CHECKPOINT:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora-nodepth/checkpoint-200}"
MID_DIR="${MID_DIR:-$REPO_ROOT/results/cascade-60-to-120/${SPLIT}}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/results/cascade-60-to-480/${SPLIT}}"
MANIFEST="${MANIFEST:-$DATA_ROOT/splits/${SPLIT}_lq.txt}"



[[ -f "$MANIFEST" ]] || { echo "Missing manifest: $MANIFEST" >&2; exit 2; }
[[ -d "$X4_CHECKPOINT" ]] || { echo "Missing 120p checkpoint: $X4_CHECKPOINT" >&2; exit 2; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is required" >&2; exit 2; }

mkdir -p "$MID_DIR" "$OUTPUT_DIR"

echo "=== 60p → 120p bilinear ==="
while IFS= read -r relative_path || [[ -n "$relative_path" ]]; do
  [[ -z "$relative_path" || "$relative_path" == \#* ]] && continue
  source_path="$DATA_ROOT/$relative_path"
  [[ -f "$source_path" ]] || { echo "Missing 60p video: $source_path" >&2; exit 2; }
  name="$(basename "$source_path")"
  dest="$MID_DIR/$name"
  if [[ -f "$dest" ]]; then
    echo "exists $dest"
    continue
  fi
  echo "$name"
  ffmpeg -y -i "$source_path" -an -vf scale=212:120:flags=bilinear -c:v ffv1 "$dest"
done < "$MANIFEST"

echo "=== 120p → 480p with the existing ×4 model ==="
INPUT_DIR="$MID_DIR" \
OUTPUT_DIR="$OUTPUT_DIR" \
MODEL_PATH="$MODEL_PATH" \
CHECKPOINT_DIR="$X4_CHECKPOINT" \
UPSCALE=4 \
OUTPUT_SUFFIX="" \
PRESERVE_EXTENSION=1 \
SAVE_FORMAT=yuv420p \
CRF=10 \
bash finetune/export_lora_sliding_dir.sh

echo "480p videos: $OUTPUT_DIR"
