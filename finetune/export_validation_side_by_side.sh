#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Export labeled LR | SR | GT comparison videos from local DOVE validation data.
#
# The W&B media directory contains hash-only filenames.  The trainer writes
# the same assets with stable sample names under validation_res/Step-N, which
# makes this script reliable across all saved checkpoints.
#
# Examples:
#   DATA_ROOT=$(pwd -P)/data/Cyberpunk-DOVE \
#   VALIDATION_ROOT=$(pwd -P)/data/checkpoint/Cyberpunk-DOVE/validation_res \
#   bash finetune/export_validation_side_by_side.sh
#
# Or recover the already-created three-panel comparison videos directly from
# a local W&B run (their filenames are hashed):
#   WANDB_RUN_DIR=finetune/wandb/run-20260823_212800-usgt870z \
#   bash finetune/export_validation_side_by_side.sh

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/Cyberpunk-DOVE}"
VALIDATION_ROOT="${VALIDATION_ROOT:-$(pwd -P)/data/checkpoint/Cyberpunk-DOVE/validation_res}"
WANDB_RUN_DIR="${WANDB_RUN_DIR:-}"
FPS="${FPS:-30}"
FONT_FILE="${FONT_FILE:-/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf}"

for command in ffmpeg ffprobe find; do
  command -v "$command" >/dev/null || {
    echo "Required command not found: $command" >&2
    exit 1
  }
done

if [[ -n "$WANDB_RUN_DIR" ]]; then
  [[ -d "$WANDB_RUN_DIR/files/media/videos" ]] || {
    echo "W&B media directory does not exist: $WANDB_RUN_DIR/files/media/videos" >&2
    exit 1
  }
  OUTPUT_ROOT="${OUTPUT_ROOT:-$WANDB_RUN_DIR/files/media/side_by_side}"
  declare -A comparison_counts
  shopt -s nullglob

  for video in "$WANDB_RUN_DIR"/files/media/videos/videos_*.mp4; do
    name="$(basename "$video")"
    step="${name#videos_}"
    step="${step%%_*}"
    [[ "$step" =~ ^[0-9]+$ ]] || continue

    dimensions="$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
      -of csv=p=0:s=x "$video")"
    width="${dimensions%x*}"
    height="${dimensions#*x}"
    # W&B stores LR and SR as normal 16:9 files. The trainer's comparison
    # artifact is LR | SR | GT and is approximately 3x as wide as it is tall.
    if (( width < height * 3 )); then
      continue
    fi

    count="${comparison_counts[$step]:-0}"
    count=$((count + 1))
    comparison_counts["$step"]="$count"
    output_dir="$OUTPUT_ROOT/Step-$step"
    mkdir -p "$output_dir"
    output_video="$output_dir/wandb-$(printf '%03d' "$count")_lr_sr_gt.mp4"

    if [[ -f "$output_video" ]]; then
      echo "Keeping existing $output_video"
      continue
    fi

    echo "Exporting W&B comparison $video -> $output_video"
    ffmpeg -hide_banner -loglevel warning -y -i "$video" -map 0:v:0 -an \
      -c:v copy -movflags +faststart "$output_video"
  done

  echo "Completed W&B export. Comparison videos are in $OUTPUT_ROOT"
  exit 0
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-$VALIDATION_ROOT/side_by_side}"
[[ -d "$DATA_ROOT" ]] || { echo "DATA_ROOT does not exist: $DATA_ROOT" >&2; exit 1; }
[[ -d "$VALIDATION_ROOT" ]] || { echo "VALIDATION_ROOT does not exist: $VALIDATION_ROOT" >&2; exit 1; }
[[ -f "$FONT_FILE" ]] || { echo "Font not found: $FONT_FILE" >&2; exit 1; }

# Build a basename -> HQ-video lookup from the exact validation reference list.
declare -A reference_videos
while IFS= read -r relative_path || [[ -n "$relative_path" ]]; do
  [[ -z "$relative_path" ]] && continue
  reference_videos["$(basename "$relative_path")"]="$DATA_ROOT/$relative_path"
done < "$DATA_ROOT/splits/val_hq.txt"

shopt -s nullglob
for step_dir in "$VALIDATION_ROOT"/Step-*; do
  [[ -d "$step_dir" ]] || continue
  step_name="$(basename "$step_dir")"
  output_dir="$OUTPUT_ROOT/$step_name"
  mkdir -p "$output_dir"

  generated_files=("$step_dir"/validation/*-artifact_0-*.mp4)
  if [[ ${#generated_files[@]} -eq 0 ]]; then
    echo "Skipping $step_name: no generated validation videos."
    continue
  fi

  for generated in "${generated_files[@]}"; do
    filename="$(basename "$generated")"
    stem="${filename#*-artifact_0-}"
    stem="${stem%%--*}"
    input_matches=("$step_dir"/origin/*-video-"$stem"--*.mp4)
    input_video="${input_matches[0]:-}"
    reference_video="${reference_videos[$stem.mp4]:-}"
    output_video="$output_dir/${stem}_lr_sr_gt.mp4"

    if [[ -z "$input_video" || ! -f "$input_video" ]]; then
      echo "Skipping $step_name/$stem: LR input video not found." >&2
      continue
    fi
    if [[ -z "$reference_video" || ! -f "$reference_video" ]]; then
      echo "Skipping $step_name/$stem: GT reference video not found." >&2
      continue
    fi
    if [[ -f "$output_video" ]]; then
      echo "Keeping existing $output_video"
      continue
    fi

    echo "Creating $output_video"
    ffmpeg -hide_banner -loglevel warning -y \
      -i "$input_video" -i "$generated" -i "$reference_video" \
      -filter_complex "\
        [0:v]scale=856:480:force_original_aspect_ratio=decrease,pad=856:480:(ow-iw)/2:(oh-ih)/2,setsar=1,drawtext=fontfile=${FONT_FILE}:text=LR:fontcolor=white:fontsize=28:x=16:y=16:box=1:boxcolor=black@0.6:boxborderw=8[lr]; \
        [1:v]scale=856:480:force_original_aspect_ratio=decrease,pad=856:480:(ow-iw)/2:(oh-ih)/2,setsar=1,drawtext=fontfile=${FONT_FILE}:text=SR:fontcolor=white:fontsize=28:x=16:y=16:box=1:boxcolor=black@0.6:boxborderw=8[sr]; \
        [2:v]scale=856:480:force_original_aspect_ratio=decrease,pad=856:480:(ow-iw)/2:(oh-ih)/2,setsar=1,drawtext=fontfile=${FONT_FILE}:text=GT:fontcolor=white:fontsize=28:x=16:y=16:box=1:boxcolor=black@0.6:boxborderw=8[gt]; \
        [lr][sr][gt]hstack=inputs=3,format=yuv420p[video]" \
      -map "[video]" -an -r "$FPS" -shortest \
      -c:v libx264 -crf 18 -preset medium -movflags +faststart \
      "$output_video"
  done
done

echo "Completed. Comparison videos are in $OUTPUT_ROOT"
