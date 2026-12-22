#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Generate val/test exports with a trained S1/S2 LoRA using causal sliding-window DOVE.
# Outputs are separated by split and retain each source video's basename.
#
# Example:
#   DATA_ROOT=$(pwd -P)/datasets/Cyberpunk-DOVE \
#   MODEL_PATH=$(pwd -P)/pretrained_models/DOVE \
#   CHECKPOINT_DIR=$(pwd -P)/checkpoints/Cyberpunk-DOVE-s2-lora/checkpoint-10500 \
#   OUTPUT_DIR=$(pwd -P)/results/Cyberpunk-DOVE/s1s2-sliding \
#   bash finetune/export_lora_s1s2_val_test_sliding.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the prepared paired dataset root}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the base DOVE model directory}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to the trained S1/S2 LoRA checkpoint directory}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for generated validation and test videos}"

# Sliding-window configuration. Tile dimensions are in the upscaled output space.
CONDITION_FRAMES="${CONDITION_FRAMES:-8}"
PREDICT_FRAMES="${PREDICT_FRAMES:-1}"
# STRIDE advances the sliding window by this many new frames. PREDICT_FRAMES
# remains a backwards-compatible fallback when STRIDE is not supplied.
STRIDE="${STRIDE:-$PREDICT_FRAMES}"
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
SKIP_EXISTING="${SKIP_EXISTING:-0}"
# Space-separated subset of "val test". Defaults to both.
SPLITS="${SPLITS:-val test}"
RGBD="${RGBD:-0}"
DEPTH_RESIDUAL="${DEPTH_RESIDUAL:-0}"
DEPTH_CROSS_ATTN="${DEPTH_CROSS_ATTN:-0}"
DEPTH_SCALE="${DEPTH_SCALE:-0.05}"
DEPTH_RESIDUAL_PATH="${DEPTH_RESIDUAL_PATH:-$CHECKPOINT_DIR}"
DEPTH_RESIDUAL_HIDDEN="${DEPTH_RESIDUAL_HIDDEN:-32}"
DEPTH_CROSS_ATTN_PATH="${DEPTH_CROSS_ATTN_PATH:-$CHECKPOINT_DIR}"
DEPTH_CROSS_TOKENS="${DEPTH_CROSS_TOKENS:-32}"
DEPTH_CROSS_HIDDEN="${DEPTH_CROSS_HIDDEN:-32}"
DEPTH_CROSS_WINDOW="${DEPTH_CROSS_WINDOW:-0}"
DEPTH_CROSS_SUBPATCH="${DEPTH_CROSS_SUBPATCH:-1}"
DEPTH_CROSS_RAW="${DEPTH_CROSS_RAW:-false}"
DEPTH_DIR="${DEPTH_DIR:-$DATA_ROOT/conditions/depth}"
MOTION="${MOTION:-0}"
MOTION_DIR="${MOTION_DIR:-$DATA_ROOT/conditions/motion}"
MOTION_SCALE="${MOTION_SCALE:-0.05}"
MOTION_CROSS_ATTN_PATH="${MOTION_CROSS_ATTN_PATH:-$CHECKPOINT_DIR}"
MOTION_CROSS_SCALE_INIT="${MOTION_CROSS_SCALE_INIT:-1.0}"
MOTION_AT_HR="${MOTION_AT_HR:-false}"
# Model trained with CAUSAL_ATTENTION=true. Needs CONDITION_FRAMES=8m+1 and STRIDE a multiple of 8.
CAUSAL_ATTENTION="${CAUSAL_ATTENTION:-false}"
# KV_CACHE=1 (needs CAUSAL_ATTENTION=true, STRIDE=1): frame-by-frame streaming with a K/V cache.
# CACHE_TOKENS = finished 8-frame tokens kept as context (0 = all).
KV_CACHE="${KV_CACHE:-0}"
# FRAME_STREAM=1 (needs CAUSAL_ATTENTION=true PER_FRAME_LATENTS=1 STRIDE=1): per-frame model, one forward per frame with a K/V cache;
# CONDITION_FRAMES = frames cached, STREAM_RADIUS = same-position window radius over cached frames (-1 = dense).
FRAME_STREAM="${FRAME_STREAM:-0}"
STREAM_RADIUS="${STREAM_RADIUS:--1}"
STREAM_RESET_EVERY="${STREAM_RESET_EVERY:-0}"  # diagnostic: empty the cache every N frames
CACHE_TOKENS="${CACHE_TOKENS:-2}"
# 1: one VAE latent per frame (cached context, only the new frame decoded), like Stage 2 training.
PER_FRAME_LATENTS="${PER_FRAME_LATENTS:-0}"
# 1: history cross-attention ablation, run with an empty history.
MASK_HISTORY="${MASK_HISTORY:-0}"
# Checkpoints trained with --ctx_kv_frames N (needs PER_FRAME_LATENTS=1, CONDITION_FRAMES=0); MASK_CTX_KV=1 drops the history.
CTX_KV_FRAMES="${CTX_KV_FRAMES:-0}"
MASK_CTX_KV="${MASK_CTX_KV:-0}"
# 1: checkpoint trained with --ctx_kv_chain true (K/V cached from each frame's own generation pass; one pass per frame).
CTX_KV_CHAIN="${CTX_KV_CHAIN:-0}"
# Average-pool the cached history K/V P x P (1 = off).
CTX_KV_POOL="${CTX_KV_POOL:-1}"
# Checkpoints trained with --warp_frames N (needs PER_FRAME_LATENTS=1, CONDITION_FRAMES=0, MOTION=1); MASK_WARP=1 zeroes the warped channels.
WARP_FRAMES="${WARP_FRAMES:-0}"
MASK_WARP="${MASK_WARP:-0}"
# Checkpoints trained with --mem_compress_frames N (same needs as WARP_FRAMES); MEM_COMPRESS_USE=1 hides the frames older than t-1.
MEM_COMPRESS_FRAMES="${MEM_COMPRESS_FRAMES:-0}"
MEM_COMPRESS_USE="${MEM_COMPRESS_USE:-0}"
# Path to lr_latent_proj.pt: replaces upscale + VAE encode of new frames (needs PER_FRAME_LATENTS=1).
LR_LATENT_PROJ="${LR_LATENT_PROJ:-}"
# Optional per-channel posterior-std tensor: adds noise to the projected latent (mimics VAE .sample()).
LR_LATENT_NOISE="${LR_LATENT_NOISE:-}"
# Only the first N frames of each video (0 = all).
MAX_FRAMES="${MAX_FRAMES:-0}"
# 1: torch.compile the VAE / the DiT glue (inference speedups, same output within bf16 noise).
COMPILE_VAE="${COMPILE_VAE:-0}"
TAE_DECODER="${TAE_DECODER:-}"  # FRAME_STREAM only: fine-tuned taecvx state dict (or "stock") as the frame decoder; needs TAE_DIR (taehv.py + taecvx.pth)
TAE_DIR="${TAE_DIR:-}"
COMPILE_TRANSFORMER="${COMPILE_TRANSFORMER:-0}"

for required_dir in "$DATA_ROOT" "$MODEL_PATH" "$CHECKPOINT_DIR"; do
  [[ -d "$required_dir" ]] || {
    echo "Required directory does not exist: $required_dir" >&2
    exit 2
  }
done
[[ -f "$CHECKPOINT_DIR/pytorch_lora_weights.safetensors" || -f "$CHECKPOINT_DIR/transformer_sft.pt" ]] || {
  echo "Trained LoRA weights not found: $CHECKPOINT_DIR/pytorch_lora_weights.safetensors" >&2
  exit 2
}
read -r -a SPLIT_LIST <<< "$SPLITS"
if (( ${#SPLIT_LIST[@]} == 0 )); then
  echo "SPLITS is empty" >&2
  exit 2
fi
for split in "${SPLIT_LIST[@]}"; do
  if [[ "$split" != "val" && "$split" != "test" ]]; then
    echo "SPLITS entries must be val or test, got: $split" >&2
    exit 2
  fi
  manifest="$DATA_ROOT/splits/${split}_lq.txt"
  [[ -f "$manifest" ]] || {
    echo "Required ${split} LQ manifest does not exist: $manifest" >&2
    exit 2
  }
  if [[ "$RGBD" == "1" || "$DEPTH_RESIDUAL" == "1" || "$DEPTH_CROSS_ATTN" == "1" ]]; then
    depth_manifest="$DATA_ROOT/splits/${split}_${DEPTH_SPLIT_NAME:-depth}.txt"
    if [[ ! -f "$depth_manifest" && -f "$DATA_ROOT/splits/${split}_depth_with_motion.txt" ]]; then
      depth_manifest="$DATA_ROOT/splits/${split}_depth_with_motion.txt"
    fi
    [[ -f "$depth_manifest" ]] || {
      echo "Required ${split} depth manifest does not exist: $depth_manifest" >&2
      exit 2
    }
  fi
done
if [[ "$RGBD" == "1" || "$DEPTH_RESIDUAL" == "1" || "$DEPTH_CROSS_ATTN" == "1" ]]; then
  [[ -d "$DEPTH_DIR" ]] || {
    echo "Depth export requires $DEPTH_DIR" >&2
    exit 2
  }
fi
depth_mode_count=0
[[ "$RGBD" == "1" ]] && depth_mode_count=$((depth_mode_count + 1))
[[ "$DEPTH_RESIDUAL" == "1" ]] && depth_mode_count=$((depth_mode_count + 1))
[[ "$DEPTH_CROSS_ATTN" == "1" ]] && depth_mode_count=$((depth_mode_count + 1))
if (( depth_mode_count > 1 )); then
  echo "Set only one of RGBD=1, DEPTH_RESIDUAL=1, or DEPTH_CROSS_ATTN=1" >&2
  exit 2
fi
if [[ "$DEPTH_RESIDUAL" == "1" ]]; then
  residual_file="$DEPTH_RESIDUAL_PATH"
  [[ -d "$residual_file" ]] && residual_file="$residual_file/depth_residual.pt"
  [[ -f "$residual_file" ]] || {
    echo "DEPTH_RESIDUAL=1 requires depth_residual.pt at $DEPTH_RESIDUAL_PATH" >&2
    exit 2
  }
fi
if [[ "$DEPTH_CROSS_ATTN" == "1" ]]; then
  cross_file="$DEPTH_CROSS_ATTN_PATH"
  [[ -d "$cross_file" ]] && cross_file="$cross_file/depth_cross_attn.pt"
  [[ -f "$cross_file" ]] || {
    echo "DEPTH_CROSS_ATTN=1 requires depth_cross_attn.pt at $DEPTH_CROSS_ATTN_PATH" >&2
    exit 2
  }
fi

STAGING_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/dove-s1s2-val-test.XXXXXX")"
cleanup() {
  rm -rf "$STAGING_ROOT"
}
trap cleanup EXIT

stage_split() {
  local split="$1"
  local manifest="$DATA_ROOT/splits/${split}_lq.txt"
  local input_dir="$STAGING_ROOT/$split"
  local relative_path source_path filename count
  declare -A staged_names=()
  count=0
  mkdir -p "$input_dir"

  while IFS= read -r relative_path || [[ -n "$relative_path" ]]; do
    [[ -z "$relative_path" || "$relative_path" == \#* ]] && continue
    source_path="$DATA_ROOT/$relative_path"
    [[ -f "$source_path" ]] || {
      echo "${split} LQ video listed in manifest does not exist: $source_path" >&2
      return 2
    }
    filename="$(basename "$source_path")"
    if [[ -n "${staged_names[$filename]:-}" ]]; then
      echo "Duplicate ${split} filename cannot be staged safely: $filename" >&2
      echo "  First: ${staged_names[$filename]}" >&2
      echo "  Again: $source_path" >&2
      return 2
    fi
    if [[ -n "${VIDEO_NAMES:-}" && " $VIDEO_NAMES " != *" ${filename%.*} "* ]]; then continue; fi  # space-separated stems
    if [[ -n "${VIDEO_LIMIT:-}" ]] && (( count >= VIDEO_LIMIT )); then break; fi
    staged_names["$filename"]="$source_path"
    ln -s "$source_path" "$input_dir/$filename"
    count=$((count + 1))
  done < "$manifest"

  if (( count == 0 )); then
    echo "No ${split} videos found in $manifest" >&2
    return 2
  fi
  echo "$count"
}

run_split() {
  local split="$1"
  local count
  count="$(stage_split "$split")"
  echo "Running S1/S2 LoRA on $count ${split} video(s)."

  local args=(
    --input-dir "$STAGING_ROOT/$split"
    --output-dir "$OUTPUT_DIR/$split"
    --model-path "$MODEL_PATH"
    --lora-path "$CHECKPOINT_DIR"
    --condition-frames "$CONDITION_FRAMES"
    --predict-frames "$STRIDE"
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
    --output-suffix ""
    --preserve-extension
  )
  if [[ "$RGBD" == "1" ]]; then
    args+=(--depth-dir "$DEPTH_DIR" --depth-scale "$DEPTH_SCALE" --depth-mode rgbd)
  elif [[ "$DEPTH_RESIDUAL" == "1" ]]; then
    args+=(
      --depth-dir "$DEPTH_DIR"
      --depth-scale "$DEPTH_SCALE"
      --depth-mode residual
      --depth-residual-path "$DEPTH_RESIDUAL_PATH"
      --depth-residual-hidden "$DEPTH_RESIDUAL_HIDDEN"
    )
  elif [[ "$DEPTH_CROSS_ATTN" == "1" ]]; then
    args+=(
      --depth-dir "$DEPTH_DIR"
      --depth-scale "$DEPTH_SCALE"
      --depth-mode cross_attn
      --depth-cross-attn-path "$DEPTH_CROSS_ATTN_PATH"
      --depth-cross-tokens "$DEPTH_CROSS_TOKENS"
      --depth-cross-hidden "$DEPTH_CROSS_HIDDEN"
      --depth-cross-window "$DEPTH_CROSS_WINDOW" \
      --depth-cross-subpatch "$DEPTH_CROSS_SUBPATCH"
    )
    if [[ "$DEPTH_CROSS_RAW" == "1" || "$DEPTH_CROSS_RAW" == "true" ]]; then
      args+=(--depth-cross-raw)
    fi
  elif [[ "$RGBD" != "0" ]]; then
    echo "RGBD must be 0 or 1, got: $RGBD" >&2
    return 2
  fi

  if [[ "$MOTION" == "1" ]]; then
    [[ -d "$MOTION_DIR" ]] || { echo "MOTION=1 requires MOTION_DIR: $MOTION_DIR" >&2; return 2; }
    local motion_file="$MOTION_CROSS_ATTN_PATH"
    [[ -d "$motion_file" ]] && motion_file="$motion_file/motion_cross_attn.pt"
    [[ -f "$motion_file" ]] || { echo "MOTION=1 requires motion_cross_attn.pt at $MOTION_CROSS_ATTN_PATH" >&2; return 2; }
    args+=(
      --motion-dir "$MOTION_DIR"
      --motion-scale "$MOTION_SCALE"
      --motion-cross-attn-path "$MOTION_CROSS_ATTN_PATH"
      --motion-cross-scale-init "$MOTION_CROSS_SCALE_INIT"
      --depth-cross-hidden "$DEPTH_CROSS_HIDDEN"
      --depth-cross-window "$DEPTH_CROSS_WINDOW"
      --depth-cross-subpatch "$DEPTH_CROSS_SUBPATCH"
    )
    if [[ "$MOTION_AT_HR" == "1" || "$MOTION_AT_HR" == "true" ]]; then
      args+=(--motion-at-hr)
    fi
  elif [[ "$MOTION" != "0" ]]; then
    echo "MOTION must be 0 or 1, got: $MOTION" >&2
    return 2
  fi

  case "$CAUSAL_ATTENTION" in
    false|0) ;;
    true|1) args+=(--causal-attention) ;;
    *) echo "CAUSAL_ATTENTION must be true or false, got: $CAUSAL_ATTENTION" >&2; return 2 ;;
  esac
  [[ "$FRAME_STREAM" == "1" ]] && args+=(--frame-stream --stream-radius "$STREAM_RADIUS" --stream-reset-every "$STREAM_RESET_EVERY")
  case "$KV_CACHE" in
    0) ;;
    1) args+=(--kv-cache --cache-tokens "$CACHE_TOKENS") ;;
    *) echo "KV_CACHE must be 0 or 1, got: $KV_CACHE" >&2; return 2 ;;
  esac
  case "$PER_FRAME_LATENTS" in
    0) ;;
    1) args+=(--per-frame-latents) ;;
    *) echo "PER_FRAME_LATENTS must be 0 or 1, got: $PER_FRAME_LATENTS" >&2; return 2 ;;
  esac
  [[ "$MASK_HISTORY" == "1" ]] && args+=(--mask-history)
  [[ "$CTX_KV_FRAMES" != "0" ]] && args+=(--ctx-kv-frames "$CTX_KV_FRAMES")
  [[ "$MASK_CTX_KV" == "1" ]] && args+=(--mask-ctx-kv)
  [[ "$CTX_KV_CHAIN" == "1" ]] && args+=(--ctx-kv-chain)
  [[ "$CTX_KV_POOL" != "1" ]] && args+=(--ctx-kv-pool "$CTX_KV_POOL")
  [[ "$WARP_FRAMES" != "0" ]] && args+=(--warp-frames "$WARP_FRAMES")
  [[ "$MASK_WARP" == "1" ]] && args+=(--mask-warp)
  [[ "$MEM_COMPRESS_FRAMES" != "0" ]] && args+=(--mem-compress-frames "$MEM_COMPRESS_FRAMES")
  [[ "$MEM_COMPRESS_USE" != "0" ]] && args+=(--mem-compress-use "$MEM_COMPRESS_USE")
  [[ -n "${STUDENT_CONFIG:-}" ]] && args+=(--student-config "$STUDENT_CONFIG")
  [[ "${DROP_DEPTH_COND:-0}" == "1" ]] && args+=(--drop-depth-cond)
  [[ "${DROP_MOTION_COND:-0}" == "1" ]] && args+=(--drop-motion-cond)
  [[ -n "$LR_LATENT_PROJ" ]] && args+=(--lr-latent-proj "$LR_LATENT_PROJ")
  [[ -n "${COND_SCALE:-}" ]] && args+=(--cond-scale "$COND_SCALE")
  [[ -n "${MODEL_SR_SCALE:-}" ]] && args+=(--model-sr-scale "$MODEL_SR_SCALE")
  [[ -n "$LR_LATENT_NOISE" ]] && args+=(--lr-latent-noise "$LR_LATENT_NOISE")
  (( MAX_FRAMES > 0 )) && args+=(--max-frames "$MAX_FRAMES")
  [[ "$COMPILE_VAE" == "1" ]] && args+=(--compile-vae)
  [[ -n "$TAE_DECODER" ]] && args+=(--tae-decoder "$TAE_DECODER" --tae-dir "$TAE_DIR")
  [[ "$COMPILE_TRANSFORMER" == "1" ]] && args+=(--compile-transformer)
  case "$CPU_OFFLOAD" in
    0) ;;
    1) args+=(--cpu-offload) ;;
    *) echo "CPU_OFFLOAD must be 0 or 1, got: $CPU_OFFLOAD" >&2; return 2 ;;
  esac
  case "$KEEP_AUDIO" in
    0) ;;
    1) args+=(--keep-audio) ;;
    *) echo "KEEP_AUDIO must be 0 or 1, got: $KEEP_AUDIO" >&2; return 2 ;;
  esac
  case "$SKIP_EXISTING" in
    0) ;;
    1) args+=(--skip-existing) ;;
    *) echo "SKIP_EXISTING must be 0 or 1, got: $SKIP_EXISTING" >&2; return 2 ;;
  esac

  python -u slurm/dove_sliding_window.py "${args[@]}"
}

for split in "${SPLIT_LIST[@]}"; do
  mkdir -p "$OUTPUT_DIR/$split"
done
cd "$REPO_ROOT"
echo "Checkpoint: $CHECKPOINT_DIR"
echo "Output root: $OUTPUT_DIR"
echo "Splits: ${SPLIT_LIST[*]}"
for split in "${SPLIT_LIST[@]}"; do
  run_split "$split"
done
echo "S1/S2 LoRA export completed: $OUTPUT_DIR/{${SPLIT_LIST[*]}}"
