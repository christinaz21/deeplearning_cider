#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
set -euo pipefail

# Standalone Phase-1 conditioning LoRA. Its output directory is deliberately
# separate from any RGB-only Stage-1 LoRA checkpoint.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
ulimit -n 65536 2>/dev/null || true

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_480p}"
MODEL_PATH="${MODEL_PATH:-$(pwd -P)/pretrained_models/DOVE}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoint/DOVE-s1-rgbd-lora}"
TRAIN_STEPS="${TRAIN_STEPS:-1000}"
DO_VALIDATION="${DO_VALIDATION:-false}"
VALIDATE_AT_START="${VALIDATE_AT_START:-false}"
VALIDATION_STEPS="${VALIDATION_STEPS:-200}"
VALIDATION_MAX_FRAMES="${VALIDATION_MAX_FRAMES:-0}"
VALIDATION_LQ_MANIFEST="${VALIDATION_LQ_MANIFEST:-splits/val_lq.txt}"
VALIDATION_HQ_MANIFEST="${VALIDATION_HQ_MANIFEST:-splits/val_hq.txt}"
VALIDATION_DEPTH_MANIFEST="${VALIDATION_DEPTH_MANIFEST:-splits/val_depth.txt}"
EVAL_METRIC_LIST="${EVAL_METRIC_LIST:-psnr,ssim,lpips,dists}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-100}"
USE_DEPTH_CONDITIONING="${USE_DEPTH_CONDITIONING:-true}"
USE_DEPTH_RESIDUAL="${USE_DEPTH_RESIDUAL:-false}"
USE_DEPTH_CROSS_ATTN="${USE_DEPTH_CROSS_ATTN:-false}"
USE_MOTION_CONDITIONING="${USE_MOTION_CONDITIONING:-false}"
DEPTH_SCALE="${DEPTH_SCALE:-0.05}"
MOTION_SCALE="${MOTION_SCALE:-0.05}"
MOTION_DROPOUT="${MOTION_DROPOUT:-0.25}"
MOTION_CROSS_SCALE_INIT="${MOTION_CROSS_SCALE_INIT:-1.0}"
DEPTH_DROPOUT="${DEPTH_DROPOUT:-0.25}"
DEPTH_FUSE_INIT="${DEPTH_FUSE_INIT:-0.0}"
DEPTH_RESIDUAL_HIDDEN="${DEPTH_RESIDUAL_HIDDEN:-32}"
DEPTH_CROSS_TOKENS="${DEPTH_CROSS_TOKENS:-32}"
DEPTH_CROSS_HIDDEN="${DEPTH_CROSS_HIDDEN:-32}"
DEPTH_CROSS_SCALE_INIT="${DEPTH_CROSS_SCALE_INIT:-1.0}"
DEPTH_CROSS_WINDOW="${DEPTH_CROSS_WINDOW:-0}"
DEPTH_CROSS_SUBPATCH="${DEPTH_CROSS_SUBPATCH:-1}"
DEPTH_CROSS_RAW="${DEPTH_CROSS_RAW:-false}"
DEPTH_AT_HR="${DEPTH_AT_HR:-false}"
MOTION_AT_HR="${MOTION_AT_HR:-false}"
DEPTH_SPLIT_NAME="${DEPTH_SPLIT_NAME:-depth}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
INIT_DEPTH_RESIDUAL_FROM="${INIT_DEPTH_RESIDUAL_FROM:-}"
INIT_DEPTH_CROSS_ATTN_FROM="${INIT_DEPTH_CROSS_ATTN_FROM:-}"
INIT_MOTION_CROSS_ATTN_FROM="${INIT_MOTION_CROSS_ATTN_FROM:-}"
INIT_LORA_FROM="${INIT_LORA_FROM:-}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate_config_single_gpu.yaml}"
# RGBD checkpoints are incompatible with the old side-encoder checkpoints.
# Set this explicitly only when resuming a prior RGBD run.
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
SR_SCALE="${SR_SCALE:-4}"
ENABLE_TILING="${ENABLE_TILING:-true}"
CAUSAL_ATTENTION="${CAUSAL_ATTENTION:-false}"

for path in train_hq train_lq; do
  [[ -f "$DATA_ROOT/splits/${path}.txt" ]] || { echo "Missing $DATA_ROOT/splits/${path}.txt" >&2; exit 2; }
done
for path in val_hq val_lq; do
  [[ -f "$DATA_ROOT/splits/${path}.txt" ]] || { echo "Missing $DATA_ROOT/splits/${path}.txt" >&2; exit 2; }
done
if [[ "$USE_DEPTH_CONDITIONING" == true || "$USE_DEPTH_RESIDUAL" == true || "$USE_DEPTH_CROSS_ATTN" == true ]]; then
  [[ -f "$DATA_ROOT/splits/train_${DEPTH_SPLIT_NAME}.txt" ]] || { echo "Missing train_${DEPTH_SPLIT_NAME}.txt" >&2; exit 2; }
  [[ -f "$DATA_ROOT/splits/val_${DEPTH_SPLIT_NAME}.txt" ]] || { echo "Missing val_${DEPTH_SPLIT_NAME}.txt" >&2; exit 2; }
fi
depth_true=0
[[ "$USE_DEPTH_CONDITIONING" == true ]] && depth_true=$((depth_true + 1))
[[ "$USE_DEPTH_RESIDUAL" == true ]] && depth_true=$((depth_true + 1))
[[ "$USE_DEPTH_CROSS_ATTN" == true ]] && depth_true=$((depth_true + 1))
if (( depth_true > 1 )); then
  echo "Set only one of USE_DEPTH_CONDITIONING, USE_DEPTH_RESIDUAL, or USE_DEPTH_CROSS_ATTN" >&2
  exit 2
fi
if [[ "$USE_MOTION_CONDITIONING" == true ]]; then
  motion_column="${MOTION_COLUMN:-$DATA_ROOT/splits/train_motion.txt}"
  val_motion_manifest="${VAL_MOTION_MANIFEST:-splits/val_motion.txt}"
  [[ -f "$motion_column" ]] || { echo "Missing motion manifest: $motion_column" >&2; exit 2; }
  if [[ "$val_motion_manifest" = /* ]]; then
    [[ -f "$val_motion_manifest" ]] || { echo "Missing motion manifest: $val_motion_manifest" >&2; exit 2; }
  else
    [[ -f "$DATA_ROOT/$val_motion_manifest" ]] || { echo "Missing motion manifest: $DATA_ROOT/$val_motion_manifest" >&2; exit 2; }
  fi
fi

RESUME_ARGS=()
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  [[ -d "$RESUME_FROM_CHECKPOINT" ]] || { echo "Checkpoint directory does not exist: $RESUME_FROM_CHECKPOINT" >&2; exit 2; }
  RESUME_ARGS=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi
INIT_LORA_ARGS=()
if [[ -n "$INIT_LORA_FROM" ]]; then
  [[ -f "$INIT_LORA_FROM/pytorch_lora_weights.safetensors" ]] || { echo "LoRA weights not found: $INIT_LORA_FROM/pytorch_lora_weights.safetensors" >&2; exit 2; }
  INIT_LORA_ARGS=(--init_lora_from "$INIT_LORA_FROM")
fi
INIT_DEPTH_ARGS=()
if [[ -n "$INIT_DEPTH_RESIDUAL_FROM" ]]; then
  INIT_DEPTH_ARGS=(--init_depth_residual_from "$INIT_DEPTH_RESIDUAL_FROM")
fi
if [[ -n "$INIT_DEPTH_CROSS_ATTN_FROM" ]]; then
  INIT_DEPTH_ARGS+=(--init_depth_cross_attn_from "$INIT_DEPTH_CROSS_ATTN_FROM")
fi
if [[ -n "$INIT_MOTION_CROSS_ATTN_FROM" ]]; then
  INIT_DEPTH_ARGS+=(--init_motion_cross_attn_from "$INIT_MOTION_CROSS_ATTN_FROM")
fi

accelerate launch --config_file "$ACCELERATE_CONFIG" train.py \
  --model_path "$MODEL_PATH" --model_name dove-s1 --model_type real-sr-image-video --training_type lora \
  --output_dir "$OUTPUT_DIR" --report_to wandb \
  --data_root "$DATA_ROOT" \
  --video_column "${VIDEO_COLUMN:-$DATA_ROOT/splits/train_hq.txt}" \
  --lq_video_column "${LQ_VIDEO_COLUMN:-$DATA_ROOT/splits/train_lq.txt}" \
  --depth_video_column "$DATA_ROOT/splits/train_${DEPTH_SPLIT_NAME}.txt" \
  --motion_video_column "${MOTION_COLUMN:-$DATA_ROOT/splits/train_motion.txt}" \
  --use_depth_conditioning "$USE_DEPTH_CONDITIONING" \
  --use_depth_residual "$USE_DEPTH_RESIDUAL" \
  --use_depth_cross_attn "$USE_DEPTH_CROSS_ATTN" \
  --use_motion_conditioning "$USE_MOTION_CONDITIONING" \
  --depth_scale "$DEPTH_SCALE" --motion_scale "$MOTION_SCALE" \
  --motion_dropout "$MOTION_DROPOUT" --motion_cross_scale_init "$MOTION_CROSS_SCALE_INIT" \
  --depth_dropout "$DEPTH_DROPOUT" --depth_fuse_init "$DEPTH_FUSE_INIT" \
  --depth_residual_hidden "$DEPTH_RESIDUAL_HIDDEN" \
  --depth_cross_tokens "$DEPTH_CROSS_TOKENS" \
  --depth_cross_hidden "$DEPTH_CROSS_HIDDEN" \
  --depth_cross_scale_init "$DEPTH_CROSS_SCALE_INIT" \
  --depth_cross_window "$DEPTH_CROSS_WINDOW" \
  --depth_cross_subpatch "$DEPTH_CROSS_SUBPATCH" \
  --depth_cross_raw "$DEPTH_CROSS_RAW" \
  --causal_attention "$CAUSAL_ATTENTION" \
  --depth_at_hr "$DEPTH_AT_HR" \
  --motion_at_hr "$MOTION_AT_HR" \
  --rank 64 --lora_alpha 64 --train_resolution 25x320x640 \
  --train_steps "$TRAIN_STEPS" \
  --batch_size "$BATCH_SIZE" --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" --mixed_precision bf16 \
  --learning_rate 2e-5 --lr_warmup_steps 100 --gradient_checkpointing true \
  --max_grad_norm 0.1 --num_workers 0 --pin_memory true \
  --checkpointing_steps "$CHECKPOINTING_STEPS" --checkpointing_limit 3 \
  --do_validation "$DO_VALIDATION" --validate_at_start "$VALIDATE_AT_START" --validation_steps "$VALIDATION_STEPS" \
  --validation_dir "$DATA_ROOT" --validation_videos "$VALIDATION_LQ_MANIFEST" \
  --validation_ref_videos "$VALIDATION_HQ_MANIFEST" \
  --validation_depth_videos "$VALIDATION_DEPTH_MANIFEST" \
  --validation_motion_videos "${VAL_MOTION_MANIFEST:-splits/val_motion.txt}" \
  --raw_test true --validation_max_frames "$VALIDATION_MAX_FRAMES" --gen_fps 30 --eval_metric_list "$EVAL_METRIC_LIST" \
  --is_latent false --is_cache true --empty_prompt true \
  --sr_noise_step 399 --noise_step 0 --sr_scale "$SR_SCALE" \
  --enable_tiling "$ENABLE_TILING" \
  "${RESUME_ARGS[@]}" "${INIT_LORA_ARGS[@]}" "${INIT_DEPTH_ARGS[@]}"
