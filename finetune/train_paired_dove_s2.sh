#!/usr/bin/env bash
set -euo pipefail

# Resolve relative paths (accelerate_config.yaml, train.py, and the default
# model/output paths) relative to this launcher, not the caller's directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Edit these paths before launching.  MODEL_PATH must be the released final DOVE checkpoint.
DATA_ROOT="${DATA_ROOT:-/path/to/Cyberpunk-DOVE}"
MODEL_PATH="${MODEL_PATH:-../pretrained_models/DOVE}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoint/Cyberpunk-DOVE}"
TRAIN_STEPS="${TRAIN_STEPS:-500}"
RANK="${RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-$RANK}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
INIT_LORA_FROM="${INIT_LORA_FROM:-}"
VALIDATION_STEPS="${VALIDATION_STEPS:-100}"
DO_VALIDATION="${DO_VALIDATION:-false}"
VALIDATE_AT_START="${VALIDATE_AT_START:-false}"
RAW_TEST="${RAW_TEST:-true}"
USE_DEPTH_CONDITIONING="${USE_DEPTH_CONDITIONING:-false}"
USE_DEPTH_RESIDUAL="${USE_DEPTH_RESIDUAL:-false}"
USE_DEPTH_CROSS_ATTN="${USE_DEPTH_CROSS_ATTN:-false}"
DEPTH_SCALE="${DEPTH_SCALE:-0.05}"
USE_MOTION_CONDITIONING="${USE_MOTION_CONDITIONING:-false}"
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
INIT_DEPTH_RESIDUAL_FROM="${INIT_DEPTH_RESIDUAL_FROM:-}"
INIT_DEPTH_CROSS_ATTN_FROM="${INIT_DEPTH_CROSS_ATTN_FROM:-}"
INIT_MOTION_CROSS_ATTN_FROM="${INIT_MOTION_CROSS_ATTN_FROM:-}"
# Prefer single-GPU config by default for paired LoRA. The DeepSpeed
# accelerate_config.yaml can fail to import with some torch/deepspeed pairs.
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate_config_single_gpu.yaml}"
# Any positive raw-validation chunk length is supported; each chunk is padded
# internally for CogVideoX then cropped back before stitching.
VALIDATION_CHUNK_LEN="${VALIDATION_CHUNK_LEN:-0}"
VALIDATION_OVERLAP_T="${VALIDATION_OVERLAP_T:-0}"
SR_SCALE="${SR_SCALE:-4}"
ENABLE_TILING="${ENABLE_TILING:-true}"
CAUSAL_ATTENTION="${CAUSAL_ATTENTION:-false}"
# Causal training needs multi-token clips (8k+1 frames, e.g. 17x320x640) and windowed encode/decode.
S2_WINDOWED="${S2_WINDOWED:-$CAUSAL_ATTENTION}"
TRAIN_RESOLUTION="${S2_TRAIN_RESOLUTION:-2x320x640}"

# CUDA memory sharing can fail during NCCL initialization under WSL2.  Keep
# these overrideable defaults so single- and multi-GPU launches initialize
# reliably on the WSL CUDA driver.
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-0}"
ulimit -n 65536 2>/dev/null || true

if [[ "$USE_DEPTH_CONDITIONING" == true && "$USE_DEPTH_RESIDUAL" == true ]]; then
  echo "Set only one of USE_DEPTH_CONDITIONING or USE_DEPTH_RESIDUAL" >&2
  exit 2
fi
depth_true=0
[[ "$USE_DEPTH_CONDITIONING" == true ]] && depth_true=$((depth_true + 1))
[[ "$USE_DEPTH_RESIDUAL" == true ]] && depth_true=$((depth_true + 1))
[[ "$USE_DEPTH_CROSS_ATTN" == true ]] && depth_true=$((depth_true + 1))
if (( depth_true > 1 )); then
  echo "Set only one of USE_DEPTH_CONDITIONING, USE_DEPTH_RESIDUAL, or USE_DEPTH_CROSS_ATTN" >&2
  exit 2
fi
if (( depth_true >= 1 )); then
  [[ -f "$DATA_ROOT/splits/train_${DEPTH_SPLIT_NAME}.txt" ]] || { echo "Missing train_${DEPTH_SPLIT_NAME}.txt" >&2; exit 2; }
  [[ -f "$DATA_ROOT/splits/val_${DEPTH_SPLIT_NAME}.txt" ]] || { echo "Missing val_${DEPTH_SPLIT_NAME}.txt" >&2; exit 2; }
fi
if [[ "$USE_MOTION_CONDITIONING" == true ]]; then
  if [[ "$USE_DEPTH_CONDITIONING" == true || "$USE_DEPTH_RESIDUAL" == true ]]; then
    echo "USE_MOTION_CONDITIONING requires depth cross-attn or no depth mode" >&2
    exit 2
  fi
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
  --model_path "$MODEL_PATH" \
  --model_name dove-s2 \
  --model_type real-sr-image-video \
  --training_type "${TRAINING_TYPE:-lora}" \
  --optimizer "${OPTIMIZER:-adamw}" \
  --rank "$RANK" --lora_alpha "$LORA_ALPHA" \
  --output_dir "$OUTPUT_DIR" --report_to wandb \
  --data_root "$DATA_ROOT" \
  --video_column "${VIDEO_COLUMN:-$DATA_ROOT/splits/train_hq.txt}" \
  --lq_video_column "${LQ_VIDEO_COLUMN:-$DATA_ROOT/splits/train_lq.txt}" \
  --depth_video_column "$DATA_ROOT/splits/train_${DEPTH_SPLIT_NAME}.txt" \
  --motion_video_column "${MOTION_COLUMN:-$DATA_ROOT/splits/train_motion.txt}" \
  --use_depth_conditioning "$USE_DEPTH_CONDITIONING" \
  --use_motion_conditioning "$USE_MOTION_CONDITIONING" \
  --use_depth_residual "$USE_DEPTH_RESIDUAL" \
  --use_depth_cross_attn "$USE_DEPTH_CROSS_ATTN" \
  --depth_scale "$DEPTH_SCALE" \
  --motion_scale "$MOTION_SCALE" \
  --motion_dropout "$MOTION_DROPOUT" \
  --motion_cross_scale_init "$MOTION_CROSS_SCALE_INIT" \
  --depth_dropout "$DEPTH_DROPOUT" \
  --depth_fuse_init "$DEPTH_FUSE_INIT" \
  --depth_residual_hidden "$DEPTH_RESIDUAL_HIDDEN" \
  --depth_cross_tokens "$DEPTH_CROSS_TOKENS" \
  --depth_cross_hidden "$DEPTH_CROSS_HIDDEN" \
  --depth_cross_scale_init "$DEPTH_CROSS_SCALE_INIT" \
  --depth_cross_window "$DEPTH_CROSS_WINDOW" \
  --depth_cross_subpatch "$DEPTH_CROSS_SUBPATCH" \
  --depth_cross_raw "$DEPTH_CROSS_RAW" \
  --causal_attention "$CAUSAL_ATTENTION" \
  --causal_band "${CAUSAL_BAND:-0}" \
  --loss_last_frames "${LOSS_LAST_FRAMES:-0}" \
  --latent_loss_only "${LATENT_LOSS_ONLY:-false}" \
  ${TAE_LOSS_DECODER:+--tae_loss_decoder "$TAE_LOSS_DECODER"} --tae_dists_weight "${TAE_DISTS_WEIGHT:-0}" --tae_loss_frames "${TAE_LOSS_FRAMES:-3}" \
  --s2_windowed "$S2_WINDOWED" \
  --temporal_patch_one "${TEMPORAL_PATCH_ONE:-false}" \
  ${LR_LATENT_PROJ:+--lr_latent_proj "$LR_LATENT_PROJ"} \
  --ctx_kv_frames "${CTX_KV_FRAMES:-0}" \
  --ctx_kv_control "${CTX_KV_CONTROL:-false}" \
  --ctx_kv_chain "${CTX_KV_CHAIN:-false}" \
  --ctx_kv_pool "${CTX_KV_POOL:-1}" \
  --warp_frames "${WARP_FRAMES:-0}" \
  --mem_compress_frames "${MEM_COMPRESS_FRAMES:-0}" \
  --mem_compress_use "${MEM_COMPRESS_USE:-0}" \
  --use_history_cross_attn "${HISTORY_CROSS_ATTN:-false}" \
  --history_frames "${HISTORY_FRAMES:-8}" \
  --history_hidden "${HISTORY_HIDDEN:-64}" \
  --history_pool "${HISTORY_POOL:-2}" \
  --history_scale_init "${HISTORY_SCALE_INIT:-0.1}" \
  --history_truncate_prob "${HISTORY_TRUNCATE_PROB:-0.25}" \
  --history_mode "${HISTORY_MODE:-branch}" \
  --history_train_masked "${HISTORY_TRAIN_MASKED:-false}" \
  --history_adapter_rank "${HISTORY_ADAPTER_RANK:-32}" \
  --history_bias_init "${HISTORY_BIAS_INIT:--3.0}" \
  --history_modulation_init "${HISTORY_MODULATION_INIT:-true}" \
  --history_lr_mult "${HISTORY_LR_MULT:-1.0}" \
  --history_distill_ctx "${HISTORY_DISTILL_CTX:-0}" \
  --history_distill_weight "${HISTORY_DISTILL_WEIGHT:-1.0}" \
  --history_layer_start "${HISTORY_LAYER_START:-0}" \
  --history_layer_end "${HISTORY_LAYER_END:--1}" \
  --history_stats_every "${HISTORY_STATS_EVERY:-10}" \
  --depth_at_hr "$DEPTH_AT_HR" \
  --motion_at_hr "$MOTION_AT_HR" \
  --train_resolution "$TRAIN_RESOLUTION" --image_ratio 0.0 \
  --train_steps "$TRAIN_STEPS" --batch_size "${BATCH_SIZE:-1}" --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
  --mixed_precision bf16 --learning_rate "${LEARNING_RATE:-5e-5}" --lr_scheduler "${LR_SCHEDULER:-constant_with_warmup}" --lr_warmup_steps "${LR_WARMUP_STEPS:-50}" \
  --gradient_checkpointing "${GRAD_CKPT:-true}" --max_grad_norm 0.1 \
  --num_workers "${NUM_WORKERS:-0}" --pin_memory true \
  --checkpointing_steps "${CHECKPOINTING_STEPS:-100}" --checkpointing_limit "${CHECKPOINTING_LIMIT:-3}" \
  --do_validation "$DO_VALIDATION" --validate_at_start "$VALIDATE_AT_START" --validation_steps "$VALIDATION_STEPS" \
  --validation_dir "$DATA_ROOT" \
  --validation_videos "splits/val_lq.txt" \
  --validation_ref_videos "splits/val_hq.txt" \
  --validation_depth_videos "splits/val_${DEPTH_SPLIT_NAME}.txt" \
  --validation_motion_videos "${VAL_MOTION_MANIFEST:-splits/val_motion.txt}" \
  --raw_test "$RAW_TEST" --gen_fps 30 \
  --validation_chunk_len "$VALIDATION_CHUNK_LEN" \
  --validation_overlap_t "$VALIDATION_OVERLAP_T" \
  --eval_metric_list "psnr,ssim,lpips,dists,clipiqa" \
  --is_latent false --is_cache true --empty_prompt true \
  --sr_noise_step 399 --noise_step 0 --sr_scale "$SR_SCALE" \
  --enable_tiling "$ENABLE_TILING" \
  --use_perceptual_loss true --dists_weight 1.0 --frame_diff_weight 1.0 --lpips_extra_weight "${LPIPS_EXTRA_WEIGHT:-0}" --mse_weight "${MSE_WEIGHT:-1}" \
  "${RESUME_ARGS[@]}" \
  "${INIT_LORA_ARGS[@]}" \
  "${INIT_DEPTH_ARGS[@]}"
