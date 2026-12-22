#!/usr/bin/env bash
set -euo pipefail

# Train a Stage-1 (latent-space) DOVE LoRA on aligned Cyberpunk x4 pairs.
# MODEL_PATH must be a CogVideoX/DOVE Stage-1-compatible checkpoint.  Pointing
# it at a final Stage-2 checkpoint would continue from Stage 2, not retrain
# Stage 1.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_ROOT="${DATA_ROOT:-/path/to/Cyberpunk-DOVE}"
MODEL_PATH="${MODEL_PATH:-../pretrained_models/DOVE-Stage1}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoint/Cyberpunk-DOVE-s1-lora}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-1000}"
TRAIN_STEPS="${TRAIN_STEPS:-10000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
VALIDATION_STEPS="${VALIDATION_STEPS:-500}"
# Match the RGBD S1 path: validation is optional and was crashing on a
# missing ref_video_pil until that trainer bug was fixed. Default off so
# S1→S2 jobs are not blocked by long end-of-run validation.
DO_VALIDATION="${DO_VALIDATION:-false}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
RAW_TEST="${RAW_TEST:-true}"
SR_SCALE="${SR_SCALE:-4}"
CAUSAL_ATTENTION="${CAUSAL_ATTENTION:-false}"
VALIDATION_CHUNK_LEN="${VALIDATION_CHUNK_LEN:-0}"
VALIDATION_OVERLAP_T="${VALIDATION_OVERLAP_T:-0}"

for required_path in \
  "$DATA_ROOT/splits/train_hq.txt" \
  "$DATA_ROOT/splits/train_lq.txt" \
  "$DATA_ROOT/splits/val_hq.txt" \
  "$DATA_ROOT/splits/val_lq.txt"; do
  if [[ ! -f "$required_path" ]]; then
    echo "Required paired-data manifest does not exist: $required_path" >&2
    exit 2
  fi
done

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "MODEL_PATH does not exist: $MODEL_PATH" >&2
  echo "Set MODEL_PATH to the CogVideoX base model or a Stage-1 DOVE checkpoint." >&2
  exit 2
fi

# CUDA memory sharing can fail during NCCL initialization under WSL2.
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-0}"
ulimit -n 65536 2>/dev/null || true

RESUME_ARGS=()
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  RESUME_ARGS=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

# Prefer single-GPU config by default. DeepSpeed (accelerate_config.yaml) can
# fail to import with some torch/deepspeed pairs in this overlay.
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-accelerate_config_single_gpu.yaml}"

accelerate launch --config_file "$ACCELERATE_CONFIG" train.py \
  --model_path "$MODEL_PATH" \
  --model_name dove-s1 \
  --model_type real-sr-image-video \
  --training_type lora \
  --rank 64 --lora_alpha 64 \
  --output_dir "$OUTPUT_DIR" --report_to wandb \
  --data_root "$DATA_ROOT" \
  --video_column "$DATA_ROOT/splits/train_hq.txt" \
  --lq_video_column "$DATA_ROOT/splits/train_lq.txt" \
  --train_resolution 25x320x640 --image_ratio 0.0 \
  --causal_attention "$CAUSAL_ATTENTION" \
  --train_epochs "$TRAIN_EPOCHS" --train_steps "$TRAIN_STEPS" \
  --batch_size "$BATCH_SIZE" --gradient_accumulation_steps 1 \
  --mixed_precision bf16 --learning_rate "$LEARNING_RATE" --lr_warmup_steps 100 \
  --gradient_checkpointing true --max_grad_norm 0.1 \
  --num_workers 0 --pin_memory true \
  --checkpointing_steps 100 --checkpointing_limit 0 \
  --do_validation "$DO_VALIDATION" --validation_steps "$VALIDATION_STEPS" \
  --validation_dir "$DATA_ROOT" \
  --validation_videos "splits/val_lq.txt" \
  --validation_ref_videos "splits/val_hq.txt" \
  --raw_test "$RAW_TEST" --gen_fps 30 \
  --validation_chunk_len "$VALIDATION_CHUNK_LEN" \
  --validation_overlap_t "$VALIDATION_OVERLAP_T" \
  --eval_metric_list "psnr,ssim,lpips,dists,clipiqa" \
  --is_latent false --is_cache true --empty_prompt true \
  --sr_noise_step 399 --noise_step 0 --sr_scale "$SR_SCALE" \
  "${RESUME_ARGS[@]}"
