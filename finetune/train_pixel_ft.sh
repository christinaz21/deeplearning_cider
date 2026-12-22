#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Pixel-space fine-tune of the distilled student + single-frame decoder (finetune/models/dove/pixel_ft_trainer.py).
#   STUDENT_INIT_DIR=<student ckpt> PIXEL_DECODER=<tae1f state dict> OUTPUT_DIR=<out> bash finetune/train_pixel_ft.sh
# Student size: STUDENT_LAYERS (12) x STUDENT_HEADS (24, hidden = 64*heads).
set -euo pipefail

P="${REPO_ROOT:-$(pwd -P)}"
D="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_960p_grid_x8}"
cd "$P/finetune"

export PYTHONPATH="$P:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export STUDENT_INIT_DIR="${STUDENT_INIT_DIR:-$P/checkpoints/distill-cont-ck5000/checkpoint-5000}" PIXEL_DECODER="${PIXEL_DECODER:-$P/checkpoints/tae1f-student/tae1f_dec_6000.pt}"
MODEL_PATH="${MODEL_PATH:-$P/pretrained_models/DOVE}"
OUTPUT_DIR="${OUTPUT_DIR:-$P/checkpoints/pixel-ft}"
LR_LATENT_PROJ="${LR_LATENT_PROJ:-$P/checkpoints/lr-latent-proj-cached-fpv104/lr_latent_proj.pt}"
export WANDB_MODE="${WANDB_MODE:-offline}"
ulimit -n 65536 2>/dev/null || true

accelerate launch --config_file "${ACCELERATE_CONFIG:-accelerate_config_single_gpu.yaml}" train.py \
  --model_path "$MODEL_PATH" --model_name dove-s2-pixel --model_type real-sr-image-video --training_type sft \
  --optimizer adamw --output_dir "$OUTPUT_DIR" --report_to wandb \
  --data_root "$D" \
  --video_column "$D/splits/train_hq_motion.txt" --lq_video_column "$D/splits/train_lq_motion.txt" \
  --depth_video_column "$D/splits/train_depth_with_motion.txt" --motion_video_column "$D/splits/train_motion_${MOTION_TAG:-nn}.txt" \
  --use_depth_conditioning false --use_depth_residual false --use_depth_cross_attn "${USE_DEPTH_CROSS_ATTN:-true}" --use_motion_conditioning true \
  --depth_scale 0.05279541015625 --motion_scale "${MOTION_SCALE:-0.035980224609375}" --motion_dropout "${MOTION_DROPOUT:-0}" --depth_dropout "${DEPTH_DROPOUT:-0}" --seed "${SEED:-42}" \
  --depth_cross_hidden 32 --depth_cross_window 1 --depth_cross_subpatch 1 --depth_cross_scale_init 0.01 --motion_cross_scale_init 0.01 \
  --causal_attention true --causal_band "${CAUSAL_BAND:-8}" --temporal_patch_one true --s2_windowed false \
  --lr_latent_proj "$LR_LATENT_PROJ" \
  --train_resolution "${TRAIN_RES:-25x320x640}" --image_ratio 0.0 \
  --train_steps "${TRAIN_STEPS:-1500}" --batch_size "${BATCH_SIZE:-1}" --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
  --mixed_precision bf16 --learning_rate "${LEARNING_RATE:-2e-5}" --lr_warmup_steps "${WARMUP_STEPS:-50}" --lr_scheduler "${LR_SCHEDULER:-constant_with_warmup}" \
  --gradient_checkpointing true --max_grad_norm 1.0 --weight_decay 0.0 \
  --num_workers "${NUM_WORKERS:-1}" --pin_memory true \
  --checkpointing_steps "${CHECKPOINTING_STEPS:-500}" --checkpointing_limit "${CHECKPOINTING_LIMIT:-3}" \
  --do_validation false --raw_test true \
  --is_latent false --is_cache true --empty_prompt true --sr_noise_step 399 --noise_step 0 --sr_scale "${SR_SCALE:-8}" \
  --enable_tiling false --use_perceptual_loss false
