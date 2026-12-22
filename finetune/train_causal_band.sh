#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Banded frame-causal fine-tune: long clips where frame t sees only frames t-8..t, matching the K/V-cache stream (cached states carry their own history).
# Frame t may attend only to frames <= t, and the depth/motion conditioners are made per-frame causal (per-frame spatial
# convs, no clip-global token); the old non-causal conditioner weights are adapted on load (temporal taps summed).
# Same recipe as the tokpf-proj run (lr 5e-5, batch 1 x accum 4, rank 64, 9x320x640 crops); only causality changes.
#   TRAIN_STEPS=600 bash finetune/train_causal_perframe.sh        (checkpoints every 100 steps, last 6 kept)
set -euo pipefail

P="${REPO_ROOT:-$(pwd -P)}"
D="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_960p_grid_x8}"
cd "$P"
# INIT_CK unset = old causal ckpt (legacy chain); INIT_CK="" = fresh run from DOVE (P2 of docs/training_plan.md)
CK="${INIT_CK-$P/checkpoints/Cyberpunk-DOVE-s2-lora-960p-x8-depth-motion-nn-tokpf-proj-causal/checkpoint-600}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_ROOT="$D" MODEL_PATH="${MODEL_PATH:-$P/pretrained_models/DOVE}"
export OUTPUT_DIR="${OUTPUT_DIR:-$P/checkpoints/Cyberpunk-DOVE-s2-lora-960p-x8-depth-motion-nn-tokpf-proj-causal-band}"
export TRAIN_STEPS="${TRAIN_STEPS:-300}" RANK=64 LORA_ALPHA=64
export CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-50}" CHECKPOINTING_LIMIT="${CHECKPOINTING_LIMIT:-12}"  # every 50 steps (crash tolerance), keep all 12
export USE_DEPTH_CONDITIONING=false USE_DEPTH_RESIDUAL=false USE_DEPTH_CROSS_ATTN="${USE_DEPTH_CROSS_ATTN:-true}" USE_MOTION_CONDITIONING=true   # USE_DEPTH_CROSS_ATTN=false = motion-only (datasets without depth, e.g. Wukong)
export CAUSAL_ATTENTION=true S2_WINDOWED=false TEMPORAL_PATCH_ONE=true
export SR_SCALE="${SR_SCALE:-8}" ENABLE_TILING=false
export S2_TRAIN_RESOLUTION="${TRAIN_RES:-25x320x640}"; export CAUSAL_BAND="${CAUSAL_BAND:-8}" LOSS_LAST_FRAMES="${LOSS_LAST_FRAMES:-9}"
export DEPTH_DROPOUT=0 MOTION_DROPOUT=0
export DEPTH_SPLIT_NAME=depth_with_motion
export DEPTH_SCALE=0.05279541015625 DEPTH_CROSS_SCALE_INIT=0.01
export DEPTH_CROSS_WINDOW=1 DEPTH_CROSS_SUBPATCH=1 DEPTH_CROSS_HIDDEN=32
export VIDEO_COLUMN="$D/splits/train_hq_motion.txt" LQ_VIDEO_COLUMN="$D/splits/train_lq_motion.txt"
export MOTION_COLUMN="$D/splits/train_motion_${MOTION_TAG:-nn}.txt" VAL_MOTION_MANIFEST="$D/splits/val_motion_${MOTION_TAG:-nn}.txt"   # MOTION_TAG=signed -> signed-motion data (default nn = old clipped)
export MOTION_SCALE="${MOTION_SCALE:-0.035980224609375}" MOTION_CROSS_SCALE_INIT=0.01
export INIT_LORA_FROM="$CK" INIT_DEPTH_CROSS_ATTN_FROM="$CK" INIT_MOTION_CROSS_ATTN_FROM="$CK"   # empty = no init (train_paired_dove_s2.sh skips empty)
export LEARNING_RATE="${LEARNING_RATE:-5e-5}" LR_SCHEDULER="${LR_SCHEDULER:-constant_with_warmup}" LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-50}"
export LATENT_LOSS_ONLY="${LATENT_LOSS_ONLY:-false}"   # true = P2 without VAE decode / pixel loss (latent MSE vs HQ latents)
export LR_LATENT_PROJ="${LR_LATENT_PROJ:-$P/checkpoints/lr-latent-proj-cached-fpv104/lr_latent_proj.pt}"
export DO_VALIDATION=false
export WANDB_MODE="${WANDB_MODE:-offline}"
bash finetune/train_paired_dove_s2.sh
