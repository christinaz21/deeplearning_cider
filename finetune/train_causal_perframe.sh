#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Frame-causal fine-tune of the tokpf-proj model (one DiT token per latent frame, 9-frame clips).
# Frame t may attend only to frames <= t, and the depth/motion conditioners are made per-frame causal (per-frame spatial
# convs, no clip-global token); the old non-causal conditioner weights are adapted on load (temporal taps summed).
# Same recipe as the tokpf-proj run (lr 5e-5, batch 1 x accum 4, rank 64, 9x320x640 crops); only causality changes.
#   TRAIN_STEPS=600 bash finetune/train_causal_perframe.sh        (checkpoints every 100 steps, last 6 kept)
set -euo pipefail

P=$(pwd -P)
D=$(pwd -P)/data/dove_conditioned_960p_grid_x8
cd "$P"
CK="${INIT_CK:-$P/checkpoints/Cyberpunk-DOVE-s2-lora-960p-x8-depth-motion-nn-tokpf-proj/checkpoint-600}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_ROOT="$D" MODEL_PATH="$P/pretrained_models/DOVE"
export OUTPUT_DIR="${OUTPUT_DIR:-$P/checkpoints/Cyberpunk-DOVE-s2-lora-960p-x8-depth-motion-nn-tokpf-proj-causal}"
export TRAIN_STEPS="${TRAIN_STEPS:-600}" RANK=64 LORA_ALPHA=64
export CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-50}" CHECKPOINTING_LIMIT="${CHECKPOINTING_LIMIT:-12}"  # every 50 steps (crash tolerance), keep all 12
export USE_DEPTH_CONDITIONING=false USE_DEPTH_RESIDUAL=false USE_DEPTH_CROSS_ATTN=true USE_MOTION_CONDITIONING=true
export CAUSAL_ATTENTION=true S2_WINDOWED=false TEMPORAL_PATCH_ONE=true
export SR_SCALE=8 ENABLE_TILING=false
export S2_TRAIN_RESOLUTION=9x320x640
export DEPTH_DROPOUT=0 MOTION_DROPOUT=0
export DEPTH_SPLIT_NAME=depth_with_motion
export DEPTH_SCALE=0.05279541015625 DEPTH_CROSS_SCALE_INIT=0.01
export DEPTH_CROSS_WINDOW=1 DEPTH_CROSS_SUBPATCH=1 DEPTH_CROSS_HIDDEN=32
export VIDEO_COLUMN="$D/splits/train_hq_motion.txt" LQ_VIDEO_COLUMN="$D/splits/train_lq_motion.txt"
export MOTION_COLUMN="$D/splits/train_motion_nn.txt" VAL_MOTION_MANIFEST="$D/splits/val_motion_nn.txt"
export MOTION_SCALE=0.035980224609375 MOTION_CROSS_SCALE_INIT=0.01
export INIT_LORA_FROM="$CK" INIT_DEPTH_CROSS_ATTN_FROM="$CK" INIT_MOTION_CROSS_ATTN_FROM="$CK"
export LR_LATENT_PROJ="$P/checkpoints/lr-latent-proj-cached-fpv104/lr_latent_proj.pt"
export DO_VALIDATION=false
export WANDB_MODE="${WANDB_MODE:-offline}"
bash finetune/train_paired_dove_s2.sh
