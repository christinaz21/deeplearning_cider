#!/usr/bin/env bash
# Sequential paired Cyberpunk training on a local GPU: Stage 1 then Stage 2.
# Stage 2 starts only after Stage 1 writes pytorch_lora_weights.safetensors.
#
# Depth modes (mutually exclusive):
#   RGBD=1                 frozen VAE 4th-channel depth
#   DEPTH_RESIDUAL=1       trainable attention-gated latent residual
#   DEPTH_CROSS_ATTN=1     IP-Adapter-style depth tokens in DiT attn
#   all 0                  RGB-only
#
# Example (cross-attn, both stages):
#   DATA_ROOT=/path/to/dove_conditioned_480p_grid \
#   MODEL_PATH=/path/to/pretrained_models/DOVE \
#   RGBD=0 DEPTH_CROSS_ATTN=1 RUN_STAGE1=1 \
#   bash finetune/train_paired_dove_s1_s2.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the prepared paired dataset root}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the pretrained DOVE directory}"
S1_OUTPUT_DIR="${S1_OUTPUT_DIR:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s1-lora}"
S2_OUTPUT_DIR="${S2_OUTPUT_DIR:-$REPO_ROOT/checkpoints/Cyberpunk-DOVE-s2-lora}"
S1_TRAIN_STEPS="${S1_TRAIN_STEPS:-500}"
S2_EXTRA_STEPS="${S2_EXTRA_STEPS:-200}"
S2_TRAIN_STEPS="${S2_TRAIN_STEPS:-$S2_EXTRA_STEPS}"
RUN_STAGE1="${RUN_STAGE1:-1}"
RGBD="${RGBD:-1}"
DEPTH_RESIDUAL="${DEPTH_RESIDUAL:-0}"
DEPTH_CROSS_ATTN="${DEPTH_CROSS_ATTN:-0}"
DEPTH_SCALE="${DEPTH_SCALE:-0.05}"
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
MOTION="${MOTION:-0}"
MOTION_SCALE="${MOTION_SCALE:-0.05}"
MOTION_DROPOUT="${MOTION_DROPOUT:-0.25}"
MOTION_CROSS_SCALE_INIT="${MOTION_CROSS_SCALE_INIT:-1.0}"
S1_INIT_LORA_FROM="${S1_INIT_LORA_FROM:-}"
INIT_DEPTH_RESIDUAL_FROM="${INIT_DEPTH_RESIDUAL_FROM:-}"
INIT_DEPTH_CROSS_ATTN_FROM="${INIT_DEPTH_CROSS_ATTN_FROM:-}"
S1_VALIDATION_STEPS="${S1_VALIDATION_STEPS:-500}"
S2_VALIDATION_STEPS="${S2_VALIDATION_STEPS:-100}"
S1_RESUME_FROM_CHECKPOINT="${S1_RESUME_FROM_CHECKPOINT:-}"
S1_CHECKPOINT="${S1_CHECKPOINT:-$S1_OUTPUT_DIR/checkpoint-$S1_TRAIN_STEPS}"
DO_VALIDATION="${DO_VALIDATION:-false}"
# Frame-causal temporal attention + causal depth/motion conditioners (CausVid-style).
# S2 then trains on 8k+1-frame windows: set S2_TRAIN_RESOLUTION (e.g. 9x320x640; 17 frames peaks ~110GB and spills on a 97GB card).
CAUSAL_ATTENTION="${CAUSAL_ATTENTION:-false}"
S2_WINDOWED="${S2_WINDOWED:-$CAUSAL_ATTENTION}"
export CAUSAL_ATTENTION S2_WINDOWED
if [[ "$CAUSAL_ATTENTION" == "true" ]]; then
  export S2_TRAIN_RESOLUTION="${S2_TRAIN_RESOLUTION:-9x320x640}"
fi

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-0}"
# WSL often starts tmux shells at 1024 FDs; Decord/FFmpeg need more.
ulimit -n 65536 2>/dev/null || echo "Warning: nofile limit is $(ulimit -n)"

for required_dir in "$DATA_ROOT" "$MODEL_PATH"; do
  [[ -d "$required_dir" ]] || {
    echo "Required directory does not exist: $required_dir" >&2
    exit 2
  }
done
for required_file in "$DATA_ROOT/splits/train_hq.txt" "$DATA_ROOT/splits/train_lq.txt"; do
  [[ -f "$required_file" ]] || {
    echo "Required paired-data manifest does not exist: $required_file" >&2
    exit 2
  }
done
depth_mode_count=0
[[ "$RGBD" == "1" ]] && depth_mode_count=$((depth_mode_count + 1))
[[ "$DEPTH_RESIDUAL" == "1" ]] && depth_mode_count=$((depth_mode_count + 1))
[[ "$DEPTH_CROSS_ATTN" == "1" ]] && depth_mode_count=$((depth_mode_count + 1))
if (( depth_mode_count > 1 )); then
  echo "Set only one of RGBD=1, DEPTH_RESIDUAL=1, or DEPTH_CROSS_ATTN=1" >&2
  exit 2
fi
if (( depth_mode_count == 1 )); then
  for required_file in "$DATA_ROOT/splits/train_${DEPTH_SPLIT_NAME}.txt" "$DATA_ROOT/splits/val_${DEPTH_SPLIT_NAME}.txt"; do
    [[ -f "$required_file" ]] || {
      echo "Required depth manifest does not exist: $required_file" >&2
      exit 2
    }
  done
fi
if [[ "$MOTION" == "1" && ( "$RGBD" == "1" || "$DEPTH_RESIDUAL" == "1" ) ]]; then
  echo "MOTION=1 is a cross-attention branch. Use DEPTH_CROSS_ATTN=1, or turn every depth mode off." >&2
  exit 2
fi
if [[ "$MOTION" == "1" ]]; then
  train_motion_manifest="${MOTION_COLUMN:-$DATA_ROOT/splits/train_motion.txt}"
  val_motion_manifest="${VAL_MOTION_MANIFEST:-splits/val_motion.txt}"
  if [[ "$val_motion_manifest" != /* ]]; then
    val_motion_manifest="$DATA_ROOT/$val_motion_manifest"
  fi
  for required_file in "$train_motion_manifest" "$val_motion_manifest"; do
    [[ -f "$required_file" ]] || {
      echo "Required motion manifest does not exist: $required_file" >&2
      exit 2
    }
  done
fi
for flag_name in RGBD DEPTH_RESIDUAL DEPTH_CROSS_ATTN MOTION; do
  flag_val="${!flag_name}"
  if [[ "$flag_val" != "0" && "$flag_val" != "1" ]]; then
    echo "$flag_name must be 0 or 1, got: $flag_val" >&2
    exit 2
  fi
done

mkdir -p "$S1_OUTPUT_DIR" "$S2_OUTPUT_DIR"

echo "Stage 1: $S1_TRAIN_STEPS steps → $S1_OUTPUT_DIR"
echo "Stage 2: $S2_TRAIN_STEPS fresh steps initialized from Stage 1 → $S2_OUTPUT_DIR"
echo "Data: $DATA_ROOT"
echo "Model: $MODEL_PATH"
echo "RGBD=$RGBD DEPTH_RESIDUAL=$DEPTH_RESIDUAL DEPTH_CROSS_ATTN=$DEPTH_CROSS_ATTN MOTION=$MOTION RUN_STAGE1=$RUN_STAGE1"
if [[ "$MOTION" == "1" ]]; then
  export USE_MOTION_CONDITIONING=true
  if [[ -f "$DATA_ROOT/splits/train_hq_motion.txt" && -f "$DATA_ROOT/splits/train_lq_motion.txt" ]]; then
    export VIDEO_COLUMN="$DATA_ROOT/splits/train_hq_motion.txt"
    export LQ_VIDEO_COLUMN="$DATA_ROOT/splits/train_lq_motion.txt"
  fi
else
  export USE_MOTION_CONDITIONING=false
fi
export MOTION_SCALE MOTION_DROPOUT MOTION_CROSS_SCALE_INIT
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

s1_resume_args=()
if [[ -n "$S1_RESUME_FROM_CHECKPOINT" ]]; then
  [[ -d "$S1_RESUME_FROM_CHECKPOINT" ]] || {
    echo "S1_RESUME_FROM_CHECKPOINT does not exist: $S1_RESUME_FROM_CHECKPOINT" >&2
    exit 2
  }
  s1_resume_args=(RESUME_FROM_CHECKPOINT="$S1_RESUME_FROM_CHECKPOINT")
fi

s1_init_args=()
if [[ -n "$S1_INIT_LORA_FROM" ]]; then
  s1_init_args+=(INIT_LORA_FROM="$S1_INIT_LORA_FROM")
fi
if [[ -n "$INIT_DEPTH_RESIDUAL_FROM" ]]; then
  s1_init_args+=(INIT_DEPTH_RESIDUAL_FROM="$INIT_DEPTH_RESIDUAL_FROM")
fi
if [[ -n "$INIT_DEPTH_CROSS_ATTN_FROM" ]]; then
  s1_init_args+=(INIT_DEPTH_CROSS_ATTN_FROM="$INIT_DEPTH_CROSS_ATTN_FROM")
fi

if [[ "$RUN_STAGE1" == "1" ]]; then
  echo "=== Starting paired DOVE Stage 1 ==="
  if [[ "$RGBD" == "1" ]]; then
    env \
      DATA_ROOT="$DATA_ROOT" \
      MODEL_PATH="$MODEL_PATH" \
      OUTPUT_DIR="$S1_OUTPUT_DIR" \
      TRAIN_STEPS="$S1_TRAIN_STEPS" \
      VALIDATION_STEPS="$S1_VALIDATION_STEPS" \
      DO_VALIDATION="$DO_VALIDATION" \
      "${s1_resume_args[@]}" \
      USE_DEPTH_CONDITIONING=true \
      USE_DEPTH_RESIDUAL=false \
      USE_DEPTH_CROSS_ATTN=false \
      DEPTH_SCALE="$DEPTH_SCALE" \
      bash finetune/train_paired_dove_s1_conditioned.sh
  elif [[ "$DEPTH_RESIDUAL" == "1" ]]; then
    env \
      DATA_ROOT="$DATA_ROOT" \
      MODEL_PATH="$MODEL_PATH" \
      OUTPUT_DIR="$S1_OUTPUT_DIR" \
      TRAIN_STEPS="$S1_TRAIN_STEPS" \
      VALIDATION_STEPS="$S1_VALIDATION_STEPS" \
      DO_VALIDATION="$DO_VALIDATION" \
      "${s1_resume_args[@]}" \
      "${s1_init_args[@]}" \
      USE_DEPTH_CONDITIONING=false \
      USE_DEPTH_RESIDUAL=true \
      USE_DEPTH_CROSS_ATTN=false \
      DEPTH_SCALE="$DEPTH_SCALE" \
      DEPTH_DROPOUT="$DEPTH_DROPOUT" \
      DEPTH_FUSE_INIT="$DEPTH_FUSE_INIT" \
      DEPTH_RESIDUAL_HIDDEN="$DEPTH_RESIDUAL_HIDDEN" \
      bash finetune/train_paired_dove_s1_conditioned.sh
  elif [[ "$DEPTH_CROSS_ATTN" == "1" ]]; then
    env \
      DATA_ROOT="$DATA_ROOT" \
      MODEL_PATH="$MODEL_PATH" \
      OUTPUT_DIR="$S1_OUTPUT_DIR" \
      TRAIN_STEPS="$S1_TRAIN_STEPS" \
      VALIDATION_STEPS="$S1_VALIDATION_STEPS" \
      DO_VALIDATION="$DO_VALIDATION" \
      "${s1_resume_args[@]}" \
      "${s1_init_args[@]}" \
      USE_DEPTH_CONDITIONING=false \
      USE_DEPTH_RESIDUAL=false \
      USE_DEPTH_CROSS_ATTN=true \
      DEPTH_SCALE="$DEPTH_SCALE" \
      DEPTH_DROPOUT="$DEPTH_DROPOUT" \
      DEPTH_CROSS_TOKENS="$DEPTH_CROSS_TOKENS" \
      DEPTH_CROSS_HIDDEN="$DEPTH_CROSS_HIDDEN" \
      DEPTH_CROSS_SCALE_INIT="$DEPTH_CROSS_SCALE_INIT" \
      DEPTH_CROSS_WINDOW="$DEPTH_CROSS_WINDOW" \
      DEPTH_CROSS_SUBPATCH="$DEPTH_CROSS_SUBPATCH" \
      DEPTH_CROSS_RAW="$DEPTH_CROSS_RAW" \
      DEPTH_AT_HR="$DEPTH_AT_HR" \
      MOTION_AT_HR="$MOTION_AT_HR" \
      DEPTH_SPLIT_NAME="$DEPTH_SPLIT_NAME" \
      VALIDATION_DEPTH_MANIFEST="splits/val_${DEPTH_SPLIT_NAME}.txt" \
      USE_MOTION_CONDITIONING="$USE_MOTION_CONDITIONING" \
      MOTION_SCALE="$MOTION_SCALE" \
      MOTION_DROPOUT="$MOTION_DROPOUT" \
      MOTION_CROSS_SCALE_INIT="$MOTION_CROSS_SCALE_INIT" \
      SR_SCALE="${SR_SCALE:-4}" \
      ENABLE_TILING="${ENABLE_TILING:-true}" \
      BATCH_SIZE="${BATCH_SIZE:-2}" \
      GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}" \
      bash finetune/train_paired_dove_s1_conditioned.sh
  elif [[ "$MOTION" == "1" ]]; then
    env \
      DATA_ROOT="$DATA_ROOT" \
      MODEL_PATH="$MODEL_PATH" \
      OUTPUT_DIR="$S1_OUTPUT_DIR" \
      TRAIN_STEPS="$S1_TRAIN_STEPS" \
      VALIDATION_STEPS="$S1_VALIDATION_STEPS" \
      DO_VALIDATION="$DO_VALIDATION" \
      "${s1_resume_args[@]}" \
      "${s1_init_args[@]}" \
      USE_DEPTH_CONDITIONING=false \
      USE_DEPTH_RESIDUAL=false \
      USE_DEPTH_CROSS_ATTN=false \
      USE_MOTION_CONDITIONING=true \
      MOTION_SCALE="$MOTION_SCALE" \
      MOTION_DROPOUT="$MOTION_DROPOUT" \
      MOTION_CROSS_SCALE_INIT="$MOTION_CROSS_SCALE_INIT" \
      DEPTH_CROSS_WINDOW="$DEPTH_CROSS_WINDOW" \
      DEPTH_CROSS_SUBPATCH="$DEPTH_CROSS_SUBPATCH" \
      DEPTH_CROSS_HIDDEN="$DEPTH_CROSS_HIDDEN" \
      MOTION_AT_HR="$MOTION_AT_HR" \
      SR_SCALE="${SR_SCALE:-4}" \
      bash finetune/train_paired_dove_s1_conditioned.sh
  else
    env \
      DATA_ROOT="$DATA_ROOT" \
      MODEL_PATH="$MODEL_PATH" \
      OUTPUT_DIR="$S1_OUTPUT_DIR" \
      TRAIN_STEPS="$S1_TRAIN_STEPS" \
      VALIDATION_STEPS="$S1_VALIDATION_STEPS" \
      DO_VALIDATION="$DO_VALIDATION" \
      SR_SCALE="${SR_SCALE:-4}" \
      "${s1_resume_args[@]}" \
      bash finetune/train_paired_dove_s1.sh
  fi
elif [[ "$RUN_STAGE1" != "0" ]]; then
  echo "RUN_STAGE1 must be 0 or 1, got: $RUN_STAGE1" >&2
  exit 2
else
  echo "=== Skipping Stage 1; using supplied checkpoint $S1_CHECKPOINT ==="
fi

if [[ ! -f "$S1_CHECKPOINT/pytorch_lora_weights.safetensors" ]]; then
  echo "Stage-1 LoRA checkpoint was not produced: $S1_CHECKPOINT" >&2
  exit 1
fi

s2_init_depth_args=()
if [[ "$DEPTH_RESIDUAL" == "1" ]]; then
  if [[ -f "$S1_CHECKPOINT/depth_residual.pt" ]]; then
    s2_init_depth_args+=(INIT_DEPTH_RESIDUAL_FROM="$S1_CHECKPOINT")
  elif [[ "$RUN_STAGE1" == "1" ]]; then
    echo "Stage-1 depth_residual.pt was not produced: $S1_CHECKPOINT" >&2
    exit 1
  else
    echo "No depth_residual.pt at $S1_CHECKPOINT; Stage 2 starts a fresh residual (fuse_init=$DEPTH_FUSE_INIT)."
  fi
fi
if [[ "$DEPTH_CROSS_ATTN" == "1" ]]; then
  if [[ -f "$S1_CHECKPOINT/depth_cross_attn.pt" ]]; then
    s2_init_depth_args+=(INIT_DEPTH_CROSS_ATTN_FROM="$S1_CHECKPOINT")
  elif [[ "$RUN_STAGE1" == "1" ]]; then
    echo "Stage-1 depth_cross_attn.pt was not produced: $S1_CHECKPOINT" >&2
    exit 1
  else
    echo "No depth_cross_attn.pt at $S1_CHECKPOINT; Stage 2 starts a fresh cross-attn."
  fi
fi
if [[ "$MOTION" == "1" ]]; then
  if [[ -f "$S1_CHECKPOINT/motion_cross_attn.pt" ]]; then
    export INIT_MOTION_CROSS_ATTN_FROM="$S1_CHECKPOINT"
  elif [[ "$RUN_STAGE1" == "1" ]]; then
    echo "Stage-1 motion_cross_attn.pt was not produced: $S1_CHECKPOINT" >&2
    exit 1
  else
    echo "No motion_cross_attn.pt at $S1_CHECKPOINT; Stage 2 starts a fresh motion branch."
  fi
fi

echo "=== Starting paired DOVE Stage 2 ==="

# Stage 1 always trains rank/alpha 64; Stage 2 must match when loading init_lora_from.
if [[ "$RGBD" == "1" ]]; then
  env \
    DATA_ROOT="$DATA_ROOT" \
    MODEL_PATH="$MODEL_PATH" \
    OUTPUT_DIR="$S2_OUTPUT_DIR" \
    INIT_LORA_FROM="$S1_CHECKPOINT" \
    TRAIN_STEPS="$S2_TRAIN_STEPS" \
    VALIDATION_STEPS="$S2_VALIDATION_STEPS" \
    DO_VALIDATION="$DO_VALIDATION" \
    USE_DEPTH_CONDITIONING=true \
    USE_DEPTH_RESIDUAL=false \
    USE_DEPTH_CROSS_ATTN=false \
    DEPTH_SCALE="$DEPTH_SCALE" \
    RANK=64 \
    LORA_ALPHA=64 \
    bash finetune/train_paired_dove_s2.sh
elif [[ "$DEPTH_RESIDUAL" == "1" ]]; then
  env \
    DATA_ROOT="$DATA_ROOT" \
    MODEL_PATH="$MODEL_PATH" \
    OUTPUT_DIR="$S2_OUTPUT_DIR" \
    INIT_LORA_FROM="$S1_CHECKPOINT" \
    "${s2_init_depth_args[@]}" \
    TRAIN_STEPS="$S2_TRAIN_STEPS" \
    VALIDATION_STEPS="$S2_VALIDATION_STEPS" \
    DO_VALIDATION="$DO_VALIDATION" \
    USE_DEPTH_CONDITIONING=false \
    USE_DEPTH_RESIDUAL=true \
    USE_DEPTH_CROSS_ATTN=false \
    DEPTH_SCALE="$DEPTH_SCALE" \
    DEPTH_DROPOUT="$DEPTH_DROPOUT" \
    DEPTH_FUSE_INIT="$DEPTH_FUSE_INIT" \
    DEPTH_RESIDUAL_HIDDEN="$DEPTH_RESIDUAL_HIDDEN" \
    RANK=64 \
    LORA_ALPHA=64 \
    bash finetune/train_paired_dove_s2.sh
elif [[ "$DEPTH_CROSS_ATTN" == "1" ]]; then
  env \
    DATA_ROOT="$DATA_ROOT" \
    MODEL_PATH="$MODEL_PATH" \
    OUTPUT_DIR="$S2_OUTPUT_DIR" \
    INIT_LORA_FROM="$S1_CHECKPOINT" \
    "${s2_init_depth_args[@]}" \
    TRAIN_STEPS="$S2_TRAIN_STEPS" \
    VALIDATION_STEPS="$S2_VALIDATION_STEPS" \
    DO_VALIDATION="$DO_VALIDATION" \
    USE_DEPTH_CONDITIONING=false \
    USE_DEPTH_RESIDUAL=false \
    USE_DEPTH_CROSS_ATTN=true \
    DEPTH_SCALE="$DEPTH_SCALE" \
    DEPTH_DROPOUT="$DEPTH_DROPOUT" \
    DEPTH_CROSS_TOKENS="$DEPTH_CROSS_TOKENS" \
    DEPTH_CROSS_HIDDEN="$DEPTH_CROSS_HIDDEN" \
      DEPTH_CROSS_SCALE_INIT="$DEPTH_CROSS_SCALE_INIT" \
      DEPTH_CROSS_WINDOW="$DEPTH_CROSS_WINDOW" \
      DEPTH_CROSS_SUBPATCH="$DEPTH_CROSS_SUBPATCH" \
      DEPTH_CROSS_RAW="$DEPTH_CROSS_RAW" \
      DEPTH_AT_HR="$DEPTH_AT_HR" \
      MOTION_AT_HR="$MOTION_AT_HR" \
      DEPTH_SPLIT_NAME="$DEPTH_SPLIT_NAME" \
      USE_MOTION_CONDITIONING="$USE_MOTION_CONDITIONING" \
      MOTION_SCALE="$MOTION_SCALE" \
      MOTION_DROPOUT="$MOTION_DROPOUT" \
      MOTION_CROSS_SCALE_INIT="$MOTION_CROSS_SCALE_INIT" \
      SR_SCALE="${SR_SCALE:-4}" \
      ENABLE_TILING="${ENABLE_TILING:-true}" \
      RANK=64 \
    LORA_ALPHA=64 \
    bash finetune/train_paired_dove_s2.sh
else
  env \
    DATA_ROOT="$DATA_ROOT" \
    MODEL_PATH="$MODEL_PATH" \
    OUTPUT_DIR="$S2_OUTPUT_DIR" \
    INIT_LORA_FROM="$S1_CHECKPOINT" \
    TRAIN_STEPS="$S2_TRAIN_STEPS" \
    VALIDATION_STEPS="$S2_VALIDATION_STEPS" \
    DO_VALIDATION="$DO_VALIDATION" \
    SR_SCALE="${SR_SCALE:-4}" \
    RANK=64 \
    LORA_ALPHA=64 \
    bash finetune/train_paired_dove_s2.sh
fi

echo "Stage 1 and Stage 2 training completed."
echo "Stage-1 checkpoint: $S1_CHECKPOINT"
echo "Stage-2 output: $S2_OUTPUT_DIR"
