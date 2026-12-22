#!/usr/bin/env bash
# Resume paired DOVE stage-2 LoRA training and continue the same W&B run.
#
# Example:
#   RESUME_FROM_CHECKPOINT=checkpoint/Cyberpunk-DOVE/checkpoint-500 \
#   TRAIN_STEPS=1000 \
#   WANDB_RUN_ID=abc123 \
#   WANDB_PROJECT=my-project \
#   bash finetune/resume_paired_dove_s2.sh
#
# TRAIN_STEPS is the desired FINAL global step, not the number of extra steps.

set -euo pipefail

RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
TRAIN_STEPS="${TRAIN_STEPS:-}"
WANDB_RUN_ID="${WANDB_RUN_ID:-}"

if [[ -z "$RESUME_FROM_CHECKPOINT" ]]; then
  echo "Set RESUME_FROM_CHECKPOINT to an existing checkpoint-N directory." >&2
  exit 2
fi

if [[ ! -d "$RESUME_FROM_CHECKPOINT" ]]; then
  echo "Checkpoint directory does not exist: $RESUME_FROM_CHECKPOINT" >&2
  exit 2
fi

if [[ -z "$TRAIN_STEPS" ]]; then
  echo "Set TRAIN_STEPS to the final global step (it must exceed the checkpoint step)." >&2
  exit 2
fi

if [[ -z "$WANDB_RUN_ID" ]]; then
  echo "Set WANDB_RUN_ID to the existing W&B run ID (the URL's /runs/<id> value)." >&2
  exit 2
fi

# The original output directory is normally the parent of checkpoint-N.  An
# explicit OUTPUT_DIR is still honored if you need a different location.
export OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "$RESUME_FROM_CHECKPOINT")}"
export RESUME_FROM_CHECKPOINT
export TRAIN_STEPS
export WANDB_RUN_ID
export WANDB_RESUME="${WANDB_RESUME:-must}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/train_paired_dove_s2.sh"
