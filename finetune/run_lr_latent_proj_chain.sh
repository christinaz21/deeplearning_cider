#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Build a ~20k-frame teacher cache (one stratified pass: FRAMES_PER_VIDEO=104 frames per train video, plus a small
# val set), then train the LR->latent projection on it. Idempotent: rerun after any interruption and it skips
# finished shards and resumes training from train_state.pt.
#
#   tmux new -s lrchain 'bash finetune/run_lr_latent_proj_chain.sh'
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n 65536

DATA_ROOT="${DATA_ROOT:-$(pwd -P)/data/dove_conditioned_960p_grid_x8}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/pretrained_models/DOVE}"
FRAMES_PER_VIDEO="${FRAMES_PER_VIDEO:-104}"
VAL_FRAMES_PER_VIDEO="${VAL_FRAMES_PER_VIDEO:-8}"
CACHE_DIR="${CACHE_DIR:-$DATA_ROOT/cache/lr_latent_proj_fpv${FRAMES_PER_VIDEO}}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/checkpoints/lr-latent-proj-cached-fpv${FRAMES_PER_VIDEO}}"
STEPS="${STEPS:-20000}"
mkdir -p logs "$OUTPUT_DIR"

{
  echo "== chain start $(date) =="
  cache=(python -u finetune/cache_lr_latent_targets.py --data-root "$DATA_ROOT" --model-path "$MODEL_PATH"
         --output-dir "$CACHE_DIR")
  "${cache[@]}" --split val --frames-per-video "$VAL_FRAMES_PER_VIDEO"
  "${cache[@]}" --split train --frames-per-video "$FRAMES_PER_VIDEO"
  echo "== cache complete $(date); training =="
  python -u finetune/train_lr_latent_proj_cached.py --data-root "$DATA_ROOT" --model-path "$MODEL_PATH" \
    --cache-dir "$CACHE_DIR" --output-dir "$OUTPUT_DIR" --steps "$STEPS" \
    --wandb-name "lr-latent-proj-cached-fpv${FRAMES_PER_VIDEO}" --resume
  echo "== CHAIN_DONE $(date) =="
} 2>&1 | tee -a logs/lr_latent_proj_chain.log
