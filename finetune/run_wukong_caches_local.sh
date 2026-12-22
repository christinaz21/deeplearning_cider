#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Wukong (A only, 120p->960p): wait for the pull, then P1 projector cache (val + train seed 0/1) and TAE crops + encode. Log: logs/wukong_chain.log
set -uo pipefail
cd $(pwd -P)
W=$(pwd -P)/data/wukong_local; M=pretrained_models/DOVE; TAE=$(pwd -P)/third_party/taehv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4; ulimit -n 65536
log() { echo "== $(date +%F_%T) $*"; }
until grep -q PULL_DONE logs/wukong_pull.log; do sleep 60; done; log "pull done: HQ $(ls $W/videos/HQ | wc -l) LQ $(ls $W/videos/LQ-grid-x8 | wc -l)"
log "P1 cache val + train seed0"
python -u finetune/cache_lr_latent_targets.py --data-root $W --model-path $M --output-dir $W/cache/lr_latent_proj --split val --frames-per-video 8 --upscale 8 --seed 0 || log "val FAILED"
python -u finetune/cache_lr_latent_targets.py --data-root $W --model-path $M --output-dir $W/cache/lr_latent_proj --split train --frames-per-video 52 --upscale 8 --seed 0 || log "train FAILED"
log "TAE crops"
python -u finetune/train_tae1f_hq.py --data-root $W --model-path $M --tae-dir $TAE --out results/pipeline/_tmp_out/tae_wukong --cache-dir $W/cache/tae1f_hq --crops-only || log "crops FAILED"
log "TAE encode"
python -u finetune/train_tae1f_hq.py --data-root $W --model-path $M --tae-dir $TAE --out results/pipeline/_tmp_out/tae_wukong --cache-dir $W/cache/tae1f_hq --cache-only || log "encode FAILED"
log "P1 cache train seed1"
python -u finetune/cache_lr_latent_targets.py --data-root $W --model-path $M --output-dir $W/cache/lr_latent_proj --split train --frames-per-video 52 --upscale 8 --seed 1 || log "seed1 FAILED"
log "WUKONG CACHES DONE"
