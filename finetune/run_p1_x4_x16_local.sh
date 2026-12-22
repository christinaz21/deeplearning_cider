#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# P1 for C (x4, 120p->480p, resample=down2) and D (x16, 60p->960p, resample=up2) on the PC: caches (concurrently), then warm-started training (concurrently).
# Warm start = the x8 960p projection adapted by LRLatentProjection.load_init (exact: down2 == x8 net on the 2x2-averaged input, up2 == nearest-upsampled x8 output).
set -uo pipefail
cd $(pwd -P)
E=$(pwd -P)/data/scale_eval; M=pretrained_models/DOVE; OUT=checkpoints/pipeline-v2; INIT=$OUT/lr-latent-proj-v2/lr_latent_proj.pt
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > logs/p1_x4_x16_util.log & MON=$!
cache() { for sp in "val 8" "train $3"; do set -- $1 $2 $3 $sp; python -u finetune/cache_lr_latent_targets.py --data-root $E/$1 --model-path $M --output-dir $E/$1/cache/lr_latent_proj --split $4 --frames-per-video $5 --upscale $2 || return 1; done; }
cache x4_120p_480p 4 52 > logs/p1_x4_cache.log 2>&1 & A=$!
cache x16_60p_960p 16 26 > logs/p1_x16_cache.log 2>&1 & B=$!
wait $A; echo "x4 cache rc=$?"; wait $B; echo "x16 cache rc=$?"
train() { python -u finetune/train_lr_latent_proj_cached.py --data-root $E/$1 --model-path $M --cache-dir $E/$1/cache/lr_latent_proj --output-dir $OUT/$2 --resample $3 --init $INIT --steps 12000 --batch-size 32 --lr 3e-4 --warmup 200 --no-wandb --resume; }
train x4_120p_480p lr-latent-proj-x4 down2 > logs/p1_x4_train.log 2>&1 & C=$!
train x16_60p_960p lr-latent-proj-x16 up2 > logs/p1_x16_train.log 2>&1 & D=$!
wait $C; echo "x4 train rc=$?"; wait $D; echo "x16 train rc=$?"; kill $MON 2>/dev/null; echo CHAIN_DONE
