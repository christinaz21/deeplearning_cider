#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# P1 for x8 60p->480p on the PC: train-split cache (104 frames/video, 60x106 so it is small), then (a) fine-tune of the 960p projection and (b) from scratch, concurrently.
set -uo pipefail
cd $(pwd -P)
D=$(pwd -P)/data/scale_eval/x8_60p_480p; M=pretrained_models/DOVE; C=$D/cache/lr_latent_proj; OUT=checkpoints/pipeline-v2
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > logs/p1_480p_util.log & MON=$!
python -u finetune/cache_lr_latent_targets.py --data-root $D --model-path $M --output-dir $C --split train --frames-per-video 104 || exit 1
python -u finetune/train_lr_latent_proj_cached.py --data-root $D --model-path $M --cache-dir $C --output-dir $OUT/lr-latent-proj-480p-ft --steps 12000 --lr 3e-4 --warmup 200 --init $OUT/lr-latent-proj-v2/lr_latent_proj.pt --no-wandb --resume > logs/p1_480p_ft.log 2>&1 & A=$!
python -u finetune/train_lr_latent_proj_cached.py --data-root $D --model-path $M --cache-dir $C --output-dir $OUT/lr-latent-proj-480p-scratch --steps 20000 --no-wandb --resume > logs/p1_480p_scratch.log 2>&1 & B=$!
wait $A; echo "ft rc=$?"; wait $B; echo "scratch rc=$?"; kill $MON 2>/dev/null; echo CHAIN_DONE
