#!/usr/bin/env bash
# Public release: replaced machine-specific paths with portable defaults.
# Local (PC) version of slurm/p0_p1_p1b.s: P1 teacher-latent cache -> P1b latent encode -> P1 + P1b training concurrently on one GPU.
# Data root needs splits/ and videos/LQ-grid-x8 (P1) plus cache/tae1f_hq/crops (P1b, built by slurm/p1b_crops.s or --crops-only).
# Idempotent: rerun after an interruption (finished shards are skipped, P1 resumes from train_state.pt).
set -uo pipefail

P=$(pwd -P); cd $P
D="${DATA_ROOT:-$(pwd -P)/data/multiscene_local}"
M=$P/pretrained_models/DOVE; TAE=$(pwd -P)/third_party/taehv
FPV="${P1_FPV:-52}"; OUT="${OUT:-$P/checkpoints/pipeline-v2}"; C=$D/cache/lr_latent_proj_fpv$FPV
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4; ulimit -n 65536
mkdir -p $OUT logs
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 > logs/p1_p1b_util.log & MON=$!
echo "== P1 cache $(date)"
for sp in "val 8" "train $FPV"; do set -- $sp
  python -u finetune/cache_lr_latent_targets.py --data-root $D --model-path $M --output-dir $C --split $1 --frames-per-video $2 || exit 1
done
echo "== P1b encode $(date)"
python -u finetune/train_tae1f_hq.py --data-root $D --model-path $M --tae-dir $TAE --out $OUT/tae1f-hq-v1 --cache-dir $D/cache/tae1f_hq --cache-only || exit 1
echo "== P1 + P1b training $(date)"
python -u finetune/train_lr_latent_proj_cached.py --data-root $D --model-path $M --cache-dir $C --output-dir $OUT/lr-latent-proj-v2 --steps "${P1_STEPS:-20000}" --no-wandb --resume > logs/p1_train.log 2>&1 & A=$!
python -u finetune/train_tae1f_hq.py --data-root $D --model-path $M --tae-dir $TAE --out $OUT/tae1f-hq-v1 --cache-dir $D/cache/tae1f_hq --steps "${P1B_STEPS:-6000}" --bs "${P1B_BS:-16}" > logs/p1b_train.log 2>&1 & B=$!
wait $A; echo "P1 rc=$?"; wait $B; echo "P1b rc=$?"
kill $MON 2>/dev/null; echo "== CHAIN_DONE $(date)"
