# CIDER

**Causal Interactive Diffusion for Extreme Resolution**
Christina Zhang · Deep Learning PhD Track

CIDER reconstructs 960p game frames from a 120p video stream. At 8× magnification, the renderer supplies one RGB sample for every 64 output pixels. Thin geometry can disappear between samples as the camera moves. CIDER uses a one-step diffusion transformer to reconstruct missing detail from the current frame and cached information from earlier frames. It never needs to wait for a future frame.

## Implementation

| Stage | What the code does | Entry points |
| --- | --- | --- |
| Input projection | Maps low-resolution RGB directly onto the latent grid. | [Projector](finetune/models/dove/lr_latent_proj.py) · [Training](finetune/train_lr_latent_proj_cached.py) |
| Temporal context | Caches keys and values for up to eight previous frames and limits which frames each query can see. | [Frame stream](finetune/models/dove/frame_stream.py) · [Cache](finetune/models/dove/kv_cache.py) · [Causal attention](finetune/models/dove/causal_attention.py) |
| Game buffers | Conditions the transformer on renderer-provided geometry and motion. | [Depth](finetune/models/dove/depth_cross_attn.py) · [Motion](finetune/models/dove/motion_cross_attn.py) |
| Compression | Distills a 42-block teacher into a 12-block student, then removes three blocks based on validation quality. | [Distillation](finetune/models/dove/distill_s2_trainer.py) · [Pruning](tools/prune_layers.py) |
| Reconstruction | Decodes a single frame at a time and fine-tunes the model in pixel space. | [Decoder](finetune/models/dove/tae1f.py) · [Fine-tuning](finetune/models/dove/pixel_ft_trainer.py) |
| Evaluation | Runs streaming inference and measures reconstruction quality and latency. | [Inference](slurm/dove_sliding_window.py) · [Metrics](finetune/scripts/eval_metrics.py) · [Profiling](tools/profile_stream.py) |

## Check the implementation

This source release excludes gameplay recordings, training caches, model weights, and cluster job files. The following CPU example needs only Python and PyTorch. Run it from the repository root to check that the 8× projector produces one latent vector per input pixel. It uses random weights.

```bash
PYTHONPATH=finetune/models python - <<'PY'
import torch
from dove.lr_latent_proj import LRLatentProjection

project = LRLatentProjection().eval()
with torch.no_grad():
    latent = project(torch.rand(1, 3, 120, 212) * 2 - 1)
assert latent.shape == (1, 16, 120, 212)
print(tuple(latent.shape))
PY
```

## Training and evaluation

Full training and inference require a CUDA environment, the [DOVE base model](https://github.com/zhengchen1999/DOVE), and paired data. The experiment scripts assume paths relative to the repository root unless overridden. Some data preparation utilities use PowerShell under WSL.

```bash
python -m pip install -r requirements.txt
python -m pip install diffusers pyiqa
export REPO_ROOT="$PWD"
export MODEL_PATH="$PWD/pretrained_models/DOVE"
export DATA_ROOT="$PWD/data/dove_conditioned_960p_grid_x8"
```

1. Prepare aligned high- and low-resolution clips, the corresponding renderer buffers, and split manifests. See [RGB preparation](finetune/scripts/prepare_960p_from_native_rgb.py) and [depth and motion preparation](finetune/scripts/prepare_960p_depth_motion.py).
2. Train the [latent projector](finetune/train_lr_latent_proj_cached.py) on [cached targets](finetune/cache_lr_latent_targets.py). Set `LR_LATENT_PROJ` to the resulting checkpoint.
3. Use the [causal teacher](finetune/train_causal_band.sh), [distillation](finetune/train_distill.sh), and [pixel fine-tuning](finetune/train_pixel_ft.sh) launchers as experiment configurations. Set the checkpoint paths for each stage, including `DISTILL_TEACHER_DIR` for distillation.
4. For streaming evaluation, see [the inference arguments](slurm/dove_sliding_window.py). The causal path uses `--frame-stream --causal-attention --per-frame-latents --predict-frames 1 --condition-frames 8` with the trained weights. [The streaming check](tools/check_frame_stream.py) compares cached inference against recomputation.
