"""Score a trained LR->latent projection on a cached val set (cache_lr_latent_targets.py output) of another scale.
  python tools/eval_p1_scale.py --cache-dir D/cache/lr_latent_proj --proj lr_latent_proj.pt --model-path pretrained_models/DOVE [--decode-frames 64]
Prints latent MSE (all/inner/edge8) and decoded PSNR vs the teacher latents, the same numbers as the P1 training log."""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace
import torch
from diffusers import AutoencoderKLCogVideoX
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove.lr_latent_proj import load_lr_latent_proj
from finetune.train_lr_latent_proj_cached import load_cache, validate
ap = argparse.ArgumentParser(); ap.add_argument("--cache-dir", type=Path, required=True); ap.add_argument("--proj", type=Path, required=True)
ap.add_argument("--model-path", type=Path, required=True); ap.add_argument("--decode-frames", type=int, default=64); a = ap.parse_args()
dev = torch.device("cuda"); lr, lat = load_cache(a.cache_dir, "val", dev); print("val frames", len(lr), "LR", tuple(lr.shape[-2:]), "latent", tuple(lat.shape[-2:]))
vae = AutoencoderKLCogVideoX.from_pretrained(a.model_path / "vae", torch_dtype=torch.bfloat16).to(dev).eval(); vae.enable_tiling(); vae.enable_slicing()
model = load_lr_latent_proj(a.proj, dev)
print({k: round(v, 5) for k, v in validate(model, vae, lr, lat, SimpleNamespace(val_decode_frames=a.decode_frames)).items()})
