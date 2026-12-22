"""Cache (LR frame, teacher latent) pairs for training LRLatentProjection on full frames.

Teacher = the exact inference path of slurm/dove_sliding_window.py run_window_per_frame: replicate-pad to /16,
bilinear xS, /255*2-1, VAE encode with slicing + tiling at the diffusers defaults, posterior mean * scaling_factor.
One shard per video: output-dir/<split>/<stem>.pt with uint8 LR frames and fp16 latents. Resumable (existing shards
are skipped; shards are written atomically).

Example:
    python finetune/cache_lr_latent_targets.py --data-root $DATA_ROOT --model-path pretrained_models/DOVE \
        --split train --frames-per-video 26
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

torch.cuda.init()  # CUDA must be initialised BEFORE `import decord` (decord's bundled libs segfault the later cudaInit on driver 610 nodes)
import decord  # noqa: E402
from diffusers import AutoencoderKLCogVideoX  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.train_lr_latent_proj import teacher_latent  # noqa: E402

decord.bridge.set_bridge("torch")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True, help="DOVE dir containing vae/")
    p.add_argument("--split", choices=["train", "val", "test"], required=True)
    p.add_argument("--frames-per-video", type=int, required=True)
    p.add_argument("--output-dir", type=Path, default=None, help="default: DATA_ROOT/cache/lr_latent_proj")
    p.add_argument("--upscale", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-videos", type=int, default=0, help="0 = all (for smoke tests)")
    return p.parse_args()


def pick_indices(n_frames: int, k: int, rng: random.Random) -> list[int]:
    """Stratified random: one frame from each of k equal spans, so frames spread over the whole clip."""
    return [rng.randrange(i * n_frames // k, max(i * n_frames // k + 1, (i + 1) * n_frames // k)) for i in range(k)]


def main() -> None:
    args = parse_args()
    out_dir = (args.output_dir or args.data_root / "cache" / "lr_latent_proj") / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = [l.strip() for l in (args.data_root / f"splits/{args.split}_lq.txt").read_text().splitlines() if l.strip()]
    if args.limit_videos:
        manifest = manifest[: args.limit_videos]

    vae = AutoencoderKLCogVideoX.from_pretrained(args.model_path / "vae", torch_dtype=torch.bfloat16).cuda().eval()
    vae.requires_grad_(False)
    vae.enable_slicing()  # same as inference
    vae.enable_tiling()
    meta = {"upscale": args.upscale, "target": "mode", "scaling_factor": vae.config.scaling_factor,
            "tiling": "diffusers default (inference path)", "frames_per_video": args.frames_per_video, "seed": args.seed}
    (out_dir / ("meta.json" if args.seed == 0 else f"meta_s{args.seed}.json")).write_text(json.dumps(meta, indent=2))

    done = skipped = 0
    t_start = time.time()
    for v, rel in enumerate(manifest):
        src = args.data_root / rel
        # seed 0 keeps the plain name; extra passes (other seeds) sit beside it and the trainer loads every *.pt
        shard = out_dir / (f"{src.stem}.pt" if args.seed == 0 else f"{src.stem}.s{args.seed}.pt")
        if shard.is_file():
            skipped += 1
            continue
        vr = decord.VideoReader(src.as_posix())
        idx = pick_indices(len(vr), args.frames_per_video, random.Random(f"{args.seed}/{src.stem}"))
        lr = vr.get_batch(idx).permute(0, 3, 1, 2).contiguous().cpu()  # [K,3,h,w] uint8
        del vr
        latents = []
        for chunk in lr.split(args.batch_size):
            latents.append(teacher_latent(vae, chunk.cuda(), args.upscale, "mode").half().cpu())
        latent = torch.cat(latents)
        assert latent.shape[-2:] == (lr.shape[-2] * args.upscale // 8, lr.shape[-1] * args.upscale // 8), (latent.shape, lr.shape)
        tmp = shard.with_suffix(".tmp")
        torch.save({"lr": lr, "latent": latent, "indices": idx, "video": src.name}, tmp)
        tmp.replace(shard)
        done += 1
        elapsed = time.time() - t_start
        remaining = (len(manifest) - v - 1) * elapsed / done
        print(f"[{v + 1}/{len(manifest)}] {src.stem} {len(idx)} frames  {elapsed / done:.0f}s/video  "
              f"eta {remaining / 60:.0f} min", flush=True)
    print(f"done: {done} new, {skipped} already cached, in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
