"""Fine-tune the CogVideoX tiny VAE decoder (TAEHV `taecvx`) to decode single per-frame DOVE latents.

The per-frame stream decodes ONE latent frame -> ONE pixel frame (stock VAE: ~2.7 s uncompiled, 0.66 s compiled at 960x1696; the
off-the-shelf TAE is ~25x faster but only ~33 dB vs ~42.7 dB for the stock decode of the same latent). Here the TAE decoder
is fine-tuned so that decode(latent of HQ frame) ~= HQ frame, on exactly the inference path (T=1 latent, 4 raw frames, keep the last).

Data: random HQ crops (cached once as uint8 shards, one per video). Latents: stock VAE encode of the crop, posterior mean
(no scaling; TAE takes the raw VAE latent, i.e. the DiT latent divided by scaling_factor). Optional `--latent-noise` adds Gaussian noise
(in units of the per-channel latent std) to mimic DiT prediction error. Loss: L1 + w * LPIPS. Val: full frames of val videos with the
tiled stock encode, PSNR/LPIPS of TAE decode vs HQ, next to the stock decode as reference.

    python finetune/train_tae_decoder.py --data-root $DATA_ROOT --model-path pretrained_models/DOVE \
        --tae-dir $TAE_DIR --output-dir $OUT
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLCogVideoX

import decord  # must come AFTER torch: importing decord first segfaults CUDA init on the Torch cluster

decord.bridge.set_bridge("torch")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True, help="DOVE dir containing vae/")
    p.add_argument("--tae-dir", type=Path, required=True, help="dir with taehv.py and taecvx.pth")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None, help="default: output-dir/../tae_crop_cache")
    p.add_argument("--frames-per-video", type=int, default=12)
    p.add_argument("--crops-per-frame", type=int, default=6)
    p.add_argument("--crop", type=int, default=384, help="multiple of 16")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--lpips-weight", type=float, default=0.2)
    p.add_argument("--latent-noise", type=float, default=0.0, help="Gaussian noise std, relative to latent std (aug)")
    p.add_argument("--val-videos", type=int, default=7)
    p.add_argument("--val-frames", type=int, default=3, help="frames per val video")
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--limit-videos", type=int, default=0)
    return p.parse_args()


def read_manifest(root: Path, split: str) -> list[Path]:
    lines = [l.strip() for l in (root / f"splits/{split}_hq.txt").read_text().splitlines() if l.strip()]
    return [root / l for l in lines]


def build_cache(args, videos: list[Path], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(videos):
        shard = cache_dir / f"{src.stem}.pt"
        if shard.is_file():
            continue
        rng = random.Random(f"{args.seed}/{src.stem}")
        vr = decord.VideoReader(src.as_posix())
        n = len(vr)
        k = args.frames_per_video
        idx = [rng.randrange(j * n // k, max(j * n // k + 1, (j + 1) * n // k)) for j in range(k)]
        frames = vr.get_batch(idx).permute(0, 3, 1, 2).contiguous()  # [k,3,H,W] uint8
        h, w = frames.shape[-2:]
        crops = []
        for f in frames:
            for _ in range(args.crops_per_frame):
                y, x = rng.randrange(0, h - args.crop + 1), rng.randrange(0, w - args.crop + 1)
                crops.append(f[:, y:y + args.crop, x:x + args.crop])
        tmp = shard.with_suffix(".tmp")
        torch.save(torch.stack(crops), tmp)
        tmp.rename(shard)
        print(f"[cache] {i + 1}/{len(videos)} {src.stem}: {len(crops)} crops", flush=True)


def load_tae(tae_dir: Path, device, dtype=torch.float32):
    sys.path.insert(0, str(tae_dir))
    from taehv import TAEHV, apply_model_with_memblocks  # noqa: E402

    tae = TAEHV(str(tae_dir / "taecvx.pth")).to(device, dtype)
    return tae, apply_model_with_memblocks


def tae_decode_single(tae, apply_fn, z: torch.Tensor) -> torch.Tensor:
    """z [B,16,h,w] raw VAE latent -> [B,3,H,W] in ~[0,1], NOT clamped (the stock path keeps the last of the 4 raw frames)."""
    out = apply_fn(tae.decoder, z.unsqueeze(1), True, False)  # [B,4,3,H,W]
    return out[:, tae.frames_to_trim:][:, 0]  # patch_size=1, so no pixel-shuffle; clamp only at eval


@torch.no_grad()
def stock_encode(vae, x01: torch.Tensor) -> torch.Tensor:
    """x01 [B,3,H,W] in [0,1] -> raw latent mean [B,16,H/8,W/8] (single-frame encode, as in the per-frame path)."""
    return vae.encode((x01 * 2 - 1).unsqueeze(2).to(vae.dtype)).latent_dist.mode().squeeze(2)


def psnr01(a, b):
    return (-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).flatten(1).mean(1))).mean().item()


def main() -> None:
    args = parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or args.output_dir.parent / "tae_crop_cache"
    train_videos = read_manifest(args.data_root, "train")
    val_videos = read_manifest(args.data_root, "val")[: args.val_videos]
    if args.limit_videos:
        train_videos = train_videos[: args.limit_videos]
    build_cache(args, train_videos, cache_dir)
    if args.cache_only:
        return
    crops = torch.cat([torch.load(cache_dir / f"{v.stem}.pt") for v in train_videos])  # uint8 [N,3,c,c]
    print(f"[data] {len(crops)} train crops {tuple(crops.shape[1:])}", flush=True)
    crops = crops.to(dev)

    vae = AutoencoderKLCogVideoX.from_pretrained(args.model_path / "vae", torch_dtype=torch.bfloat16).to(dev).eval()
    vae.requires_grad_(False)
    vae.enable_slicing()
    vae.enable_tiling()
    tae, apply_fn = load_tae(args.tae_dir, dev)
    tae.encoder.requires_grad_(False)
    params = [p for p in tae.decoder.parameters()]
    for p in params:
        p.requires_grad_(True)
    print(f"[model] decoder params {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)

    import pyiqa

    lpips_fn = pyiqa.create_metric("lpips", device=dev, as_loss=True)  # same implementation as eval_metrics.py; as_loss=True is REQUIRED for gradients (default runs under no_grad)
    lpips_fn.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))

    # val frames: fixed, full resolution; stock tiled encode once
    val_set = []
    for v in val_videos:
        vr = decord.VideoReader(v.as_posix())
        n = len(vr)
        for j in range(args.val_frames):
            fr = vr[(j + 1) * n // (args.val_frames + 1)].permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
            val_set.append((fr, stock_encode(vae, fr).float()))
        del vr

    @torch.no_grad()
    def validate(step: int) -> dict:
        tae.eval()
        ps, lp, ref_ps = [], [], []
        for fr, z in val_set:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = tae_decode_single(tae, apply_fn, z).float().clamp(0, 1)
            ps.append(psnr01(out, fr))
            lp.append(lpips_fn(out, fr).mean().item())
            if step == 0:
                ref = ((vae.decode(z.unsqueeze(2).to(vae.dtype)).sample[:, :, 0].float() + 1) / 2).clamp(0, 1)
                ref_ps.append(psnr01(ref, fr))
        tae.train()
        res = {"val_psnr": sum(ps) / len(ps), "val_lpips": sum(lp) / len(lp)}
        if ref_ps:
            res["stock_vae_psnr"] = sum(ref_ps) / len(ref_ps)
        return res

    log = open(args.output_dir / "log.jsonl", "a")

    def emit(d: dict) -> None:
        print(json.dumps(d), flush=True)
        log.write(json.dumps(d) + "\n"); log.flush()

    emit({"step": 0, **validate(0)})
    lat_std = None
    tae.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(crops), (args.batch_size,), device=dev)
        x = crops[idx].float().div(255)
        if torch.rand(()) < 0.5:
            x = x.flip(-1)
        z = stock_encode(vae, x).float()
        if args.latent_noise > 0:
            lat_std = z.std() if lat_std is None else lat_std
            z = z + torch.randn_like(z) * lat_std * args.latent_noise * torch.rand(z.shape[0], 1, 1, 1, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = tae_decode_single(tae, apply_fn, z)
        out = out.float()
        l1 = F.l1_loss(out, x)
        lp = lpips_fn(out.clamp(0, 1), x).mean() if args.lpips_weight > 0 else out.new_zeros(())
        loss = l1 + args.lpips_weight * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % args.log_every == 0:
            emit({"step": step, "loss": loss.item(), "l1": l1.item(), "lpips": lp.item(), "lr": sched.get_last_lr()[0],
                  "s_per_step": (time.time() - t0) / step})
        if step % args.val_every == 0 or step == args.steps:
            emit({"step": step, **validate(step)})
        if step % args.save_every == 0 or step == args.steps:
            torch.save({k: v.cpu() for k, v in tae.state_dict().items()}, args.output_dir / f"taecvx_ft_step{step}.pth")
            torch.save({k: v.cpu() for k, v in tae.state_dict().items()}, args.output_dir / "taecvx_ft_last.pth")


if __name__ == "__main__":
    main()
