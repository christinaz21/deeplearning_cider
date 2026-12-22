"""Train LRLatentProjection to match VAE.encode(bilinear_xS(lr)) per frame.

Teacher (frozen, same recipe as slurm/dove_sliding_window.py prepare_window/run_window_per_frame):
    lr uint8 [0,255] -> bilinear xS (fp32, align_corners=False) -> /255*2-1 -> vae.encode(T=1)
    -> posterior mean (or sample) * scaling_factor
Student sees the normalized LR frame directly and predicts the same latent.

Example:
    python finetune/train_lr_latent_proj.py \
        --data-root $DATA_ROOT --model-path pretrained_models/DOVE --output-dir checkpoints/lr-latent-proj
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
import uuid
from pathlib import Path

import decord
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLCogVideoX
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove.lr_latent_proj import LRLatentProjection, save_lr_latent_proj  # noqa: E402

decord.bridge.set_bridge("torch")

TEACHER_MICROBATCH = 4


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True, help="DOVE dir containing vae/")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-manifest", default="splits/train_lq.txt")
    p.add_argument("--val-manifest", default="splits/val_lq.txt")
    p.add_argument("--upscale", type=int, default=8)
    p.add_argument("--crop", type=int, default=96, help="LR crop size (square)")
    # Keep 0: the teacher encodes each crop standalone, so crop edges are valid frame-edge targets. Dropping a
    # border leaves the model unsupervised exactly where full frames have their edges (error ~1000x worse there).
    p.add_argument("--border", type=int, default=0, help="latent px dropped per side in the train loss")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 1])
    p.add_argument("--target", choices=["mode", "sample"], default="mode")
    p.add_argument("--mse-weight", type=float, default=1.0)
    p.add_argument("--l1-weight", type=float, default=1.0)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-frames", type=int, default=2, help="frames per val video")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--measure-posterior", action="store_true", help="print posterior std vs latent std and exit")
    p.add_argument("--wandb-project", default="dove-lr-latent-proj")
    p.add_argument("--wandb-name", default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--resume", action="store_true", help="continue from output-dir/train_state.pt (and the same wandb run)")
    return p.parse_args()


class LRFrameDataset(Dataset):
    """Random LR frame crops from the LQ videos, uint8 [3,crop,crop]; crop<=0 returns full frames."""

    def __init__(self, root: Path, manifest: str, crop: int, length: int, frames_per_video: int | None = None):
        lines = (root / manifest).read_text().splitlines()
        self.paths = [root / l.strip() for l in lines if l.strip()]
        self.crop, self.length, self.frames_per_video = crop, length, frames_per_video

    def __len__(self) -> int:
        return self.length if self.frames_per_video is None else len(self.paths) * self.frames_per_video

    def __getitem__(self, index: int) -> torch.Tensor:
        if self.frames_per_video is None:
            path, rng = random.choice(self.paths), random
        else:
            path = self.paths[index // self.frames_per_video]
            rng = random.Random(index)  # fixed val frames
        reader = decord.VideoReader(path.as_posix())
        try:
            frame = reader[rng.randrange(len(reader))].clone()  # [H,W,3] uint8
        finally:
            del reader
        frame = frame.permute(2, 0, 1)
        if self.crop > 0:
            _, h, w = frame.shape
            top, left = rng.randrange(h - self.crop + 1), rng.randrange(w - self.crop + 1)
            frame = frame[:, top:top + self.crop, left:left + self.crop]
        return frame.contiguous()


@torch.no_grad()
def teacher_latent(vae, lr_uint8: torch.Tensor, upscale: int, target: str) -> torch.Tensor:
    """Teacher recipe from dove_sliding_window.py (replicate-pad to /16 happens before the upscale there)."""
    x = lr_uint8.float()
    h, w = x.shape[-2:]
    pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    x = F.interpolate(x, size=(x.shape[-2] * upscale, x.shape[-1] * upscale), mode="bilinear", align_corners=False)
    x = x.div(255.0).mul(2.0).sub(1.0).unsqueeze(2).to(vae.dtype)  # [B,3,1,H,W]
    zs = []
    # CogVideoXSafeConv3d splits inputs >2GB along time, which fails for T=1; <=4 frames of 768^2 stays under.
    for chunk in x.split(TEACHER_MICROBATCH):
        dist = vae.encode(chunk).latent_dist
        zs.append(dist.mode() if target == "mode" else dist.sample())
    z = (torch.cat(zs) * vae.config.scaling_factor).squeeze(2).float()
    return z[..., : h * upscale // 8, : w * upscale // 8]


def student_input(lr_uint8: torch.Tensor) -> torch.Tensor:
    return lr_uint8.float().div(255.0).mul(2.0).sub(1.0)


def psnr(mse: torch.Tensor, peak: float) -> float:
    return float(10.0 * torch.log10(peak**2 / mse.clamp_min(1e-12)))


@torch.no_grad()
def measure_posterior(vae, loader, args, device) -> None:
    stds, zstds = [], []
    for i, lr in enumerate(loader):
        if i >= 8:
            break
        x = F.interpolate(lr.to(device).float(), scale_factor=args.upscale, mode="bilinear", align_corners=False)
        x = x.div(255.0).mul(2.0).sub(1.0).unsqueeze(2).to(vae.dtype)
        dist = vae.encode(x).latent_dist
        stds.append(dist.std.float().mean().item() * vae.config.scaling_factor)
        zstds.append((dist.mode() * vae.config.scaling_factor).float().std().item())
    print(f"posterior std (scaled) {sum(stds)/len(stds):.4f} vs latent std {sum(zstds)/len(zstds):.4f}")


@torch.no_grad()
def validate(model, vae, loader, args, device) -> dict[str, float]:
    model.eval()
    # Full 960p frames need VAE tiling (as at inference); train-time crops are encoded untiled.
    vae.enable_tiling()
    se_lat = se_img = se_edge = se_inner = n = 0.0
    for lr in loader:
        lr = lr.to(device)
        if lr.shape[0] != 1:
            raise ValueError("validation expects full frames at batch size 1")
        z_t = teacher_latent(vae, lr, args.upscale, args.target)
        h, w = lr.shape[-2:]
        x = student_input(lr)
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        z_s = model(x)[..., :h, :w]
        se_lat += F.mse_loss(z_s, z_t).item()
        err = (z_s - z_t).pow(2).mean(1)[0]
        ring = torch.zeros_like(err, dtype=torch.bool)
        ring[:8] = ring[-8:] = True
        ring[:, :8] = ring[:, -8:] = True
        se_edge += err[ring].mean().item()
        se_inner += err[~ring].mean().item()
        # decoded-image agreement between student and teacher latents
        scale = vae.config.scaling_factor
        dec = lambda z: vae.decode((z.to(vae.dtype) / scale).unsqueeze(2)).sample.squeeze(2).float().clamp(-1, 1)
        se_img += F.mse_loss(dec(z_s), dec(z_t)).item()
        n += 1
    vae.disable_tiling()
    model.train()
    return {
        "val_latent_mse": se_lat / n,
        "val_latent_mse_inner": se_inner / n,
        "val_latent_mse_edge8": se_edge / n,
        "val_latent_psnr": psnr(torch.tensor(se_lat / n), peak=float(z_t.abs().amax())),
        "val_decoded_psnr_vs_teacher": psnr(torch.tensor(se_img / n), peak=2.0),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    vae = AutoencoderKLCogVideoX.from_pretrained(args.model_path / "vae", torch_dtype=torch.bfloat16).to(device).eval()
    vae.requires_grad_(False)
    vae.disable_tiling()  # targets are untiled
    print(f"VAE scale {vae.config.scaling_factor}, spatial downsample {2 ** (len(vae.config.block_out_channels) - 1)}")
    if 2 ** (len(vae.config.block_out_channels) - 1) != args.upscale:
        raise ValueError("--upscale must equal the VAE spatial downsample for a same-grid latent")

    train_ds = LRFrameDataset(args.data_root, args.train_manifest, args.crop, length=10**9)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.workers, drop_last=True,
                              persistent_workers=args.workers > 0)  # torch seeds python `random` per worker
    val_ds = LRFrameDataset(args.data_root, args.val_manifest, 0, 0, frames_per_video=args.val_frames)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=2)

    if args.measure_posterior:
        measure_posterior(vae, val_loader, args, device)
        return

    model = LRLatentProjection(args.channels, tuple(args.dilations)).to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"student {n_params/1e6:.2f}M params, receptive radius {model.receptive_radius} LR px")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))
    )

    state_path = args.output_dir / "train_state.pt"
    start_step, run_id = 0, None
    if args.resume and state_path.is_file():
        state = torch.load(state_path, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_step, run_id = state["step"], state.get("wandb_id")
        print(f"resumed from step {start_step}")
    elif args.resume:
        print(f"--resume given but {state_path} does not exist; starting fresh")

    run = None
    if not args.no_wandb:
        import wandb

        run_id = run_id or uuid.uuid4().hex[:8]
        run = wandb.init(project=args.wandb_project, name=args.wandb_name or args.output_dir.name, id=run_id,
                         resume="allow", config={**vars(args), "params_M": n_params / 1e6,
                                                 "receptive_radius": model.receptive_radius},
                         dir=str(args.output_dir))

    def save_all(step: int) -> None:
        save_lr_latent_proj(model, args.output_dir / "lr_latent_proj.pt")
        tmp = state_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "wandb_id": run_id}, tmp)
        tmp.replace(state_path)  # atomic, so a kill mid-save cannot corrupt the resume state

    b = args.border
    t_last, data_wait = time.time(), 0.0
    loader_iter = iter(train_loader)
    for step in range(start_step + 1, args.steps + 1):
        t0 = time.time()
        lr_batch = next(loader_iter)
        data_wait += time.time() - t0
        lr_batch = lr_batch.to(device, non_blocking=True)
        target = teacher_latent(vae, lr_batch, args.upscale, args.target)
        pred = model(student_input(lr_batch))
        p_in, t_in = (pred[..., b:-b, b:-b], target[..., b:-b, b:-b]) if b else (pred, target)
        mse, l1 = F.mse_loss(p_in, t_in), F.l1_loss(p_in, t_in)
        loss = args.mse_weight * mse + args.l1_weight * l1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            now = time.time()
            per_step, wait = (now - t_last) / args.log_every, data_wait / args.log_every
            t_last, data_wait = now, 0.0
            metrics = {"train/loss": loss.item(), "train/mse": mse.item(), "train/l1": l1.item(),
                       "train/lr": sched.get_last_lr()[0], "time/s_per_step": per_step, "time/data_wait_s": wait}
            print(f"step {step} loss {metrics['train/loss']:.5f} mse {mse.item():.5f} l1 {l1.item():.5f} "
                  f"lr {metrics['train/lr']:.2e} {per_step:.2f}s/step (data wait {wait:.2f}s)", flush=True)
            if run:
                run.log(metrics, step=step)
        if step % args.val_every == 0 or step == args.steps:
            val = validate(model, vae, val_loader, args, device)
            print(f"step {step} val", val, flush=True)
            if run:
                run.log({f"val/{k.removeprefix('val_')}": v for k, v in val.items()}, step=step)
        if step % args.save_every == 0 or step == args.steps:
            save_all(step)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
