"""Train LRLatentProjection on full frames against cached teacher latents.

Targets come from finetune/cache_lr_latent_targets.py, i.e. the exact inference-time teacher (tiled VAE, posterior
mean). Training sees the same input as inference: a whole LR frame replicate-padded to /16, loss over every pixel.
The whole cache lives on the GPU, so a step is just the small student.

Example:
    python finetune/train_lr_latent_proj_cached.py --data-root $DATA_ROOT --model-path pretrained_models/DOVE \
        --output-dir checkpoints/lr-latent-proj-cached
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLCogVideoX

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove.lr_latent_proj import LRLatentProjection, save_lr_latent_proj  # noqa: E402
from finetune.train_lr_latent_proj import psnr, student_input  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True, help="DOVE dir containing vae/ (for decoded val PSNR)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None, help="default: DATA_ROOT/cache/lr_latent_proj")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 1])
    p.add_argument("--mse-weight", type=float, default=1.0)
    p.add_argument("--l1-weight", type=float, default=1.0)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-decode-frames", type=int, default=14, help="val frames decoded for PSNR vs teacher decode")
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb-project", default="dove-lr-latent-proj")
    p.add_argument("--wandb-name", default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resample", choices=["none", "down2", "up2"], default="none", help="x8: none, x4: down2, x16: up2")
    p.add_argument("--init", type=Path, default=None, help="lr_latent_proj.pt to start from (fine-tune; channels/dilations must match)")
    return p.parse_args()


def load_cache(cache_dir: Path, split: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    shards = sorted((cache_dir / split).glob("*.pt"))
    if not shards:
        raise FileNotFoundError(f"No cached shards in {cache_dir / split}; run cache_lr_latent_targets.py first")
    lr, latent = [], []
    for s in shards:
        d = torch.load(s)
        lr.append(d["lr"].to(device))  # per shard, so host RAM never holds the whole cache
        latent.append(d["latent"].to(device))
    return torch.cat(lr), torch.cat(latent)


def predict_full(model: LRLatentProjection, lr_uint8: torch.Tensor) -> torch.Tensor:
    """Whole LR frames -> latents, padded to /16 like dove_sliding_window.prepare_window and cropped back."""
    h, w = lr_uint8.shape[-2:]
    x = student_input(lr_uint8)
    pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    oh, ow = model.out_hw(h, w)
    return model(x)[..., :oh, :ow]


@torch.no_grad()
def validate(model, vae, lr, latent, args) -> dict[str, float]:
    model.eval()
    se_all = se_in = se_edge = 0.0
    n = len(lr)
    preds = []
    for i in range(0, n, 16):
        z_s, z_t = predict_full(model, lr[i:i + 16]), latent[i:i + 16].float()
        preds.append(z_s)
        err = (z_s - z_t).pow(2).mean(1)  # [B,h,w]
        ring = torch.zeros_like(err[0], dtype=torch.bool)
        ring[:8] = ring[-8:] = True
        ring[:, :8] = ring[:, -8:] = True
        se_all += F.mse_loss(z_s, z_t, reduction="sum").item() / z_s[0].numel()
        se_in += err[:, ~ring].mean(1).sum().item()
        se_edge += err[:, ring].mean(1).sum().item()
    out = {"val/latent_mse": se_all / n, "val/latent_mse_inner": se_in / n, "val/latent_mse_edge8": se_edge / n}
    # decoded-image agreement, as inference would use the latents (tiled decode)
    if vae is not None and args.val_decode_frames:
        scale = vae.config.scaling_factor
        z_s = torch.cat(preds)[: args.val_decode_frames]
        z_t = latent[: args.val_decode_frames].float()
        dec = lambda z: vae.decode((z.to(vae.dtype) / scale).unsqueeze(2)).sample.squeeze(2).float().clamp(-1, 1)
        se_img = sum(F.mse_loss(dec(z_s[i:i + 1]), dec(z_t[i:i + 1])).item() for i in range(len(z_s))) / len(z_s)
        out["val/decoded_psnr_vs_teacher"] = psnr(torch.tensor(se_img), peak=2.0)
    model.train()
    return out


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or args.data_root / "cache" / "lr_latent_proj"

    train_lr, train_lat = load_cache(cache_dir, "train", device)
    val_lr, val_lat = load_cache(cache_dir, "val", device)
    print(f"cache: train {len(train_lr)} frames, val {len(val_lr)} frames, frame {tuple(train_lr.shape[-2:])}")

    vae = AutoencoderKLCogVideoX.from_pretrained(args.model_path / "vae", torch_dtype=torch.bfloat16).to(device).eval()
    vae.requires_grad_(False)
    vae.enable_tiling()
    vae.enable_slicing()

    model = LRLatentProjection(args.channels, tuple(args.dilations), resample=args.resample).to(device).train()
    if args.init is not None:
        blob = torch.load(args.init, map_location="cpu")
        if blob["config"].get("resample", "none") == args.resample:
            model.load_state_dict(blob["state_dict"]); adapted = []
        else:
            adapted = model.load_init(blob["state_dict"])
        print(f"initialised from {args.init} (adapted: {adapted})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"student {n_params / 1e6:.2f}M params, receptive radius {model.receptive_radius} LR px")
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

    run = None
    if not args.no_wandb:
        import wandb

        run_id = run_id or uuid.uuid4().hex[:8]
        run = wandb.init(project=args.wandb_project, name=args.wandb_name or args.output_dir.name, id=run_id,
                         resume="allow", dir=str(args.output_dir),
                         config={**vars(args), "params_M": n_params / 1e6, "receptive_radius": model.receptive_radius,
                                 "train_frames": len(train_lr)})

    def save_all(step: int) -> None:
        save_lr_latent_proj(model, args.output_dir / "lr_latent_proj.pt")
        tmp = state_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "wandb_id": run_id}, tmp)
        tmp.replace(state_path)

    gen = torch.Generator(device=device).manual_seed(args.seed + start_step)
    t_last = time.time()
    for step in range(start_step + 1, args.steps + 1):
        idx = torch.randint(0, len(train_lr), (args.batch_size,), device=device, generator=gen)
        pred = predict_full(model, train_lr[idx])
        target = train_lat[idx].float()
        mse, l1 = F.mse_loss(pred, target), F.l1_loss(pred, target)
        loss = args.mse_weight * mse + args.l1_weight * l1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            per_step, t_last = (time.time() - t_last) / args.log_every, time.time()
            print(f"step {step} loss {loss.item():.5f} mse {mse.item():.5f} l1 {l1.item():.5f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {per_step:.3f}s/step", flush=True)
            if run:
                run.log({"train/loss": loss.item(), "train/mse": mse.item(), "train/l1": l1.item(),
                         "train/lr": sched.get_last_lr()[0], "time/s_per_step": per_step}, step=step)
        if step % args.val_every == 0 or step == args.steps:
            val = validate(model, vae, val_lr, val_lat, args)
            print(f"step {step} val", {k.removeprefix("val/"): round(v, 5) for k, v in val.items()}, flush=True)
            if run:
                run.log(val, step=step)
            t_last = time.time()
        if step % args.save_every == 0 or step == args.steps:
            save_all(step)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
