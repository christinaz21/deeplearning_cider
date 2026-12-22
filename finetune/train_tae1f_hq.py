"""P1b: train the single-frame tiny decoder (TAE1F) on VAE-encoded HQ latents. Needs only the stock VAE encoder, the data and taecvx.

Replaces the old chain (taecvx-ft-v1 multi-frame fine-tune -> TAE1F conversion + fine-tune): TAE1F is converted from the STOCK taecvx.pth and
trained directly with L1 + a*LPIPS + b*DISTS + c*L1(temporal difference of two consecutive decoded frames vs HQ).

Data: per train video, `--pairs-per-video` pairs of CONSECUTIVE HQ frames at random times, each pair cut to one random aligned crop (multiple of 16).
Latent = stock VAE single-frame encode, posterior mean (raw latent; the decoder takes DiT-latent / scaling_factor, which is the same thing).
Cache = crop shards (CPU decode, `--crops-only --shard i/N`) -> latent shards (GPU encode), one shard per video (resumable): {"lat": fp16 [P,2,16,c/8,c/8], "hq": uint8 [P,2,3,c,c]}.

    python finetune/train_tae1f_hq.py --data-root $D --model-path pretrained_models/DOVE --tae-dir $TAE_DIR --out $OUT [--steps 6000]
    --cache-only builds shards and exits (CPU decode + one GPU encode, no training).
"""
from __future__ import annotations

import argparse, json, math, random, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLCogVideoX

import decord  # must come AFTER torch (segfaults CUDA init on the Torch cluster otherwise)

decord.bridge.set_bridge("torch")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def manifest(root: Path, split: str) -> list[Path]:
    return [root / l.strip() for l in (root / f"splits/{split}_hq.txt").read_text().splitlines() if l.strip()]


@torch.no_grad()
def encode(vae, x01: torch.Tensor) -> torch.Tensor:
    """[B,3,H,W] in [0,1] -> raw latent mean [B,16,H/8,W/8], single-frame encode as in the per-frame path."""
    return vae.encode((x01 * 2 - 1).unsqueeze(2).to(vae.dtype)).latent_dist.mode().squeeze(2)


def build_crops(args, split: str, crop_dir: Path, per_video: int, limit: int = 0, shard: tuple[int, int] = (0, 1)) -> list[Path]:
    """CPU only: decode consecutive-frame pairs and cut one random aligned crop per pair -> crop_dir/<stem>.pt {"hq": uint8 [P,2,3,c,c]}."""
    crop_dir.mkdir(parents=True, exist_ok=True)
    vids = manifest(args.data_root, split)
    vids = vids[:limit] if limit else vids
    out, t0 = [], time.time()
    for i, src in enumerate(vids):
        f = crop_dir / f"{src.stem}.pt"; out.append(f)
        if i % shard[1] != shard[0] or f.is_file():
            continue
        rng = random.Random(f"{args.seed}/{split}/{src.stem}")
        vr = decord.VideoReader(src.as_posix()); n = len(vr)
        ts = [rng.randrange(j * (n - 1) // per_video, max(j * (n - 1) // per_video + 1, (j + 1) * (n - 1) // per_video)) for j in range(per_video)]
        idx = sorted({t + d for t in ts for d in (0, 1)})
        frames = {k: fr for k, fr in zip(idx, vr.get_batch(idx).permute(0, 3, 1, 2).contiguous())}  # uint8 [3,H,W]
        h, w = next(iter(frames.values())).shape[-2:]
        hq = []
        for t in ts:
            y, x = rng.randrange(0, (h - args.crop) // 16 + 1) * 16, rng.randrange(0, (w - args.crop) // 16 + 1) * 16
            hq.append(torch.stack([frames[t + d][:, y:y + args.crop, x:x + args.crop] for d in (0, 1)]))
        tmp = f.with_suffix(".tmp"); torch.save({"hq": torch.stack(hq)}, tmp); tmp.rename(f)
        print(f"[crops {split}] {i + 1}/{len(vids)} {src.stem} {time.time() - t0:.0f}s", flush=True)
    return out


def build_cache(args, split: str, vae, cache_dir: Path, per_video: int, limit: int = 0) -> list[Path]:
    """GPU: VAE-encode the crop shards (building any missing crop shard first) -> cache_dir/<stem>.pt {"lat": fp16 [P,2,16,c/8,c/8], "hq": uint8}."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    crops = build_crops(args, split, cache_dir.parent / "crops" / split, per_video, limit)
    shards, t0 = [], time.time()
    for i, cf in enumerate(crops):
        shard = cache_dir / cf.name; shards.append(shard)
        if shard.is_file():
            continue
        hq = torch.load(cf, map_location="cpu")["hq"]
        with torch.no_grad():
            lat = torch.cat([encode(vae, hq[j:j + 16].flatten(0, 1).cuda().float() / 255).cpu() for j in range(0, len(hq), 16)]).view(len(hq), 2, 16, args.crop // 8, args.crop // 8)
        tmp = shard.with_suffix(".tmp"); torch.save({"lat": lat.half(), "hq": hq}, tmp); tmp.rename(shard)
        if i % 20 == 0:
            print(f"[encode {split}] {i + 1}/{len(crops)} {time.time() - t0:.0f}s", flush=True)
    return shards


def load_shards(shards: list[Path]):
    L, H = [], []
    for s in shards:
        d = torch.load(s, map_location="cpu"); L.append(d["lat"]); H.append(d["hq"])
    return torch.cat(L), torch.cat(H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True); ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--tae-dir", type=Path, required=True, help="dir with taehv.py and taecvx.pth"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None, help="default: <out>/cache"); ap.add_argument("--init", default="stock", help="'stock' = taecvx.pth, or a TAE1F state dict")
    ap.add_argument("--crop", type=int, default=256); ap.add_argument("--pairs-per-video", type=int, default=24); ap.add_argument("--val-pairs-per-video", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lpips-w", type=float, default=0.5); ap.add_argument("--dists-w", type=float, default=0.5); ap.add_argument("--temp-w", type=float, default=0.5)
    ap.add_argument("--latent-noise", type=float, default=0.0, help="Gaussian noise std relative to the per-channel latent std (mimic DiT prediction error)")
    ap.add_argument("--val-every", type=int, default=1000); ap.add_argument("--save-every", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-videos", type=int, default=0); ap.add_argument("--cache-only", action="store_true"); ap.add_argument("--crops-only", action="store_true", help="CPU only: build the uncropped-latent crop shards and exit (use --shard i/N to split over an array)"); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    assert a.crop % 16 == 0
    a.out.mkdir(parents=True, exist_ok=True); cache = a.cache_dir or a.out / "cache"
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    if a.crops_only:
        i, n = map(int, a.shard.split("/"))
        build_crops(a, "train", cache / "crops" / "train", a.pairs_per_video, a.limit_videos, (i, n)); build_crops(a, "val", cache / "crops" / "val", a.val_pairs_per_video, 0, (i, n))
        return
    torch.backends.cudnn.benchmark = True
    vae = AutoencoderKLCogVideoX.from_pretrained(a.model_path / "vae", torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    scaling = float(vae.config.scaling_factor)
    tr_shards = build_cache(a, "train", vae, cache / "train", a.pairs_per_video, a.limit_videos)
    va_shards = build_cache(a, "val", vae, cache / "val", a.val_pairs_per_video)
    if a.cache_only:
        return
    del vae; torch.cuda.empty_cache()
    LAT, HQ = load_shards(tr_shards); VL, VH = load_shards(va_shards); N = len(LAT)
    LAT, HQ = LAT.cuda(), HQ.cuda()  # whole train set stays on the GPU (a few GB): a step is just the tiny decoder, no host->device traffic
    print(f"train pairs {N}, val pairs {len(VL)}, crop {a.crop}", flush=True)
    lat_std = LAT.float().std(dim=(0, 1, 3, 4)).view(1, 1, 16, 1, 1) if a.latent_noise > 0 else None

    import pyiqa
    from finetune.models.dove.tae1f import TAE1F
    m = TAE1F.from_taehv(a.tae_dir, None)
    if a.init != "stock":
        m.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    m = m.cuda().train()
    lp = pyiqa.create_metric("lpips", device="cuda", as_loss=True).requires_grad_(False)
    ds = pyiqa.create_metric("dists", device="cuda", as_loss=True).requires_grad_(False) if a.dists_w > 0 else None
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))) * 0.95 + 0.05))

    def fwd(z):  # z raw latent [B,2,16,h,w] -> pred [B,2,3,H,W] in [0,1]
        B = z.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = m(z.flatten(0, 1))
        return p.float().clamp(0, 1).view(B, 2, 3, z.shape[-2] * 8, z.shape[-1] * 8)

    @torch.no_grad()
    def validate():
        m.eval(); ps, lps, dss = [], [], []
        for j in range(0, len(VL), 16):
            pr = fwd(VL[j:j + 16].cuda().float()).flatten(0, 1); gt = VH[j:j + 16].cuda().float().flatten(0, 1) / 255
            ps.append((-10 * torch.log10(((pr - gt) ** 2).flatten(1).mean(1).clamp_min(1e-10))).mean().item())
            lps.append(lp(pr, gt).mean().item()); dss.append(ds(pr, gt).mean().item() if ds is not None else 0.0)
        m.train()
        return {"psnr": sum(ps) / len(ps), "lpips": sum(lps) / len(lps), "dists": sum(dss) / len(dss)}

    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, N, (a.bs,), device='cuda')
        z = LAT[idx].float(); gt = HQ[idx].float() / 255
        if lat_std is not None:
            z = z + torch.randn_like(z) * a.latent_noise * lat_std.cuda()
        pred = fwd(z); pf, gf = pred.flatten(0, 1), gt.flatten(0, 1)
        l1 = F.l1_loss(pred, gt); lpv = lp(pf, gf).mean(); dsv = ds(pf, gf).mean() if ds is not None else pf.new_zeros(())
        tmp = F.l1_loss(pred[:, 1] - pred[:, 0], gt[:, 1] - gt[:, 0])
        loss = l1 + a.lpips_w * lpv + a.dists_w * dsv + a.temp_w * tmp
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} l1 {l1.item():.4f} lpips {lpv.item():.4f} dists {dsv.item():.4f} tmp {tmp.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save(m.state_dict(), a.out / f"tae1f_{step}.pt")
        if step % a.val_every == 0 or step == a.steps:
            r = validate(); print("VAL", step, json.dumps(r), flush=True)
            (a.out / "val_log.jsonl").open("a").write(json.dumps({"step": step, **r}) + "\n")


if __name__ == "__main__":
    main()
