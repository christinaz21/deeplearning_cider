#!/usr/bin/env python3
# Public release: replaced machine-specific paths with portable defaults.
"""Train / evaluate a tiny frame decoder on cached *student* latents (tools/dump_student_latents.py).

  eval:   python tools/train_decoder_student.py eval  --decoder {tae|tae1f} [--weights W] --val-lat DIR
  train:  python tools/train_decoder_student.py train --init W ... --train-lat DIR --val-lat DIR --out DIR

The decoder gets x0/scaling_factor (what the stream's TAE gets) and must reproduce the HQ frame. Loss = L1 + a*LPIPS + b*DISTS
+ c*L1(temporal difference of two consecutive decoded frames vs HQ).
"""
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import os
DATA = Path(os.environ.get("DECODER_DATA", "./data/dove_conditioned_960p_grid_x8"))  # DECODER_DATA=<root with videos/HQ> (e.g. data/wukong_local)
TAE_DIR = "./third_party/taehv"
STOCK_FT = str(REPO / "checkpoints/taecvx-ft-v1/taecvx_ft_step15000.pth")
SCALING = float(json.load(open(REPO / "pretrained_models/DOVE/vae/config.json"))["scaling_factor"])
HQ_H, HQ_W = 960, 1696


def read_hq(stem, start, n):
    import av
    c = av.open(str(DATA / "videos/HQ" / f"{stem}.mkv")); out = []
    for i, f in enumerate(c.decode(video=0)):
        if i < start: continue
        out.append(f.to_rgb().to_ndarray())
        if len(out) >= n: break
    c.close()
    return np.stack(out)  # [n,H,W,3] uint8


def build_decoder(kind, weights, dev):
    if kind == "tae":
        from finetune.models.dove.tae_decoder import TAEFrameDecoder
        d = TAEFrameDecoder(TAE_DIR, weights or STOCK_FT, dev)
        return (lambda z: d(z[:, None] * SCALING, SCALING)[:, :, 0].float().clamp(0, 1)), None  # TAEFrameDecoder takes x0 [B,1,C,h,w] -> [B,3,1,H,W]
    from finetune.models.dove.tae1f import TAE1F
    m = TAE1F.from_taehv(TAE_DIR, STOCK_FT)
    if weights and weights != "init":
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    m = m.to(dev).to(torch.bfloat16).eval().requires_grad_(False)
    return (lambda z: m(z.to(torch.bfloat16)).float().clamp(0, 1)), m


@torch.inference_mode()
def evaluate(kind, weights, val_dir, dev, max_videos=7, frames=64):
    import pyiqa
    lp, ds = pyiqa.create_metric("lpips", device=dev), pyiqa.create_metric("dists", device=dev)
    dec, _ = build_decoder(kind, weights, dev)
    res = []; t_dec = []
    for p in sorted(Path(val_dir).glob("*.npz"))[:max_videos]:
        z = np.load(p); lat = torch.from_numpy(z["lat"][:frames]); start = int(z["start"]); stem = p.stem
        hq = read_hq(stem, start, lat.shape[0])
        ps, lps, dss, tds = [], [], [], []; prev = None
        for i in range(lat.shape[0]):
            x0 = lat[i:i + 1].to(dev, torch.float32)
            torch.cuda.synchronize(); t = time.perf_counter()
            out = dec(x0 / SCALING)[:, :, :HQ_H, :HQ_W]
            torch.cuda.synchronize(); t_dec.append(time.perf_counter() - t)
            gt = torch.from_numpy(hq[i]).to(dev).permute(2, 0, 1)[None].float() / 255
            mse = F.mse_loss(out, gt).item(); ps.append(10 * math.log10(1 / max(mse, 1e-10)))
            lps.append(lpips_val(lp, out, gt)); dss.append(ds(out, gt).mean().item())
            if prev is not None: tds.append(((out - prev[0]) - (gt - prev[1])).abs().mean().item() * 1000)
            prev = (out, gt)
        res.append((stem, np.mean(ps), np.mean(lps), np.mean(dss), np.mean(tds)))
    r = np.array([x[1:] for x in res]).mean(0)
    print(f"EVAL {kind} {weights}: PSNR {r[0]:.3f} LPIPS {r[1]:.4f} DISTS {r[2]:.4f} flicker(Δerr x1e3) {r[3]:.2f} | decode {np.mean(t_dec[5:]) * 1e3:.1f} ms/frame", flush=True)
    return dict(psnr=r[0], lpips=r[1], dists=r[2], flicker=r[3])


def lpips_val(lp, a, b):
    return lp(a, b).mean().item()


def build_cache(lat_dir, cache_file, crop, per_video, seed):
    """Random aligned crops of 2 consecutive frames: latent [2,16,c/8,c/8] fp16 and HQ [2,3,c,c] uint8."""
    rng = random.Random(seed); L, H, meta = [], [], []
    files = sorted(Path(lat_dir).glob("*.npz")); t0 = time.time()
    for fi, p in enumerate(files):
        z = np.load(p); lat = z["lat"]; start = int(z["start"]); n = lat.shape[0]
        hq = read_hq(p.stem, start, n)
        for _ in range(per_video):
            t = rng.randint(0, n - 2); y = rng.randint(0, (HQ_H - crop) // 8) * 8; x = rng.randint(0, (HQ_W - crop) // 8) * 8
            c = crop // 8
            L.append(lat[t:t + 2, :, y // 8:y // 8 + c, x // 8:x // 8 + c].copy())
            H.append(hq[t:t + 2, y:y + crop, x:x + crop].transpose(0, 3, 1, 2).copy()); meta.append((p.stem, t, y, x))
        if fi % 10 == 0: print(f"cache {fi + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    np.savez(cache_file, lat=np.stack(L), hq=np.stack(H))
    print(f"cache saved {len(L)} pairs -> {cache_file}", flush=True)


def train(a, dev):
    import pyiqa
    cache = Path(a.cache)
    if not cache.exists(): build_cache(a.train_lat, cache, a.crop, a.per_video, a.seed)
    d = np.load(cache); LAT = torch.from_numpy(d["lat"]); HQ = torch.from_numpy(d["hq"]); N = LAT.shape[0]
    print(f"pairs {N}, crop {a.crop}", flush=True)
    from finetune.models.dove.tae1f import TAE1F
    if a.kind == "tae1f":
        m = TAE1F.from_taehv(TAE_DIR, STOCK_FT)
        if a.init and a.init != "init": m.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
        fwd = lambda z: m(z)
    else:
        sys.path.insert(0, TAE_DIR)
        from taehv import TAEHV, apply_model_with_memblocks
        m = TAEHV(str(Path(TAE_DIR) / "taecvx.pth")); m.load_state_dict(torch.load(a.init or STOCK_FT, map_location="cpu", weights_only=True))
        fwd = lambda z: apply_model_with_memblocks(m.decoder, z[:, None], True, False)[:, m.frames_to_trim:][:, 0]
    m = m.to(dev).train()
    lp = pyiqa.create_metric("lpips", device=dev, as_loss=True); lp.requires_grad_(False)
    ds = pyiqa.create_metric("dists", device=dev, as_loss=True) if a.dists_w > 0 else None
    if ds is not None: ds.requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))) * 0.95 + 0.05))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, N, (a.bs,))
        z = LAT[idx].to(dev, torch.float32) / SCALING            # [B,2,16,c,c]
        gt = HQ[idx].to(dev).float() / 255                       # [B,2,3,H,W]
        B = z.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = fwd(z.flatten(0, 1))
        pred = pred.float().clamp(0, 1).view(B, 2, 3, a.crop, a.crop)
        l1 = F.l1_loss(pred, gt)
        pf, gf = pred.flatten(0, 1), gt.flatten(0, 1)
        lpv = lp(pf, gf).mean(); dsv = ds(pf, gf).mean() if ds is not None else pf.new_zeros(())
        tmp = F.l1_loss(pred[:, 1] - pred[:, 0], gt[:, 1] - gt[:, 0])
        loss = l1 + a.lpips_w * lpv + a.dists_w * dsv + a.temp_w * tmp
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} l1 {l1.item():.4f} lpips {lpv.item():.4f} dists {dsv.item():.4f} tmp {tmp.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save(m.state_dict(), out / f"dec_{step}.pt")
        if step % a.val_every == 0 or step == a.steps:
            m.eval(); r = evaluate(a.kind, str(out / f"dec_{step}.pt") if a.kind == "tae1f" else str(out / f"dec_{step}.pt"), a.val_lat, dev, max_videos=a.val_videos); m.train()
            print("VAL", step, json.dumps({k: float(v) for k, v in r.items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["eval", "train"])
    ap.add_argument("--decoder", dest="kind", default="tae1f", choices=["tae", "tae1f"])
    ap.add_argument("--weights", default=None); ap.add_argument("--init", default=None)
    ap.add_argument("--val-lat", default="./fast_stream_work/lat/val"); ap.add_argument("--train-lat", default="./fast_stream_work/lat/train")
    ap.add_argument("--cache", default="./fast_stream_work/crop_cache.npz"); ap.add_argument("--out", default="./fast_stream_work/dec_run")
    ap.add_argument("--crop", type=int, default=256); ap.add_argument("--per-video", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lpips-w", type=float, default=0.5); ap.add_argument("--dists-w", type=float, default=0.5); ap.add_argument("--temp-w", type=float, default=0.5)
    ap.add_argument("--val-every", type=int, default=1000); ap.add_argument("--save-every", type=int, default=1000); ap.add_argument("--val-videos", type=int, default=7)
    a = ap.parse_args(); dev = "cuda"
    if a.mode == "eval": evaluate(a.kind, a.weights, a.val_lat, dev)
    else: train(a, dev)
