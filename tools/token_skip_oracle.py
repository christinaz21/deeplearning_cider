"""Quality cost of skipping tokens (copy previous output latent) selected by cheap predictors from LR frames / motion / depth.
Latent-space simulation on cached student latents (decoder TAE1F). f = fraction of tokens skipped per frame (2x2 latent px tokens)."""
import sys, math, numpy as np, torch, torch.nn.functional as F, av
from pathlib import Path
sys.path.insert(0, "tools"); sys.path.insert(0, ".")
import train_decoder_student as T
dev = "cuda"; D = T.DATA; NF = 40
import pyiqa
lp = pyiqa.create_metric("lpips", device=dev)
dec, _ = T.build_decoder("tae1f", "fast_stream_work/dec_run5_1f/dec_6000.pt", dev)
def rd_gray(p, s, n):
    c = av.open(p); o = []
    for i, f in enumerate(c.decode(video=0)):
        if i < s: continue
        o.append(f.to_ndarray(format="gray"))
        if len(o) >= n: break
    c.close(); return np.stack(o)
def tok(x, k=1):  # [H,W] map at latent res (128x224) -> token grid 64x112 mean-pooled, then box-smoothed
    x = F.avg_pool2d(x[None, None], 2)
    if k > 1: x = F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
    return x[0, 0]
fracs = [0.1, 0.25, 0.4, 0.6]; preds = ["oracle(z change)", "lr diff", "motion", "depth change", "random"]
acc = {(p, f): [] for p in preds for f in [0] + fracs}
for p in sorted(Path("fast_stream_work/lat/val").glob("*.npz")):
    z = np.load(p); lat = torch.from_numpy(z["lat"][:NF]).to(dev).float(); start = int(z["start"]); v = p.stem
    hq = torch.from_numpy(T.read_hq(v, start, NF)).to(dev).permute(0, 3, 1, 2).float() / 255
    lq = torch.from_numpy(rd_gray(f"{T.DATA}/videos/LQ-grid-x8/{v}.mkv", start, NF)).to(dev).float() / 255
    mo = torch.from_numpy(np.load(f"{T.DATA}/conditions/motion_nn/{v}.npy", mmap_mode="r")[start:start + NF].astype(np.float32)).to(dev)
    dp = torch.from_numpy(np.load(f"{T.DATA}/conditions/depth/{v}.npy", mmap_mode="r")[start:start + NF].astype(np.float32)).to(dev)
    pad = lambda x: F.pad(x, (0, 224 - x.shape[-1], 0, 128 - x.shape[-2]), mode="replicate")
    for pr in preds:
        for f in ([0] + fracs):
            prev_out = None; ps, ls = [], []
            for t in range(NF):
                z0 = lat[t]
                if t == 0 or f == 0: zt = z0
                else:
                    if pr.startswith("oracle"): s = tok((z0 - lat[t - 1]).abs().mean(0), 3)
                    elif pr == "lr diff": s = tok(pad((lq[t] - lq[t - 1]).abs()[None])[0], 3)
                    elif pr == "motion": s = tok(pad(mo[t].abs().amax(0)[None])[0], 3)
                    elif pr == "depth change": s = tok(pad((dp[t].reshape(-1, *dp[t].shape[-2:])[0] - dp[t - 1].reshape(-1, *dp[t].shape[-2:])[0]).abs()[None])[0], 3)
                    else: s = torch.rand(64, 112, device=dev)
                    k = int(f * s.numel()); thr = s.flatten().kthvalue(k).values
                    skip = (s <= thr).float()[None, None]; skip = F.interpolate(skip, scale_factor=2, mode="nearest")[0]
                    zt = skip * prev_out + (1 - skip) * z0
                prev_out = zt
                if t < 4: continue
                out = dec(zt[None] / T.SCALING)[:, :, :T.HQ_H, :T.HQ_W]; g = hq[t:t + 1]
                ps.append(10 * math.log10(1 / F.mse_loss(out, g).item())); ls.append(lp(out, g).item())
            acc[(pr, f)].append((np.mean(ps), np.mean(ls)))
    print(v[-30:-13], "done", flush=True)
base = np.mean(acc[(preds[0], 0)], 0)
print(f"full (no skip): PSNR {base[0]:.3f} LPIPS {base[1]:.4f}")
for pr in preds:
    print(f"{pr:18s}", "  ".join(f"f={f:.2f}: {np.mean(acc[(pr,f)],0)[0]-base[0]:+.2f}dB/{np.mean(acc[(pr,f)],0)[1]-base[1]:+.4f}" for f in fracs))
