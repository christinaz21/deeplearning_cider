# Public release: replaced machine-specific paths with portable defaults.
"""Information headroom of known sub-pixel jitter: static-scene proxy (HQ frame as the scene). Samples at k Halton phases on the 8x grid,
scattered-data reconstruction (normalized Gaussian conv, best sigma per k) vs the single fixed phase the dataset uses now."""
import numpy as np, av, torch, torch.nn.functional as F
D = "./data/dove_conditioned_960p_grid_x8"
vids = ["xess_2026-07-31-16-03-30_2560x1440_rgb", "xess_2026-08-11-17-23-50_2560x1440_rgb", "xess_2026-07-31-14-21-20_2560x1440_rgb", "xess_2026-07-31-18-41-28_2560x1440_rgb"]
def halton(i, b):
    f, r = 1., 0.
    while i > 0: f /= b; r += f * (i % b); i //= b
    return r
def frame(v, i):
    c = av.open(f"{D}/videos/HQ/{v}.mkv")
    for j, f in enumerate(c.decode(video=0)):
        if j == i: x = f.to_ndarray(format="rgb24"); break
    c.close(); return torch.from_numpy(x).cuda().float().permute(2, 0, 1)[None]
def recon(x, phases, sig):
    _, C, H, W = x.shape; S = torch.zeros_like(x); M = torch.zeros(1, 1, H, W, device=x.device)
    for oy, ox in phases:
        S[:, :, oy::8, ox::8] = x[:, :, oy::8, ox::8]; M[:, :, oy::8, ox::8] = 1
    r = int(3 * sig + 1); g = torch.arange(-r, r + 1, device=x.device).float(); k1 = torch.exp(-g ** 2 / (2 * sig ** 2)); k = (k1[:, None] * k1[None])[None, None]
    num = F.conv2d(F.pad(S, (r,) * 4, mode="reflect"), k.expand(C, 1, -1, -1), groups=C); den = F.conv2d(F.pad(M, (r,) * 4, mode="reflect"), k)
    return num / den.clamp_min(1e-6)
def psnr(a, b): return (10 * torch.log10(255 ** 2 / ((a - b) ** 2).mean())).item()
ks = [1, 2, 4, 8]; res = {k: [] for k in ks}
for v in vids:
    for fi in (30, 60):
        x = frame(v, fi)[:, :, 240:720, 424:1272]  # 480x848 crop
        for k in ks:
            if k == 1: ph = [(4, 4)]
            else: ph = [(int(halton(i + 1, 2) * 8), int(halton(i + 1, 3) * 8)) for i in range(k)]
            best = max(psnr(recon(x, ph, s), x) for s in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0))
            res[k].append(best)
for k in ks: print(f"{k} phase(s): PSNR of scattered-interp reconstruction {np.mean(res[k]):.2f} dB  (gain vs fixed phase {np.mean(res[k])-np.mean(res[1]):+.2f})")
