# Public release: replaced machine-specific paths with portable defaults.
"""Oracle: does motion-warped previous-frame detail reduce the model's residual?  R = HQ_t - O_t ; candidate delta = HF(W) - HF(O).
W = warp(HQ_{t-1}) (oracle history) or warp(O_{t-1}) (realistic).  Fit one global alpha per condition by least squares."""
import sys, numpy as np, torch, torch.nn.functional as F, av
D = "./data/dove_conditioned_960p_grid_x8"
OUT = "./results/tae1f-eval/tae1f/ctx8/val"
vids = ["xess_2026-07-31-14-21-20_2560x1440_rgb", "xess_2026-07-31-15-12-56_2560x1440_rgb", "xess_2026-08-11-17-23-50_2560x1440_rgb", "xess_2026-07-31-16-03-30_2560x1440_rgb"]
T0, N = 20, 16
def rd(p, a, b):
    c = av.open(p); o = []
    for i, f in enumerate(c.decode(video=0)):
        if i >= b: break
        if i >= a: o.append(f.to_ndarray(format="gray"))
    return torch.from_numpy(np.stack(o)).cuda().float()[:, None] / 255
def blur(x, s=2.0):
    k = int(4 * s) | 1; t = torch.arange(k, device=x.device) - k // 2; g = torch.exp(-t ** 2 / (2 * s * s)); g /= g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k)); return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1))
acc = {}
for v in vids:
    hq = rd(f"{D}/videos/HQ/{v}.mkv", T0 - 1, T0 + N); out = rd(f"{OUT}/{v}.mkv", T0 - 1, T0 + N)
    mo = torch.from_numpy(np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[T0:T0 + N].astype(np.float32)).cuda()
    H, W = hq.shape[-2:]; mo = F.interpolate(mo, size=(H, W), mode="nearest")
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device="cuda"), torch.linspace(-1, 1, W, device="cuda"), indexing="ij")
    grid = torch.stack([xx[None] + mo[:, 0] * 2, yy[None] + mo[:, 1] * 2], -1)
    warp = lambda x: F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
    O, G = out[1:], hq[1:]; R = G - O
    hf = lambda x: x - blur(x)
    for name, prev in [("oracle GT history", hq[:-1]), ("realistic (own output)", out[:-1])]:
        Wp = warp(prev); delta = hf(Wp) - hf(O)
        lf_ok = ((blur(Wp, 4) - blur(O, 4)).abs() < 0.02).float()  # warp is consistent at low frequency
        for mname, m in [("all px", torch.ones_like(O)), ("lf-consistent px", lf_ok)]:
            d, r = (delta * m).flatten(), (R * m).flatten()
            alpha = (d * r).sum() / (d * d).sum().clamp_min(1e-12)
            base = (r ** 2).sum() / m.sum(); new = ((r - alpha * d) ** 2).sum() / m.sum()
            acc.setdefault((name, mname), []).append((alpha.item(), 1 - (new / base).item(), m.mean().item()))
print("residual-MSE reduction from adding alpha*(HF(warped prev) - HF(output)) (global LSQ alpha), mean over 4 videos")
for k, v in acc.items():
    a = np.mean(v, 0); print(f"{k[0]:24s} {k[1]:18s} alpha {a[0]:5.2f}  residual MSE reduction {a[1]*100:5.1f}%  (mask covers {a[2]*100:.0f}% px)")
