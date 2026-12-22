# Public release: replaced machine-specific paths with portable defaults.
"""Sparse-sample oracle: LR frames are exact HQ[4::8,4::8] samples. Use motion (cur->prev) to find which past LR samples land within
`tol` HR px of a current HR pixel; compare the sample value with HQ and with the model output at those pixels. LR + motion only (no GT HR)."""
import sys, glob, numpy as np, av, torch, torch.nn.functional as F
D = "./data/dove_conditioned_960p_grid_x8"
run = sys.argv[1]; tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; S, N = 8, 48
def rd(p, s, n):
    c = av.open(p); o = []
    for i, f in enumerate(c.decode(video=0)):
        if i < s: continue
        o.append(f.to_ndarray(format="rgb24"))
        if len(o) >= n: break
    c.close(); return np.stack(o)
dev = "cuda"
acc = dict(n=0, cov=0, mse_s=0., mse_m=0., mse_best=0., mse_m_all=0.)
for p in sorted(glob.glob(f"{run}/ctx8/val/*.mkv")):
    v = p.split("/")[-1][:-4]
    out = torch.from_numpy(rd(p, S, N)).to(dev).float(); hq = torch.from_numpy(rd(f"{D}/videos/HQ/{v}.mkv", S - 1, N + 1)).to(dev).float()
    lq = torch.from_numpy(rd(f"{D}/videos/LQ-grid-x8/{v}.mkv", S - 1, N + 1)).to(dev).float()  # [N+1,h,w,3]
    mo = torch.from_numpy(np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[S:S + N].astype(np.float32)).to(dev)  # [N,2,120,212]
    H, W = hq.shape[1:3]; h, w = lq.shape[1:3]
    h8, w8 = min(H, 8 * h), min(W, 8 * w)
    mo = F.interpolate(mo, size=(H, W), mode="nearest")  # per HR pixel
    Y, X = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
    for t in range(N):
        vx, vy = mo[t, 0], mo[t, 1]  # fractions of W,H (channel order verified: x first)
        uy = Y + vy * H - 4; ux = X + vx * W - 4
        iy = torch.round(uy / 8); ix = torch.round(ux / 8)
        ry = uy - 8 * iy; rx = ux - 8 * ix
        ok = (ry.abs() <= tol) & (rx.abs() <= tol) & (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
        own = ((Y - 4) % 8 == 0) & ((X - 4) % 8 == 0)       # current frame's own samples are not "new"
        ok &= ~own
        ok[H:, :] = False
        s = lq[t][iy.clamp(0, h - 1).long(), ix.clamp(0, w - 1).long()]          # past frame t-1 sample (index t in lq = frame S-1+t)
        g = hq[t + 1]; m = out[t]
        e_s = ((s - g) ** 2).mean(-1); e_m = ((m - g) ** 2).mean(-1)
        n = ok.sum().item(); acc["n"] += H * W; acc["cov"] += n
        acc["mse_s"] += e_s[ok].sum().item(); acc["mse_m"] += e_m[ok].sum().item(); acc["mse_best"] += torch.minimum(e_s, e_m)[ok].sum().item()
        acc["mse_m_all"] += e_m.sum().item()
    print(v[-30:-13], f"cov so far {100*acc['cov']/acc['n']:.1f}%", flush=True)
c = acc["cov"]
print(f"tol={tol}: new-sample coverage from age-1 frame: {100*c/acc['n']:.2f}% of HR pixels")
print(f"  at covered pixels: MSE past-sample {acc['mse_s']/c:.1f}  model {acc['mse_m']/c:.1f}  min-oracle {acc['mse_best']/c:.1f}")
print(f"  model MSE over all pixels {acc['mse_m_all']/acc['n']:.1f}; replacing covered pixels by the sample where better (oracle) would cut total MSE by {100*(acc['mse_m']-acc['mse_best'])/acc['mse_m_all']:.2f}%; always-replace: {100*(acc['mse_m']-acc['mse_s'])/acc['mse_m_all']:.2f}%")
