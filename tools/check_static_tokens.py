# Public release: replaced machine-specific paths with portable defaults.
"""Speed axis: can LR-diff + motion + depth identify tokens whose output latent does not change (-> reuse previous frame)?
Token = 2x2 LR px (patch 2 on the LR-res latent). For frames t (val, cached student latents) report, per criterion, the token fraction
and the latent change |x0_t - x0_{t-1}| in those tokens relative to the all-token mean change."""
import sys, numpy as np, torch, torch.nn.functional as F, av
sys.path.insert(0, "./tools"); sys.path.insert(0, ".")
import train_decoder_student as T
D = T.DATA; LAT = "./fast_stream_work/lat/val"
vids = ["xess_2026-07-31-14-21-20_2560x1440_rgb", "xess_2026-07-31-15-12-56_2560x1440_rgb", "xess_2026-08-11-17-23-50_2560x1440_rgb", "xess_2026-07-31-16-03-30_2560x1440_rgb", "xess_2026-07-31-17-39-11_2560x1440_rgb", "xess_2026-07-31-18-41-28_2560x1440_rgb", "xess_2026-07-31-15-36-09_2560x1440_rgb"]
def lq(v, a, n):
    c = av.open(f"{D}/videos/LQ-grid-x8/{v}.mkv"); o = []
    for i, f in enumerate(c.decode(video=0)):
        if i >= a + n: break
        if i >= a: o.append(f.to_ndarray(format="rgb24"))
    return torch.from_numpy(np.stack(o)).cuda().float().permute(0, 3, 1, 2) / 255
pool = lambda x: F.max_pool2d(x, 2)
rows = {}
for v in vids:
    z = np.load(f"{LAT}/{v}.npz"); lat = torch.from_numpy(z["lat"]).cuda().float()[:, :, :120, :212]; n = lat.shape[0]; fr0 = int(z["start"])
    L = lq(v, fr0, n); mo = torch.from_numpy(np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[fr0:fr0 + n].astype(np.float32)).cuda()
    dp = torch.from_numpy(np.load(f"{D}/conditions/depth/{v}.npy", mmap_mode="r")[fr0:fr0 + n].astype(np.float32)).cuda()
    dl = (lat[1:] - lat[:-1]).abs().mean(1, keepdim=True)  # [n-1,1,120,212] latent change
    dtok = F.avg_pool2d(dl, 2)  # token-level latent change
    dlr = pool((L[1:] - L[:-1]).abs().amax(1, keepdim=True))              # max LR change in the token
    dmo = pool(mo[1:].abs().amax(1, keepdim=True)) ; ddp = pool((dp[1:] - dp[:-1]).abs() / dp[1:].clamp_min(1e-6))
    crit = {"LR diff<2/255": dlr < 2 / 255, "LR diff<4/255": dlr < 4 / 255, "motion==0 (<1e-4)": dmo < 1e-4,
            "motion==0 & depth same (<1%)": (dmo < 1e-4) & (ddp < 0.01),
            "LR<4/255 & motion==0 & depth<1%": (dlr < 4 / 255) & (dmo < 1e-4) & (ddp < 0.01)}
    for k, m in crit.items():
        rows.setdefault(k, []).append((m.float().mean().item(), (dtok[m].mean() / dtok.mean()).item() if m.any() else float("nan")))
print("criterion                           tokens selected   latent change in selected / mean change (lower = safer to reuse)")
for k, r in rows.items(): a = np.nanmean(r, 0); print(f"{k:34s} {a[0]*100:6.1f}%          {a[1]:.2f}x")
