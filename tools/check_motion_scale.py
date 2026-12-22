# Public release: replaced machine-specific paths with portable defaults.
"""Which scale / sign / channel order of the motion buffer best warps HQ(t-1) onto HQ(t)? (GPU-light, ~1 min)"""
import sys, itertools, numpy as np, torch, torch.nn.functional as F, av
D = "./data/dove_conditioned_960p_grid_x8"
vids = sys.argv[1:] or ["xess_2026-07-31-14-21-20_2560x1440_rgb", "xess_2026-07-31-15-12-56_2560x1440_rgb", "xess_2026-08-11-17-23-50_2560x1440_rgb"]
T0, N = 20, 12
res = {}
for v in vids:
    c = av.open(f"{D}/videos/HQ/{v}.mkv"); fr = []
    for i, f in enumerate(c.decode(video=0)):
        if i >= T0 - 1 + N + 1: break
        if i >= T0 - 1: fr.append(f.to_ndarray(format="gray"))
    hq = torch.from_numpy(np.stack(fr)).cuda().float()[:, None] / 255  # [N+1,1,H,W]
    mo = torch.from_numpy(np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[T0:T0 + N].astype(np.float32)).cuda()  # [N,2,120,212]
    H, W = hq.shape[-2:]
    mo = F.interpolate(mo, size=(H, W), mode="nearest")
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device="cuda"), torch.linspace(-1, 1, W, device="cuda"), indexing="ij")
    moving = (mo.abs().amax(1) > 1e-4)  # [N,H,W]
    for swap, sign, s in itertools.product([0, 1], [1, -1], [0.0, 0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 2.0]):
        vx, vy = (mo[:, 1], mo[:, 0]) if swap else (mo[:, 0], mo[:, 1])
        # fractions of W/H -> grid_sample normalised coords span 2 -> multiply by 2
        gx = xx[None] + sign * s * vx * 2; gy = yy[None] + sign * s * vy * 2
        grid = torch.stack([gx, gy], -1)
        w = F.grid_sample(hq[:-1], grid, mode="bilinear", padding_mode="border", align_corners=True)
        e = ((w - hq[1:]) ** 2)[:, 0]
        m = moving & (gx.abs() < 1) & (gy.abs() < 1)
        res.setdefault((swap, sign, s), []).append((e[m].mean().item(), e[~moving].mean().item()))
print("MSE of warped HQ(t-1) vs HQ(t) in MOVING pixels (x1e3) / static pixels; s=0 is the unwarped baseline")
rows = sorted(res.items(), key=lambda kv: np.mean([a for a, _ in kv[1]]))
for (swap, sign, s), v in rows[:10] + [r for r in rows if r[0][2] == 0.0][:1]:
    print(f"swap={swap} sign={sign:+d} scale={s:4.2f}: moving {np.mean([a for a,_ in v])*1e3:7.3f}  static {np.mean([b for _,b in v])*1e3:7.3f}")
