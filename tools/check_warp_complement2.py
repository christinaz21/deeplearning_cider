# Public release: replaced machine-specific paths with portable defaults.
"""Like check_warp_complement.py but with RAW decoded outputs (cached student latents + decoder, no video codec) and a depth-consistency mask.
Realistic history = warp(own previous output). Masks: none / depth-consistent / low-freq-consistent / both."""
import sys, numpy as np, torch, torch.nn.functional as F, av
sys.path.insert(0, "./tools"); sys.path.insert(0, ".")
import train_decoder_student as T
D = T.DATA; LAT = sys.argv[1] if len(sys.argv) > 1 else "./fast_stream_work/lat/val"
DEC = sys.argv[2] if len(sys.argv) > 2 else "./checkpoints/tae1f-student/tae1f_dec_6000.pt"
vids = ["xess_2026-07-31-14-21-20_2560x1440_rgb", "xess_2026-07-31-15-12-56_2560x1440_rgb", "xess_2026-08-11-17-23-50_2560x1440_rgb", "xess_2026-07-31-16-03-30_2560x1440_rgb", "xess_2026-07-31-17-39-11_2560x1440_rgb"]
a0, N = 12, 16  # latent index (frame = 8 + idx)
dec, _ = T.build_decoder("tae1f", DEC, "cuda")
def blur(x, s=2.0):
    k = int(4 * s) | 1; t = torch.arange(k, device=x.device) - k // 2; g = torch.exp(-t ** 2 / (2 * s * s)); g /= g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k)); return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1))
acc = {}
with torch.inference_mode():
    for v in vids:
        z = np.load(f"{LAT}/{v}.npz"); lat = torch.from_numpy(z["lat"][a0 - 1:a0 + N]).cuda().float()
        start = int(z["start"]); fr0 = start + a0 - 1
        out = torch.cat([dec(lat[i:i + 1] / T.SCALING)[:, :, :960, :1696] for i in range(lat.shape[0])]).mean(1, keepdim=True)  # gray [N+1,1,H,W]
        hq = torch.from_numpy(T.read_hq(v, fr0, N + 1)).cuda().float().mean(-1)[:, None] / 255
        mo = torch.from_numpy(np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[fr0 + 1:fr0 + 1 + N].astype(np.float32)).cuda()
        dp = torch.from_numpy(np.load(f"{D}/conditions/depth/{v}.npy", mmap_mode="r")[fr0:fr0 + 1 + N].astype(np.float32)).cuda()
        H, W = hq.shape[-2:]; mo = F.interpolate(mo, size=(H, W), mode="nearest"); dp = F.interpolate(dp, size=(H, W), mode="bilinear", align_corners=False)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device="cuda"), torch.linspace(-1, 1, W, device="cuda"), indexing="ij")
        grid = torch.stack([xx[None] + mo[:, 0] * 2, yy[None] + mo[:, 1] * 2], -1)
        warp = lambda x: F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
        O, G = out[1:], hq[1:]; R = G - O; hf = lambda x: x - blur(x)
        Wp = warp(out[:-1]); delta = hf(Wp) - hf(O)
        rel = (dp[1:] - warp(dp[:-1])).abs() / dp[1:].clamp_min(1e-6)
        masks = {"none": torch.ones_like(O), "depth-consistent (rel<3%)": (rel < 0.03).float(), "depth-consistent (rel<1%)": (rel < 0.01).float(),
                 "lf-consistent": ((blur(Wp, 4) - blur(O, 4)).abs() < 0.02).float()}
        masks["depth & lf"] = masks["depth-consistent (rel<3%)"] * masks["lf-consistent"]
        for mn, m in masks.items():
            d, r = (delta * m).flatten(), (R * m).flatten(); al = (d * r).sum() / (d * d).sum().clamp_min(1e-12)
            base = (r ** 2).sum() / m.sum(); new = ((r - al * d) ** 2).sum() / m.sum()
            acc.setdefault(mn, []).append((al.item(), 1 - (new / base).item(), m.mean().item()))
print("RAW outputs, realistic history (warped own previous output): residual-MSE reduction with alpha*(HF(W)-HF(O)) inside each mask")
for k, v in acc.items():
    a = np.mean(v, 0); print(f"{k:28s} alpha {a[0]:5.2f}  reduction {a[1]*100:5.1f}%  mask covers {a[2]*100:3.0f}% px")
