# Public release: replaced machine-specific paths with portable defaults.
"""O' = O + alpha*(HF(warp(O_prev)) - HF(O)) (RGB, raw outputs): PSNR / LPIPS / DISTS / flicker vs alpha."""
import sys, numpy as np, torch, torch.nn.functional as F, pyiqa
sys.path.insert(0, "./tools"); sys.path.insert(0, ".")
import train_decoder_student as T
D = T.DATA; LAT = "./fast_stream_work/lat/val"; DEC = "./checkpoints/tae1f-student/tae1f_dec_6000.pt"
vids = ["xess_2026-07-31-14-21-20_2560x1440_rgb", "xess_2026-07-31-15-12-56_2560x1440_rgb", "xess_2026-08-11-17-23-50_2560x1440_rgb", "xess_2026-07-31-16-03-30_2560x1440_rgb"]
a0, N = 12, 16; alphas = [0.0, 0.2, 0.4, 0.6]
dec, _ = T.build_decoder("tae1f", DEC, "cuda"); lp = pyiqa.create_metric("lpips", device="cuda"); ds = pyiqa.create_metric("dists", device="cuda")
def blur(x, s=2.0):
    k = int(4 * s) | 1; t = torch.arange(k, device=x.device) - k // 2; g = torch.exp(-t ** 2 / (2 * s * s)); g /= g.sum()
    c = x.shape[1]; x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
res = {a: [] for a in alphas}
with torch.inference_mode():
    for v in vids:
        z = np.load(f"{LAT}/{v}.npz"); lat = torch.from_numpy(z["lat"][a0 - 1:a0 + N]).cuda().float(); fr0 = int(z["start"]) + a0 - 1
        out = torch.cat([dec(lat[i:i + 1] / T.SCALING)[:, :, :960, :1696] for i in range(lat.shape[0])])
        hq = torch.from_numpy(T.read_hq(v, fr0, N + 1)).cuda().float().permute(0, 3, 1, 2) / 255
        mo = torch.from_numpy(np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[fr0 + 1:fr0 + 1 + N].astype(np.float32)).cuda()
        mo = F.interpolate(mo, size=(960, 1696), mode="nearest")
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 960, device="cuda"), torch.linspace(-1, 1, 1696, device="cuda"), indexing="ij")
        grid = torch.stack([xx[None] + mo[:, 0] * 2, yy[None] + mo[:, 1] * 2], -1)
        O, G = out[1:], hq[1:]; Wp = F.grid_sample(out[:-1], grid, mode="bilinear", padding_mode="border", align_corners=True)
        delta = (Wp - blur(Wp)) - (O - blur(O))
        for a in alphas:
            P = (O + a * delta).clamp(0, 1)
            psnr = np.mean([10 * np.log10(1 / F.mse_loss(P[i:i+1], G[i:i+1]).item()) for i in range(N)])
            l = np.mean([lp(P[i:i+1], G[i:i+1]).item() for i in range(N)]); d = np.mean([ds(P[i:i+1], G[i:i+1]).item() for i in range(N)])
            fl = ((P[1:] - P[:-1]) - (G[1:] - G[:-1])).abs().mean().item() * 1000
            res[a].append((psnr, l, d, fl))
print("alpha   PSNR    LPIPS   DISTS   flicker(x1e3)   [4 val videos, 16 frames, raw outputs, warp of own previous output]")
for a in alphas: r = np.mean(res[a], 0); print(f"{a:4.1f}  {r[0]:6.2f}  {r[1]:.4f}  {r[2]:.4f}  {r[3]:6.2f}")
