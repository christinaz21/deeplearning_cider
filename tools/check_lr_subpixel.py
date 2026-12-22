# Public release: replaced machine-specific paths with portable defaults.
"""Is there complementary subpixel information in older LR frames? LR = rgb[::8,::8] point decimation (no jitter in LR itself),
so new samples only come from scene/camera motion. Measure, per val video:
  - fraction of pixels with zero / sub-pixel / large motion (buffer, LR px units)
  - LR temporal difference |LR_t - LR_{t-k}| on static vs moving pixels (static diff > 0 => render noise/TAA jitter only)
  - for moving pixels, distribution of frac(displacement) at k=1 (frac near 0 => same lattice sample, no new info)
"""
import numpy as np, cv2, sys
D = "./data/dove_conditioned_960p_grid_x8/"
names = [l.strip().split("/")[-1][:-4] for l in open(D + "splits/val_lq.txt") if l.strip()]
KS = (1, 2, 4, 8)
tot = dict(n=0, st=0, sub=0, mov=0)
dif = {k: dict(st=[0, 0], sub=[0, 0], mov=[0, 0]) for k in KS}
frac_hist = np.zeros(10); nfr = 0
for n in names:
    cap = cv2.VideoCapture(D + f"videos/LQ-grid-x8/{n}.mkv"); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f.astype(np.float32) / 255)
    fr = np.stack(fr); T = min(len(fr), 200)
    mot = np.load(D + f"conditions/motion_nn/{n}.npy", mmap_mode="r")
    for t in range(8, T, 4):
        m = np.asarray(mot[t]).astype(np.float32)  # [2,H,W] frac of W,H
        d = np.stack([m[0] * 212, m[1] * 120])      # LR px
        mag = np.sqrt((d ** 2).sum(0))
        cls = {"st": mag < 0.02, "sub": (mag >= 0.02) & (mag < 1), "mov": mag >= 1}
        for c, msk in cls.items(): tot[c] += msk.sum()
        tot["n"] += mag.size
        for k in KS:
            ad = np.abs(fr[t] - fr[t - k]).mean(-1)
            for c, msk in cls.items():
                dif[k][c][0] += ad[msk].sum(); dif[k][c][1] += msk.sum()
        mv = mag >= 0.3
        fx = np.abs(d[:, mv] - np.round(d[:, mv])).max(0)  # distance to nearest integer shift, 0..0.5
        frac_hist += np.histogram(fx, bins=10, range=(0, 0.5))[0]; nfr += mv.sum()
    print(n, "done", flush=True)
print("pixel classes (LR px/frame displacement): static<0.02: %.3f  sub-pixel 0.02-1: %.3f  >=1px: %.3f" % tuple(tot[c] / tot["n"] for c in ("st", "sub", "mov")))
print("mean |LR_t - LR_{t-k}| (0..1 scale):")
for k in KS: print(" k=%d " % k + "  ".join("%s %.4f" % (c, dif[k][c][0] / max(dif[k][c][1], 1)) for c in ("st", "sub", "mov")))
print("moving px (>=0.3px): distance of displacement to nearest integer, 10 bins 0..0.5:", np.round(frac_hist / nfr, 3))
