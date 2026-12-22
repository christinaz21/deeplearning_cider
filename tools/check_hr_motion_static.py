# Public release: replaced machine-specific paths with portable defaults.
"""Same 'is buffer-static really static' check as check_static_gain_source.py but with the RAW full-res velocity (native
2560x1440 -> nearest 1696x960), vs the 8x8-block (212x120 nearest) version. One val video (raw velocity.zip needed).
Convention: p_{t-1} = p_t + v*(W,H). Also: oracle-warp GT_{t-1} -> t with each buffer, MSE vs GT_t per pixel class."""
import numpy as np, cv2, subprocess, sys, torch, torch.nn.functional as F
EX = sys.argv[1]; n = "xess_2026-07-31-14-21-20_2560x1440_rgb"
D = "./data/dove_conditioned_960p_grid_x8/"; R = "./results/ctxkv4-ref-tokpfproj/"
def mot(t, lr):
    vf = "scale=1696:960:flags=neighbor" + (",scale=212:120:flags=neighbor" if lr else "")
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", f"{EX}/velocity_{t}.exr", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gbrapf32le", "-"])
    h, w = (120, 212) if lr else (960, 1696)
    a = np.frombuffer(raw, dtype="<f4").reshape(4, h, w); return np.stack([a[2], a[0]])  # (x,y) frac
def rd(p, a, b):
    c = cv2.VideoCapture(p); o = []; i = 0
    while i < b:
        ok, f = c.read()
        if not ok: break
        if i >= a: o.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
        i += 1
    return np.stack(o)
a0 = 36; gt = rd(D + f"videos/HQ/{n}.mkv", a0, 73); y2 = rd(R + f"ctx2/val/{n}.mkv", a0, 73); y4 = rd(R + f"ctx4/val/{n}.mkv", a0, 73)
nn = np.load(D + f"conditions/motion_nn/{n}.npy", mmap_mode="r")
print("sanity: ffmpeg-block vs motion_nn file, t=50: max abs diff", np.abs(mot(50, True) - np.asarray(nn[50]).astype(np.float32)).max())
def warp(x, v):  # x [H,W,3] prev frame, v [2,H,W] frac -> sample prev at p+v*(W,H)
    H, W = x.shape[:2]; gx, gy = np.meshgrid(np.arange(W), np.arange(H))
    mx = (gx + v[0] * W).astype(np.float32); my = (gy + v[1] * H).astype(np.float32)
    return cv2.remap(x, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
thr = 0.02 / 212  # 0.02 LR px, as frac of W
acc = {}
def add(k, v): acc.setdefault(k, []).append(v)
for t in range(44, 73):
    j = t - a0
    mh = np.stack([mot(s, False) for s in range(t - 4, t + 1)]); ml = np.stack([cv2.resize(np.moveaxis(mot(s, True), 0, -1), (1696, 960), interpolation=cv2.INTER_NEAREST).transpose(2, 0, 1) for s in range(t - 4, t + 1)])
    for tag, m in (("HR", mh), ("block", ml)):
        st = np.abs(m).max((0, 1)) < thr
        for cls, mk in (("static", st), ("moving", ~st)):
            if mk.sum() < 3000: continue
            e = lambda x, y: float(((x - y) ** 2)[mk].mean())
            add(f"{tag} {cls} frac", mk.mean()); add(f"{tag} {cls} GT flicker", e(gt[j], gt[j - 1])); add(f"{tag} {cls} mse ctx2", e(y2[j], gt[j])); add(f"{tag} {cls} mse ctx4", e(y4[j], gt[j]))
            add(f"{tag} {cls} oracle warpGT(t-1) mse", e(warp(gt[j - 1], (mh if tag == 'HR' else ml)[-1]), gt[j]))
for k in sorted(acc): print("%-40s %.6f" % (k, np.mean(acc[k])))
