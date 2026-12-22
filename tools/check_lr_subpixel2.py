# Public release: replaced machine-specific paths with portable defaults.
"""Do older LR frames carry information about HQ samples that LR_t (point decimation HQ[::8,::8]) did not sample?
Target: HQ_t[0::8,0::8] gray (off-lattice). Features: 3x3 nbhd of LR_t  vs  + 3x3 nbhd of LR_{t-1..t-K} (same pixel position).
Pixels where motion buffer ~0 for all of t-K..t (static). Ridge regression, train on some videos, test on others.
"""
import numpy as np, cv2, sys
D = "./data/dove_conditioned_960p_grid_x8/"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 8
names = [l.strip().split("/")[-1][:-4] for l in open(D + "splits/val_lq.txt") if l.strip()]
def gray(f): return (0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]).astype(np.float32) / 255
def read(p, idx=None):
    cap = cv2.VideoCapture(p); out = []; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if idx is None or i in idx: out.append(gray(f))
        i += 1
    return np.stack(out)
def nb(x):  # x [H,W] -> [H-2,W-2,9]
    return np.stack([x[a:x.shape[0] - 2 + a, b:x.shape[1] - 2 + b] for a in range(3) for b in range(3)], -1)
rows = []
for n in names:
    lr = read(D + f"videos/LQ-grid-x8/{n}.mkv")
    T = min(len(lr), 160); ts = list(range(K + 1, T, 3))
    hq = read(D + f"videos/HQ/{n}.mkv", set(ts))
    mot = np.load(D + f"conditions/motion_nn/{n}.npy", mmap_mode="r")
    X, Y, ST = [], [], []
    for j, t in enumerate(ts):
        h = hq[j]; H, W = lr[t].shape
        y = h[0:8 * H:8, 0:8 * W:8][1:-1, 1:-1]
        mag = [np.abs(np.asarray(mot[s]).astype(np.float32)).max(0) for s in range(t - K, t + 1)]
        st = (np.max(mag, 0) * 212 < 0.02)[1:-1, 1:-1]
        feats = [nb(lr[t - k]) for k in range(K + 1)]
        st = st & (feats[0].std(-1) > 0.03)  # textured px only (flat/black px are trivial)
        X.append(np.concatenate(feats, -1)[st]); Y.append(y[st])
    rows.append((np.concatenate(X), np.concatenate(Y))); print(n, rows[-1][0].shape, flush=True)
tr, te = rows[:5], rows[5:]
def fit(cols):
    Xt = np.concatenate([r[0][:, cols] for r in tr]); Yt = np.concatenate([r[1] for r in tr])
    Xt = np.c_[Xt, np.ones(len(Xt))]; w = np.linalg.solve(Xt.T @ Xt + 1e-3 * np.eye(Xt.shape[1]), Xt.T @ Yt)
    Xe = np.concatenate([r[0][:, cols] for r in te]); Ye = np.concatenate([r[1] for r in te])
    p = np.c_[Xe, np.ones(len(Xe))] @ w; mse = ((p - Ye) ** 2).mean()
    return mse, 10 * np.log10(1 / mse)

cur = list(range(9))
print("test px:", sum(len(r[1]) for r in te), "target var", np.concatenate([r[1] for r in te]).var())
for name, cols in [("LR_t 3x3", cur), ("LR_t + center of t-1", cur + [13]), ("LR_t + 3x3 t-1", list(range(18))), ("LR_t + 3x3 t-1..t-2", list(range(27))),
                   (f"LR_t + 3x3 t-1..t-{K}", list(range(9 * (K + 1))))]:
    m, p = fit(cols); print("%-28s mse %.6f  psnr %.2f dB" % (name, m, p))
# control: shuffled history (same position, different random time from same video is ~ static noise); use history from another video
