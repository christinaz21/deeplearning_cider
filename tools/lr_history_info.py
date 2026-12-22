"""Does warped LR history carry information about GT HR detail that the current LR frame lacks?

Ridge regression (one linear map per 8x8 sub-pixel phase, shared across the image) from local LR luminance patches to
the HR residual GT - bicubic(LR_t). Features: current 5x5 patch  vs  current + warped previous 4 frames (3x3 each).
Fit on some videos, test on held-out videos; control = history from another time (>=40 frames away) in the same video.
R^2 is reported on high-frequency 8x8 blocks (top 30% by GT HF energy) and on the rest.
"""
import sys, os, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "tools"); sys.path.insert(0, ".")
import detail_memory as dm
from finetune.models.dove.warp_input import warped_context

D = sys.argv[1]
K = 4
V = dm.Data(D, "val", mmap=False)
rng = np.random.RandomState(0)
lum = lambda x: (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]


def patches(x, r):  # x [1,1,h,w] -> [h*w, (2r+1)^2], centered on the pixel, edge replicate
    p = F.unfold(F.pad(x, (r,) * 4, mode="replicate"), 2 * r + 1)[0].T
    return p


def feats(vi, t, t_hist, with_hist):
    lr, mo = V.history(vi, t, K)
    cur = lum(dm.tt(lr[K:K + 1], "cpu"))  # [1,1,h,w]
    f = [patches(cur, 2) - cur.flatten()[:, None]]
    if with_hist:
        lrh, moh = V.history(vi, t_hist, K)
        hist = lum(dm.tt(lrh, "cpu"))  # frames t_h-K..t_h
        m = torch.cat([torch.zeros(1, 2, *dm.LR_HW), torch.from_numpy(moh).float()])  # align motion with frames
        w = warped_context(hist, m, K, dm.LR_HW)  # [1,K,h,w] previous frames warped into t_h
        # if the history is from another time, re-express it relative to the current frame position (no warping possible)
        for j in range(K):
            f.append(patches(w[:, j:j + 1], 1) - cur.flatten()[:, None])
    return torch.cat(f, 1), cur


def target(r, cur):
    gt = lum(dm.tt(V.gt[r:r + 1], "cpu"))
    up = F.interpolate(cur, scale_factor=8, mode="bicubic", align_corners=False)
    res = F.pixel_unshuffle(gt - up, 8)[0].flatten(1).T  # [h*w, 64]
    h = dm.hf_energy(gt.expand(-1, 3, -1, -1))
    blk = F.avg_pool2d(h, 8)[0, 0].flatten()
    return res, blk


vids = list(range(len(V.meta)))
test_v = {5, 6}
rows = {}
for vi, t, r in V.items:
    rows.setdefault(vi, []).append((t, r))

def collect(mode, vset):
    X, T, B = [], [], []
    for vi in vset:
        for t, r in rows[vi]:
            if mode == "cur":
                f, cur = feats(vi, t, t, False)
            elif mode == "hist":
                f, cur = feats(vi, t, t, True)
            else:  # shuffled time history (same video)
                cands = [u for u in range(K, V.meta[vi]["n"]) if abs(u - t) >= 40]
                f, cur = feats(vi, t, int(rng.choice(cands)), True)
            res, blk = target(r, cur)
            X.append(f); T.append(res); B.append(blk)
    return torch.cat(X).double(), torch.cat(T).double(), torch.cat(B)

train_v = [v for v in vids if v not in test_v]
out = {}
fits = {}
for mode in ("cur", "hist"):
    X, T, B = collect(mode, train_v)
    q = torch.quantile(B, 0.7)
    sel = B >= q  # fit on HF blocks only
    Xs = torch.cat([X[sel], torch.ones(int(sel.sum()), 1, dtype=torch.double)], 1)
    A = Xs.T @ Xs + 1e-3 * Xs.shape[0] * torch.eye(Xs.shape[1], dtype=torch.double)
    fits[mode] = (torch.linalg.solve(A, Xs.T @ T[sel]), q)
    print(mode, "fit on", int(sel.sum()), "blocks, feats", X.shape[1], flush=True)

for mode in ("cur", "hist", "hist_shuf"):
    X, T, B = collect("hist" if mode == "hist_shuf" and False else ("shuf" if mode == "hist_shuf" else mode), list(test_v))
    key = "cur" if mode == "cur" else "hist"
    W, q = fits[key]
    Xs = torch.cat([X, torch.ones(len(X), 1, dtype=torch.double)], 1)
    P = Xs @ W
    hf = B >= torch.quantile(B, 0.7)
    for name, m in (("HF blocks", hf), ("other blocks", ~hf)):
        mse = ((P[m] - T[m]) ** 2).mean().item()
        var = (T[m] ** 2).mean().item()
        out[f"{mode} | {name}"] = dict(mse_vs_bicubic=var, mse=mse, r2=1 - mse / var)
print(f"{'model | region':32s} {'R^2 of GT-bicubic residual':>28s}")
for k, v in out.items():
    print(f"{k:32s} {v['r2']:28.4f}   (mse {v['mse']:.3e} vs {v['mse_vs_bicubic']:.3e})")
json.dump(out, open("results/history_gain/lr_history_info.json", "w"), indent=1)
