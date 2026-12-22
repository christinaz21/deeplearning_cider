# Public release: replaced machine-specific paths with portable defaults.
"""Splat oracle with FULL-RES motion (raw velocity EXR, 1696x960 nearest). For each current HR pixel X: Xprev = X + v_HR(X)*(W,H);
the past LR sample (HQ[t-1][8i+4, 8j+4]) within tol HR px of Xprev is a candidate measurement of HQ[t][X]. Ages 1..K chained via HR motion of older frames."""
import sys, subprocess, numpy as np, torch, av
V = "xess_2026-07-31-14-21-20_2560x1440_rgb"; D = "./data/dove_conditioned_960p_grid_x8"
tol = float(sys.argv[1]); K = int(sys.argv[2]); S, N = 8 + K, 16
dev = "cuda"; H, W = 960, 1696
def mot(t):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", f"fast_stream_work/hrvel/velocity_{t}.exr", "-vf", "scale=1696:960:flags=neighbor", "-f", "rawvideo", "-pix_fmt", "gbrapf32le", "-"])
    a = np.frombuffer(raw, dtype="<f4").reshape(4, H, W); return torch.from_numpy(np.stack([a[2], a[0]]).copy()).to(dev)  # (x,y) fractions
def rd(p, s, n, fmt="rgb24"):
    c = av.open(p); o = []
    for i, f in enumerate(c.decode(video=0)):
        if i < s: continue
        o.append(f.to_ndarray(format=fmt))
        if len(o) >= n: break
    c.close(); return torch.from_numpy(np.stack(o)).to(dev).float()
lo = S - K
hq = rd(f"{D}/videos/HQ/{V}.mkv", lo, N + K); lq = rd(f"{D}/videos/LQ-grid-x8/{V}.mkv", lo, N + K)
out = rd(f"results/evals/pft_v2/ctx8/val/{V}.mkv", S, N)
Y, X = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
h, w = lq.shape[1:3]
mv = {t: mot(t) for t in range(lo, S + N)}
tot = dict(n=0); cov = {a: 0 for a in range(1, K + 1)}; es = {a: 0. for a in cov}; em = {a: 0. for a in cov}; eb = {a: 0. for a in cov}; allm = 0.
anycov = 0; best_s = 0.; best_m = 0.; best_n = 0
for j in range(N):
    t = S + j; g = hq[t - lo]; m = out[j]; e_m = ((m - g) ** 2).mean(-1); allm += e_m.sum().item(); tot["n"] += H * W
    py, px = Y.clone(), X.clone(); alive = torch.ones(H, W, dtype=torch.bool, device=dev)
    cand_err = torch.full((H, W), 1e9, device=dev); got = torch.zeros(H, W, dtype=torch.bool, device=dev)
    for a in range(1, K + 1):
        # position in frame t-a+1 coords -> sample motion of frame t-a+1 at (nearest) current position, move to frame t-a
        iy = py.round().clamp(0, H - 1).long(); ix = px.round().clamp(0, W - 1).long()
        v = mv[t - a + 1]; py = py + v[1][iy, ix] * H; px = px + v[0][iy, ix] * W
        uy = py - 4; ux = px - 4; sy = torch.round(uy / 8); sx = torch.round(ux / 8)
        ok = ((uy - 8 * sy).abs() <= tol) & ((ux - 8 * sx).abs() <= tol) & (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
        own = ((Y - 4) % 8 == 0) & ((X - 4) % 8 == 0) & (a == 1)
        ok &= ~own
        s = lq[t - a - lo][sy.clamp(0, h - 1).long(), sx.clamp(0, w - 1).long()]
        e_s = ((s - g) ** 2).mean(-1)
        cov[a] += ok.sum().item(); es[a] += e_s[ok].sum().item(); em[a] += e_m[ok].sum().item()
        upd = ok & (e_s < cand_err); cand_err = torch.where(ok, torch.minimum(cand_err, e_s), cand_err); got |= ok
    anycov += got.sum().item(); best_n += got.sum().item(); best_m += e_m[got].sum().item(); best_s += cand_err[got].sum().item()
print(f"tol={tol} K={K}  (full-res motion, 1 val video, {N} frames)")
for a in range(1, K + 1): print(f" age {a}: coverage {100*cov[a]/tot['n']:.2f}%  sample MSE {es[a]/max(cov[a],1):.1f}  model MSE {em[a]/max(cov[a],1):.1f}")
print(f" any age: coverage {100*anycov/tot['n']:.2f}% of HR pixels; model MSE there {best_m/max(best_n,1):.1f}; best-candidate-in-hindsight MSE {best_s/max(best_n,1):.1f}; model MSE over all pixels {allm/tot['n']:.1f}")
