# Public release: replaced machine-specific paths with portable defaults.
"""Paired comparison of stream-eval runs: python tools/compare_eval_runs.py REF=name_a,name_b VAR=name_c,name_d ...   (names = results/evals/<name>; comma = seeds, matched by position)
First argument is the reference. Prints per-run means, then per-video paired deltas (variant - reference) with sign counts and spread across seeds."""
import json, sys, numpy as np
R = "./results/evals"
def load(n):
    d = json.load(open(f"{R}/{n}/ctx8/val/metrics_psnr_ssim_lpips_dists.json"))["per_sample"]
    return {v: d[v] for v in sorted(d)}
groups = [(a.split("=")[0], a.split("=")[1].split(",")) for a in sys.argv[1:]]
data = {g: [load(n) for n in names] for g, names in groups}
ms = ["psnr", "ssim", "lpips", "dists"]
print(f"{'run':14s} " + " ".join(f"{m:>8s}" for m in ms) + "   (mean over 7 videos; per-seed in brackets)")
for g, runs in data.items():
    per = [[np.mean([r[v][m] for v in r]) for m in ms] for r in runs]
    print(f"{g:14s} " + " ".join(f"{np.mean([p[i] for p in per]):8.4f}" for i in range(4)) + "   " + " ".join("[" + ",".join(f"{p[i]:.3f}" for p in per) + "]" for i in (0, 2)))
ref = groups[0][0]
for g, runs in list(data.items())[1:]:
    print(f"\n{g} - {ref}  (paired per video, matched seeds; + is better for psnr/ssim, - for lpips/dists)")
    for m in ms:
        d = np.array([[r[v][m] - rr[v][m] for v in r] for r, rr in zip(runs, data[ref])])  # [seeds, videos]
        good = (d > 0) if m in ("psnr", "ssim") else (d < 0)
        print(f"  {m:6s} mean {d.mean():+.4f}  seed means {np.round(d.mean(1), 4).tolist()}  better in {good.sum()}/{d.size} (video,seed) pairs")
