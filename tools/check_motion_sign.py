"""Check sign/units of a motion npy against real frame-to-frame movement: warp frame t-1 with +/-(f*motion) (repo convention: prev sampled at p+v(p), v = fraction of the LR frame)
and compare the error to cur frame (area-downscaled HQ video, so it is alias-free). usage: check_motion_sign.py MOTION.npy HQ.mkv [t0 t1]"""
import sys, subprocess, numpy as np, torch
sys.path.insert(0, ".")
from finetune.models.dove.buffer_features import warp_prev
m = np.load(sys.argv[1]).astype(np.float32); hq = sys.argv[2]; t0, t1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (5, 200)
raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", hq, "-vf", "scale=212:120:flags=area,format=gray", "-f", "rawvideo", "-"])
g = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, 1, 120, 212).astype(np.float32) / 255)
n = min(len(g), len(m)); print("frames", n); sc = 0.035980224609375; res = {}
for t in range(t0, min(t1, n)):
    cur, prev, mo = g[t:t + 1], g[t - 1:t], torch.from_numpy(m[t:t + 1])
    res.setdefault("none", []).append((prev - cur)[..., 6:-6, 6:-6].abs().mean().item())
    for s in (1, -1):
        for f in (0.5, 1.0, 2.0):
            w = warp_prev(prev, s * f * mo / sc, sc); res.setdefault((s, f), []).append((w - cur)[..., 6:-6, 6:-6].abs().mean().item())
for k, v in res.items(): print(k, "%.5f" % np.mean(v))
