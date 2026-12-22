"""Signed Wukong motion from the RAW velocity EXRs (replaces the ffmpeg path that clamped to [0,1] -> unsigned/saturated).
Raw velocity EXR: signed pixel units at 2560x1440, channels R=x, G=y.  Output npy float16 (n,2,120,212): SIGN*(vx/2560, vy/1440) = fraction of the frame,
sampled like the LQ colour (point sample of the centre of each 8x8 HQ block: HQ=bilinear 2560x1440->1696x960, LQ=neighbor 212x120).
usage: prep_motion_signed.py --zip velocity.zip --out S.npy [--frames N] [--sign 1] [--workers 8] [--tmp DIR]"""
import argparse, json, os, shutil, sys, tempfile, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np

W, H, LQ_W, LQ_H, HR_W, HR_H = 2560, 1440, 212, 120, 1696, 960
XS = np.floor((8 * np.arange(LQ_W) + 4.5) * W / HR_W).astype(int).clip(0, W - 1)
YS = np.floor((8 * np.arange(LQ_H) + 4.5) * H / HR_H).astype(int).clip(0, H - 1)

def _one(args):
    zpath, name, tmp = args
    import OpenEXR
    p = Path(tmp) / Path(name).name
    with zipfile.ZipFile(zpath) as z, z.open(name) as s, open(p, "wb") as d: shutil.copyfileobj(s, d, 1 << 22)
    try:
        ch = OpenEXR.File(str(p)).channels()
        if "RGBA" in ch: img = ch["RGBA"].pixels
        else: img = np.stack([ch[c].pixels for c in "RGBA" if c in ch], -1)
        if img.shape[:2] != (H, W): raise ValueError(f"{name}: size {img.shape}")
        v = img[..., :2].astype(np.float32)                    # R=x, G=y
        if not np.isfinite(v).all(): raise ValueError(f"{name}: non-finite")
        return np.stack([v[YS][:, XS, 0] / W, v[YS][:, XS, 1] / H]).astype(np.float32)
    finally:
        p.unlink(missing_ok=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True); ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--sign", type=float, default=1.0); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--tmp", default=None)
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as z:
        idx = {}
        for n in z.namelist():
            s = Path(n).stem
            if s.startswith("velocity_"): idx[int(s.rsplit("_", 1)[1])] = n
    n = len(idx)
    if sorted(idx) != list(range(n)): raise ValueError("velocity frames not contiguous")
    if a.frames: n = min(n, a.frames)
    tmp = tempfile.mkdtemp(dir=a.tmp)
    try:
        with Pool(a.workers) as pool: out = pool.map(_one, [(a.zip, idx[i], tmp) for i in range(n)], chunksize=4)
    finally: shutil.rmtree(tmp, ignore_errors=True)
    m = (a.sign * np.stack(out)).astype(np.float16)
    if not np.isfinite(m.astype(np.float32)).all(): raise ValueError("non-finite output")
    f = m[:: max(1, n // 8)].astype(np.float32); ab = np.abs(f)
    st = {"frames": n, "min": float(f.min()), "max": float(f.max()), "abs_p99": float(np.percentile(ab, 99)), "abs_p99_5": float(np.percentile(ab, 99.5)),
          "frac_neg": float((f < 0).mean()), "frac_zero": float((f == 0).mean()), "sign": a.sign}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); t = Path(a.out).with_suffix(".tmp.npy"); np.save(t, m); t.replace(a.out)
    print(json.dumps(st))
    Path(a.out).with_suffix(".json").write_text(json.dumps(st))

if __name__ == "__main__": main()
