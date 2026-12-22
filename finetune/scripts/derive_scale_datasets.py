"""Derive the three extra scale datasets for ONE clip from the processed 960p x8 dataset (CPU only, no raw data needed).

  A  x8_60p_480p    HQ 848x480,   LQ 106x60  (x8)    cond 60p
  B  x16_60p_960p   HQ 1696x960,  LQ 106x60  (x16)   cond 60p
  C  x4_120p_480p   HQ 848x480,   LQ 212x120 (x4)    cond 120p (the existing arrays, unchanged)

HQ480 = ffmpeg bilinear 2x down of the 960p HQ (same filter as the legacy 1696x960 step). LQ = exact numpy subsample HQ[s/2::s, s/2::s] (pixel 4 of every 8x8 block = the legacy convention).
60p depth/motion = 2x2 mean of the 120p arrays: 120p pixel i sits at 960p row 8i+4, so rows 2j,2j+1 sit at 16j+4 and 16j+12 and their
mean is centred on 16j+8, the 60p sample position for both x16 (960p) and x8 (480p). (Averaging blurs depth/velocity edges slightly.)
Layout per root: videos/HQ, videos/LQ-grid-x<s>, conditions/depth, conditions/motion_nn (symlinks into <base>/shared/ where shared), records/.
"""
import argparse, json, os, subprocess, time
from pathlib import Path
import numpy as np

def ff(src, dst, vf):
    tmp = dst.with_suffix(".tmp.mkv"); dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-vf", vf, "-vsync", "0", "-an", "-c:v", "ffv1", "-pix_fmt", "rgb24", "-threads", "4", str(tmp)], check=True)
    tmp.replace(dst)

def lq_exact(src, dst, s, w, h):
    """LR = HQ[s/2::s, s/2::s] exactly (decode raw -> numpy slice -> ffv1); ffmpeg's `neighbor` scaler is not an exact subsample for every size."""
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_suffix(".tmp.mkv"); lw, lh = w // s, h // s
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:v:0", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{lw}x{lh}", "-r", "30", "-i", "-", "-an", "-c:v", "ffv1", "-pix_fmt", "rgb24", str(tmp)], stdin=subprocess.PIPE)
    fb = w * h * 3
    while True:
        buf = dec.stdout.read(fb)
        if not buf: break
        if len(buf) != fb: raise RuntimeError("short frame")
        enc.stdin.write(np.ascontiguousarray(np.frombuffer(buf, np.uint8).reshape(h, w, 3)[s // 2::s, s // 2::s]).tobytes())
    enc.stdin.close(); assert enc.wait() == 0 and dec.wait() == 0
    tmp.replace(dst)

def nframes(p):
    return int(subprocess.check_output(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(p)], text=True).strip().rstrip(","))

def link(target, link_path):
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists(): link_path.unlink()
    link_path.symlink_to(target)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", type=Path, required=True); ap.add_argument("--out-base", type=Path, required=True); ap.add_argument("--stem", required=True)
    a = ap.parse_args(); t0 = time.time(); B = a.out_base; stem = a.stem
    hq960 = (a.src / "videos/HQ" / f"{stem}.mkv").resolve(); lq120_src = (a.src / "conditions/depth" / f"{stem}.npy").resolve()
    dep120, mot120 = lq120_src, (a.src / "conditions/motion_nn" / f"{stem}.npy").resolve()
    roots = {"A": B / "x8_60p_480p", "B": B / "x16_60p_960p", "C": B / "x4_120p_480p"}
    if (B / "records" / f"{stem}.json").exists(): print(stem, "already done"); return
    sh = B / "shared"
    hq480 = sh / "hq480" / f"{stem}.mkv"
    if not hq480.exists(): ff(hq960, hq480, "scale=848:480:flags=bilinear")
    lq = {"A": (hq480, "LQ-grid-x8", 8, 848, 480), "B": (hq960, "LQ-grid-x16", 16, 1696, 960), "C": (hq480, "LQ-grid-x4", 4, 848, 480)}
    for k, (src, d, sc, w, h) in lq.items():
        out = roots[k] / "videos" / d / f"{stem}.mkv"
        if not out.exists(): lq_exact(src, out, sc, w, h)
    link(hq480, roots["A"] / "videos/HQ" / f"{stem}.mkv"); link(hq480, roots["C"] / "videos/HQ" / f"{stem}.mkv"); link(hq960, roots["B"] / "videos/HQ" / f"{stem}.mkv")
    n = nframes(hq960); shapes = {}
    for name, srcnpy in (("depth", dep120), ("motion_nn", mot120)):
        x = np.load(srcnpy, mmap_mode="r")
        if x.shape[0] != n or x.shape[-2:] != (120, 212): raise ValueError(f"{stem} {name} shape {x.shape} vs {n} frames")
        out60 = sh / "cond60" / name / f"{stem}.npy"
        if not out60.exists():
            y = np.empty((x.shape[0], x.shape[1], 60, 106), np.float16)
            for i in range(0, x.shape[0], 64):
                c = np.asarray(x[i:i + 64], dtype=np.float32); y[i:i + 64] = c.reshape(c.shape[0], c.shape[1], 60, 2, 106, 2).mean((3, 5)).astype(np.float16)
            if not np.isfinite(y).all(): raise ValueError(f"{stem} non-finite {name}")
            out60.parent.mkdir(parents=True, exist_ok=True); t = out60.with_suffix(".tmp.npy"); np.save(t, y); t.replace(out60)
        for k in ("A", "B"): link(out60, roots[k] / "conditions" / name / f"{stem}.npy")
        link(srcnpy, roots["C"] / "conditions" / name / f"{stem}.npy"); shapes[name] = list(np.load(out60, mmap_mode="r").shape)
    for k, (src, d, *_) in lq.items():
        m = nframes(roots[k] / "videos" / d / f"{stem}.mkv"); h = nframes(roots[k] / "videos/HQ" / f"{stem}.mkv")
        if not (m == h == n): raise ValueError(f"{stem} {k}: frames LQ {m} HQ {h} src {n}")
    (B / "records").mkdir(parents=True, exist_ok=True)
    (B / "records" / f"{stem}.json").write_text(json.dumps({"stem": stem, "frames": n, "cond60_shapes": shapes, "seconds": round(time.time() - t0, 1)}))
    print(stem, "OK", round(time.time() - t0), "s")

if __name__ == "__main__":
    main()
