"""Process ONE 4K session (color/depth/velocity zips on scratch) into an xS dataset (--scale S, default 16: HQ 3840x2160, LQ 240x135; 18: HQ 3834x2160, LQ 213x120).

Source EXRs are 3840x2160. 3840 is not a multiple of 18 (2160 = 120 * 18 exactly), so 3 columns are cropped from each side:
HQ = 3834x2160 (= 213*18 x 120*18). LQ = the centre pixel (offset 9) of every 18x18 HQ block, the same point sampling as the
x8 set (pixel 4 of each 8x8 block, ffmpeg 'neighbor'). depth / velocity use the same grid (213x120), so the conditioning stays at 120 rows.

Colour: EXR read UNCLAMPED with OpenEXR -> exposure 1.0, Reinhard x/(1+x), ^(1/2.2), 8-bit -> ffv1 rgb24.
NO H.264 / NV12 step (data_plan option b): the legacy 12 Mbps x264 mimic would destroy 4K detail and was not closer to the legacy look anyway.
depth / velocity: same ffmpeg path as prepare_session_hpc.py (depth plane 2, velocity planes (2,0)), with a crop + 'neighbor' to 213x120.
Input zips are NEVER deleted (they are the permanent raw data).

usage: prepare_session_hpc_4k.py --zipdir D --stem S --scene SC --session SESS --out-root R --tmp T [--threads 8] [--max-frames N] [--min-frames 480]
Writes R/videos/HQ/S.mkv, R/videos/LQ-grid-x18/S.mkv, R/conditions/depth/S.npy, R/conditions/motion_nn/S.npy, R/records/S.json (last).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_session_hpc as psh                      # reuse extract_sequence / encode_planes / save_npy / count_frames

SRC_W, SRC_H = 3840, 2160
SCALE = 16                                             # set by configure(); x16 divides 3840x2160 exactly (HQ 3840x2160, LQ 240x135)
HQ_W = HQ_H = LQ_W = LQ_H = X0 = OFF = 0
CROP = ""


def configure(scale: int) -> None:
    """HQ = source cropped (centred) to a multiple of `scale`; LQ = centre pixel (offset scale//2) of every scale x scale block."""
    global SCALE, HQ_W, HQ_H, LQ_W, LQ_H, X0, OFF, CROP
    SCALE = scale
    HQ_W, HQ_H = SRC_W // scale * scale, SRC_H // scale * scale
    LQ_W, LQ_H = HQ_W // scale, HQ_H // scale
    X0, OFF = (SRC_W - HQ_W) // 2, scale // 2
    psh.LQ_W, psh.LQ_H = LQ_W, LQ_H                    # psh.encode_planes reads these module globals
    CROP = f"crop={HQ_W}:{HQ_H}:{X0}:0,scale={LQ_W}:{LQ_H}:flags=neighbor"


log = psh.log


def _tonemap(path: str):
    import OpenEXR
    ch = OpenEXR.File(path).channels()
    img = ch["RGBA"].pixels[..., :3] if "RGBA" in ch else np.stack([ch[c].pixels for c in "RGB"], -1)
    if img.shape[:2] != (SRC_H, SRC_W):
        raise ValueError(f"{path}: unexpected EXR size {img.shape}")
    img = np.ascontiguousarray(img[:, X0:X0 + HQ_W], dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError(f"{path}: non-finite values")
    s = np.maximum(np.float32(0), img)                                    # exposure 1.0
    rgb = (np.clip(np.power(s / (1 + s), np.float32(1 / 2.2)) * 255, 0, 255) + 0.5).astype(np.uint8)
    lq = np.ascontiguousarray(rgb[OFF::SCALE, OFF::SCALE])
    assert rgb.shape == (HQ_H, HQ_W, 3) and lq.shape == (LQ_H, LQ_W, 3), (rgb.shape, lq.shape)
    return rgb.tobytes(), lq.tobytes(), float((img > 1).mean())


def _ffv1(w: int, h: int, out: Path, extra: list[str]):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                             "-c:v", "ffv1", *extra, "-pix_fmt", "rgb24", str(out)], stdin=subprocess.PIPE)


def make_color(frames_dir: Path, n: int, hq_out: Path, lq_out: Path, threads: int) -> dict:
    hq_t, lq_t = hq_out.with_suffix(".tmp.mkv"), lq_out.with_suffix(".tmp.mkv")
    ehq = _ffv1(HQ_W, HQ_H, hq_t, ["-level", "3", "-slices", "24", "-slicecrc", "1"])
    elq = _ffv1(LQ_W, LQ_H, lq_t, [])
    paths = [str(frames_dir / f"color_{i}.exr") for i in range(n)]
    hi, B = [], threads * 2                                               # bounded batches: ffv1 at 4K is slower than the tone map
    with Pool(threads) as pool:
        for i in range(0, n, B):
            for h, l, frac in pool.map(_tonemap, paths[i:i + B]):
                ehq.stdin.write(h); elq.stdin.write(l); hi.append(frac)
    for e in (ehq, elq):
        e.stdin.close()
    if ehq.wait() != 0 or elq.wait() != 0:
        raise RuntimeError("ffv1 encode failed")
    hq_t.replace(hq_out); lq_t.replace(lq_out)
    return {"frac_exr_channels_gt1_mean": float(np.mean(hi)), "frac_exr_channels_gt1_max": float(np.max(hi))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zipdir", type=Path, required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--tmp", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: only process the first N frames")
    ap.add_argument("--scale", type=int, default=16, help="16: HQ 3840x2160 / LQ 240x135; 18: HQ 3834x2160 / LQ 213x120")
    ap.add_argument("--min-frames", type=int, default=480, help="sessions with fewer contiguous frames are skipped permanently")
    a = ap.parse_args()
    configure(a.scale)
    t0 = time.time()
    R, T, stem = a.out_root, a.tmp, a.stem
    T.mkdir(parents=True, exist_ok=True)
    paths = {"hq": R / "videos/HQ" / f"{stem}.mkv", "lq": R / f"videos/LQ-grid-x{SCALE}" / f"{stem}.mkv",
             "depth": R / "conditions/depth" / f"{stem}.npy", "motion": R / "conditions/motion_nn" / f"{stem}.npy",
             "rec": R / "records" / f"{stem}.json"}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    if paths["rec"].exists():
        log(f"{stem}: already done"); return
    rec = {"stem": stem, "scene": a.scene, "session": a.session, "scale": SCALE, "src_res": [SRC_W, SRC_H], "hq_res": [HQ_W, HQ_H], "lq_res": [LQ_W, LQ_H],
           "recipe": f"reinhard_e1.0_g2.2_unclamped+centrecrop{X0}+ffv1_rgb24+lq_centre{SCALE}"}
    try:
        cdir = T / "color"
        n = psh.extract_sequence(a.zipdir / "color.zip", cdir, "color")
        if n < a.min_frames and not a.max_frames:
            raise ValueError(f"only {n} frames (< {a.min_frames})")
        if a.max_frames:
            n = min(n, a.max_frames)
        log(f"{stem}: {n} color frames extracted ({time.time()-t0:.0f}s)")
        rec.update(make_color(cdir, n, paths["hq"], paths["lq"], a.threads))
        shutil.rmtree(cdir, ignore_errors=True)
        hq_n, lq_n = psh.count_frames(paths["hq"]), psh.count_frames(paths["lq"])
        if not (hq_n == lq_n == n):
            raise ValueError(f"frame mismatch: color={n} HQ={hq_n} LQ={lq_n}")
        log(f"{stem}: HQ/LQ done ({time.time()-t0:.0f}s)")
        ddir = T / "depth"
        nd = psh.extract_sequence(a.zipdir / "depth.zip", ddir, "depth")
        if nd < n:
            raise ValueError(f"depth frames {nd} < {n}")
        depth = psh.encode_planes(ddir, "depth", n, (2,), CROP)
        shutil.rmtree(ddir, ignore_errors=True)
        if depth.shape != (n, 1, LQ_H, LQ_W) or not np.isfinite(depth).all():
            raise ValueError(f"bad depth {depth.shape}")
        psh.save_npy(depth, paths["depth"])
        rec["depth_p99_5"] = float(np.percentile(depth[:: max(1, n // 8)].astype(np.float32), 99.5))
        vdir = T / "velocity"
        nv = psh.extract_sequence(a.zipdir / "velocity.zip", vdir, "velocity")
        if nv < n:
            raise ValueError(f"velocity frames {nv} < {n}")
        motion = psh.encode_planes(vdir, "velocity", n, (2, 0), CROP)
        shutil.rmtree(vdir, ignore_errors=True)
        if motion.shape != (n, 2, LQ_H, LQ_W) or not np.isfinite(motion).all():
            raise ValueError(f"bad motion {motion.shape}")
        psh.save_npy(motion, paths["motion"])
        rec["motion_abs_p99_5"] = float(np.percentile(np.abs(motion[:: max(1, n // 8)].astype(np.float32)), 99.5))
        rec.update({"frames": n, "seconds": round(time.time() - t0, 1), "hq_bytes": paths["hq"].stat().st_size, "status": "ok"})
        paths["rec"].write_text(json.dumps(rec))                       # written last = done marker
        log(f"{stem}: OK in {time.time()-t0:.0f}s")
    except Exception as e:
        for k in ("hq", "lq", "depth", "motion"):
            paths[k].unlink(missing_ok=True)
        log(f"{stem}: FAILED: {type(e).__name__}: {e}")
        if isinstance(e, ValueError):                                  # data problem: permanent, do not retry
            rec.update({"status": "skipped", "reason": f"{type(e).__name__}: {e}"[:400], "seconds": round(time.time() - t0, 1)})
            paths["rec"].write_text(json.dumps(rec))
            log(f"{stem}: SKIPPED permanently (recorded)")
            return
        raise
    finally:
        shutil.rmtree(T, ignore_errors=True)


if __name__ == "__main__":
    main()
