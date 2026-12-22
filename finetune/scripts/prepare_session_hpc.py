"""Process ONE Drive session (color/depth/velocity zips already downloaded) into the 960p x8 dataset layout, on HPC.

Recipe (validated 2026-11-07 against a legacy clip, see results/exr_color_test/RESULTS.md):
  color : EXR (linear float, read UNCLAMPED with OpenEXR; ffmpeg's EXR decoder clamps at 1.0) ->
          exposure 1.0, Reinhard x/(1+x), ^(1/2.2), 8-bit  (visualize_sequences.cpp ToneMap) ->
          NV12 with that tool's BT.601-limited coefficients and 2x2 chroma average ->
          x264 Baseline CBR 12M (mimics the Media Foundation Baseline encode of the legacy native MP4s) ->
          ffmpeg bilinear 1696x960 -> ffv1 rgb24 (source 2560x1440, or the 1707x960 XeSS-input dumps: odd width cropped to even, then the same bilinear to 1696x960) (HQ), then ffmpeg neighbor 212x120 -> ffv1 (LQ) [legacy steps].
  depth / velocity: identical to finetune/scripts/prepare_960p_depth_motion.py (ffmpeg, depth plane 2, velocity planes (2,0)).

usage: prepare_session_hpc.py --zipdir D --stem S --scene SC --session SESS --out-root R --tmp T [--threads 8] [--max-frames N]
Writes R/videos/HQ/S.mkv, R/videos/LQ-grid-x8/S.mkv, R/conditions/depth/S.npy, R/conditions/motion_nn/S.npy, R/records/S.json (last).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

W, H = 2560, 1440                      # source EXR size; set per session from the first frame (1707x960 for the 2026-11-07 XeSS-input dumps)
EW = W                                 # even width actually encoded (NV12 needs even dims: 1707 -> 1706, drops the last column)
HR_W, HR_H = 1696, 960
LQ_W, LQ_H = 212, 120


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def extract_sequence(archive: Path, dest: Path, prefix: str) -> int:
    """Same contract as prepare_960p_depth_motion.extract_sequence (contiguous <prefix>_N.exr)."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        frames = []
        for name in z.namelist():
            stem = Path(name).stem
            if stem.startswith(prefix + "_"):
                frames.append(int(stem.rsplit("_", 1)[1]))
        frames.sort()
        if not frames or frames != list(range(len(frames))):
            missing = sorted(set(range(frames[-1] + 1)) - set(frames))[:8] if frames else []
            raise ValueError(f"{archive.name} {prefix} frames not contiguous: count={len(frames)} first_missing={missing}")
        # flat extraction (entries are flat color_N.exr; strip any directory part defensively)
        for info in z.infolist():
            if info.is_dir() or not Path(info.filename).name.startswith(prefix + "_"):
                continue
            with z.open(info) as src, open(dest / Path(info.filename).name, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
    return len(frames)


# ---------------- color ----------------
def _tonemap_nv12(path: str) -> bytes:
    import OpenEXR
    ch = OpenEXR.File(path).channels()
    if "RGBA" in ch:
        img = ch["RGBA"].pixels[..., :3]
    else:
        img = np.stack([ch[c].pixels for c in "RGB"], -1)
    if img.shape[:2] != (H, W):
        raise ValueError(f"{path}: unexpected EXR size {img.shape}")
    img = np.ascontiguousarray(img[:, :EW], dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError(f"{path}: non-finite values")
    s = np.maximum(np.float32(0), img)                                    # exposure 1.0
    m = s / (1 + s)
    rgb = (np.clip(np.power(m, np.float32(1 / 2.2)) * 255, 0, 255) + 0.5).astype(np.uint8)
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    cl = lambda v: (np.clip(v, 0, 255) + 0.5).astype(np.uint8)
    y = cl(0.257 * r + 0.504 * g + 0.098 * b + 16)
    u = -0.148 * r - 0.291 * g + 0.439 * b + 128
    v = 0.439 * r - 0.368 * g - 0.071 * b + 128
    av = lambda c: (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2]) * np.float32(0.25)
    uv = np.stack([cl(av(u)), cl(av(v))], -1).reshape(H // 2, EW)
    return y.tobytes() + uv.tobytes(), float((img > 1).mean())


def detect_size(path: Path) -> tuple[int, int]:
    import OpenEXR
    ch = OpenEXR.File(str(path)).channels()
    img = ch["RGBA"].pixels if "RGBA" in ch else ch["R"].pixels
    return int(img.shape[1]), int(img.shape[0])


def make_color(frames_dir: Path, n: int, tmp: Path, hq_out: Path, lq_out: Path, threads: int) -> dict:
    native = tmp / "native.mp4"
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{EW}x{H}", "-r", "30", "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "baseline", "-preset", "medium",
         "-b:v", "12M", "-maxrate", "12M", "-bufsize", "12M", "-aq-mode", "0", str(native)],
        stdin=subprocess.PIPE)
    paths = [str(frames_dir / f"color_{i}.exr") for i in range(n)]
    hi = []
    with Pool(threads) as pool:
        for k, (buf, frac) in enumerate(pool.imap(_tonemap_nv12, paths, chunksize=2)):
            enc.stdin.write(buf)
            hi.append(frac)
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("x264 encode failed")
    # legacy steps (prepare_960p_from_native_rgb.py): bilinear to 1696x960 -> ffv1 rgb24; LQ = neighbor centres of each 8x8 block
    for src, dst, scale in ((native, hq_out, f"scale={HR_W}:{HR_H}:flags=bilinear"), (hq_out, lq_out, f"scale={LQ_W}:{LQ_H}:flags=neighbor")):
        tmpf = dst.with_suffix(".tmp.mkv")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-vf", scale, "-vsync", "0", "-an",
                        "-c:v", "ffv1", "-pix_fmt", "rgb24", str(tmpf)], check=True)
        tmpf.replace(dst)
    native.unlink(missing_ok=True)
    return {"frac_exr_channels_gt1_mean": float(np.mean(hi)), "frac_exr_channels_gt1_max": float(np.max(hi))}


def count_frames(path: Path) -> int:
    out = subprocess.check_output(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)], text=True)
    return int(out.strip().rstrip(","))


# ---------------- depth / velocity (legacy code path) ----------------
def encode_planes(scratch: Path, prefix: str, frames: int, channels: tuple[int, ...], filters: str) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-start_number", "0", "-i", str(scratch / f"{prefix}_%d.exr"), "-frames:v", str(frames),
               "-vf", filters, "-f", "rawvideo", "-pix_fmt", "gbrapf32le", "-"]
    raw = subprocess.check_output(command, stderr=subprocess.DEVNULL)
    frame_bytes = 4 * LQ_H * LQ_W * 4
    if len(raw) != frame_bytes * frames:
        raise RuntimeError(f"ffmpeg wrote {len(raw)} bytes, expected {frame_bytes * frames}")
    gbri = np.frombuffer(raw, dtype="<f4").reshape(frames, 4, LQ_H, LQ_W)
    return np.ascontiguousarray(gbri[:, list(channels)]).astype(np.float16)


def save_npy(arr: np.ndarray, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    t = out.with_suffix(".tmp.npy")
    np.save(t, arr)
    t.replace(out)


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
    ap.add_argument("--keep-zips", action="store_true", help="do not delete the input zips after extraction (zips are the permanent raw data)")
    ap.add_argument("--no-depth", action="store_true", help="session has no depth.zip: skip depth (writes no depth npy)")
    a = ap.parse_args()
    t0 = time.time()
    R, T, stem = a.out_root, a.tmp, a.stem
    T.mkdir(parents=True, exist_ok=True)
    paths = {"hq": R / "videos/HQ" / f"{stem}.mkv", "lq": R / "videos/LQ-grid-x8" / f"{stem}.mkv",
             "depth": R / "conditions/depth" / f"{stem}.npy", "motion": R / "conditions/motion_nn" / f"{stem}.npy",
             "rec": R / "records" / f"{stem}.json"}
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    if paths["rec"].exists():
        log(f"{stem}: already done"); return
    rec = {"stem": stem, "scene": a.scene, "session": a.session, "recipe": "reinhard_e1.0_g2.2_unclamped+nv12_tool+x264_baseline_cbr12M_noaq+bilinear960+ffv1"}
    try:
        # color
        cdir = T / "color"
        n = extract_sequence(a.zipdir / "color.zip", cdir, "color")
        (not a.keep_zips) and (a.zipdir / "color.zip").unlink(missing_ok=True)
        if a.max_frames:
            n = min(n, a.max_frames)
        global W, H, EW
        W, H = detect_size(cdir / "color_0.exr")
        if H not in (960, 1440) or abs(W / H - 16 / 9) > 0.01:
            raise ValueError(f"unsupported source size {W}x{H}")
        EW = W - (W % 2)
        rec["src_res"] = [W, H]
        log(f"{stem}: {n} color frames extracted, source {W}x{H} -> encode {EW}x{H} ({time.time()-t0:.0f}s)")
        rec.update(make_color(cdir, n, T, paths["hq"], paths["lq"], a.threads))
        shutil.rmtree(cdir, ignore_errors=True)
        hq_n, lq_n = count_frames(paths["hq"]), count_frames(paths["lq"])
        if not (hq_n == lq_n == n):
            raise ValueError(f"frame mismatch: color={n} HQ={hq_n} LQ={lq_n}")
        log(f"{stem}: HQ/LQ done ({time.time()-t0:.0f}s)")
        # depth
        if not a.no_depth:
            ddir = T / "depth"
            nd = extract_sequence(a.zipdir / "depth.zip", ddir, "depth")
            (not a.keep_zips) and (a.zipdir / "depth.zip").unlink(missing_ok=True)
            if nd < n:
                raise ValueError(f"depth frames {nd} < {n}")
            depth = encode_planes(ddir, "depth", n, (2,), f"scale={HR_W}:{HR_H}:flags=bilinear,scale={LQ_W}:{LQ_H}:flags=neighbor")
            shutil.rmtree(ddir, ignore_errors=True)
            if depth.shape != (n, 1, LQ_H, LQ_W) or not np.isfinite(depth).all():
                raise ValueError(f"bad depth {depth.shape}")
            save_npy(depth, paths["depth"])
            rec["depth_p99_5"] = float(np.percentile(depth[:: max(1, n // 8)].astype(np.float32), 99.5))
        # velocity
        vdir = T / "velocity"
        nv = extract_sequence(a.zipdir / "velocity.zip", vdir, "velocity")
        (not a.keep_zips) and (a.zipdir / "velocity.zip").unlink(missing_ok=True)
        if nv < n:
            raise ValueError(f"velocity frames {nv} < {n}")
        motion = encode_planes(vdir, "velocity", n, (2, 0), f"scale={HR_W}:{HR_H}:flags=neighbor,scale={LQ_W}:{LQ_H}:flags=neighbor")
        shutil.rmtree(vdir, ignore_errors=True)
        if motion.shape != (n, 2, LQ_H, LQ_W) or not np.isfinite(motion).all():
            raise ValueError(f"bad motion {motion.shape}")
        save_npy(motion, paths["motion"])
        rec["motion_abs_p99_5"] = float(np.percentile(np.abs(motion[:: max(1, n // 8)].astype(np.float32)), 99.5))
        rec.update({"frames": n, "seconds": round(time.time() - t0, 1), "hq_bytes": paths["hq"].stat().st_size, "status": "ok"})
        paths["rec"].write_text(json.dumps(rec))                       # written last = done marker
        log(f"{stem}: OK in {time.time()-t0:.0f}s")
    except Exception as e:                                             # leave no half-written outputs behind
        for k in ("hq", "lq", "depth", "motion"):
            paths[k].unlink(missing_ok=True)
        log(f"{stem}: FAILED: {type(e).__name__}: {e}")
        if isinstance(e, ValueError):                                  # data problem (gaps/mismatch/corrupt): permanent, do not retry
            rec.update({"status": "skipped", "reason": f"{type(e).__name__}: {e}"[:400], "seconds": round(time.time() - t0, 1)})
            paths["rec"].write_text(json.dumps(rec))
            log(f"{stem}: SKIPPED permanently (recorded)")
            return
        raise
    finally:
        shutil.rmtree(T, ignore_errors=True)


if __name__ == "__main__":
    main()
