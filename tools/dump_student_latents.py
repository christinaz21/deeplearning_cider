#!/usr/bin/env python3
"""Run the causal frame stream (student) over sampled windows of videos and save the raw DiT output latents x0.

Used to train a decoder on what the student really produces. Output: <out>/<stem>.npz with
  lat [K,16,h,w] float16 (x0 as returned by step_latent, i.e. before dividing by the VAE scaling factor), start (first frame index),
  warm (frames pushed but not saved, to fill the K/V cache).
All dsw flags as in tools/profile_stream.py (student config, depth/motion dirs, lr proj, stream flags, ...).
"""
import argparse, random, sys, time
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / "slurm"))
import dove_sliding_window as dsw  # noqa: E402


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--list", required=True, help="split file of LQ video paths relative to --data-root")
    pre.add_argument("--data-root", required=True)
    pre.add_argument("--out", required=True)
    pre.add_argument("--n-videos", type=int, default=64)
    pre.add_argument("--frames", type=int, default=64, help="saved frames per video")
    pre.add_argument("--warm", type=int, default=8)
    pre.add_argument("--seed", type=int, default=0)
    pre.add_argument("--fixed-start", type=int, default=-1, help=">=0: every video starts here (val)")
    own, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0], "--input-dir", own.data_root, "--output-dir", "/tmp/unused", *rest]
    args = dsw.parse_args(); dsw.validate_args(args)
    import av
    pipe, emb, dres, dcross, mcross = dsw.load_pipeline(args)
    runner = dsw.FrameStreamRunner(pipe, args, emb, dcross, mcross)
    saved = []
    orig = runner.step_latent
    def grab(*a, **k):
        x0 = orig(*a, **k); saved.append(x0.detach().to(torch.float16).cpu()); return x0
    runner.step_latent = grab
    # skip the decoder: we only want latents
    runner.tae = lambda x0, s: torch.zeros(1, 3, 1, 8, 8, device=x0.device)
    vids = [l.strip() for l in open(own.list) if l.strip()]
    rng = random.Random(own.seed); rng.shuffle(vids); vids = vids[: own.n_videos]
    out = Path(own.out); out.mkdir(parents=True, exist_ok=True)
    root = Path(own.data_root)
    t0 = time.time()
    for vi, rel in enumerate(vids):
        path = root / rel; stem = path.stem
        if (out / f"{stem}.npz").exists(): continue
        motion = np.load(Path(args.motion_dir) / f"{stem}.npy", mmap_mode="r")
        depth = np.load(Path(args.depth_dir) / f"{stem}.npy", mmap_mode="r") if args.depth_dir else None  # None: motion-only data (Wukong)
        n = motion.shape[0]; need = own.warm + own.frames
        start = own.fixed_start if own.fixed_start >= 0 else rng.randint(0, max(0, n - need))
        c = av.open(str(path)); frames = []
        for i, f in enumerate(c.decode(video=0)):
            if i < start: continue
            frames.append(f.to_rgb().to_ndarray())
            if len(frames) >= need: break
        c.close()
        runner.cache.reset() if runner.cache is not None else None
        runner.frames_seen = 0
        saved.clear()
        for i, fr in enumerate(frames):
            runner.push(fr, np.asarray(depth[start + i], dtype=np.float32) if depth is not None else None, np.asarray(motion[start + i], dtype=np.float32))
        lat = torch.cat(saved[own.warm:], 0).reshape(len(saved) - own.warm, *saved[0].shape[-3:]).numpy()
        np.savez(out / f"{stem}.npz", lat=lat, start=start + own.warm, warm=own.warm)
        print(f"[{vi + 1}/{len(vids)}] {stem} start={start} lat={lat.shape} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
