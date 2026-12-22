#!/usr/bin/env python3
"""Profile the cached frame stream (FrameStreamRunner) on real frames of one video.

Same flags as profile_sliding.py plus --frame-stream --stream-radius R --causal-attention. Prints per-stage times
(prepare_window, DiT forward, VAE decode, rest), internal module timers, and optionally a kernel table (--trace).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / "slurm")); sys.path.insert(0, str(REPO_ROOT / "tools"))
import dove_sliding_window as dsw  # noqa: E402
import profile_sliding as ps  # noqa: E402
from finetune.models.dove import frame_stream as fs  # noqa: E402


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--video", required=True); pre.add_argument("--warmup", type=int, default=12); pre.add_argument("--windows", type=int, default=8)
    pre.add_argument("--internals", action="store_true"); pre.add_argument("--trace", action="store_true")
    own, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0], "--input-dir", str(Path(own.video).parent), "--output-dir", "/tmp/unused", *rest]
    args = dsw.parse_args(); dsw.validate_args(args)
    import os
    torch.backends.cudnn.benchmark = os.environ.get('CUDNN_BENCH') == '1'
    import av
    pipe, emb, dres, dcross, mcross = dsw.load_pipeline(args)
    runner = dsw.FrameStreamRunner(pipe, args, emb, dcross, mcross)
    ps.TIMES.clear()
    runner.step_latent = ps.timed("dit step (step_latent)", runner.step_latent)
    pipe.transformer.forward = ps.timed("  transformer.forward", pipe.transformer.forward)
    pipe.decode_latents = ps.timed("vae_decode", pipe.decode_latents)
    if runner.tae is not None:  # --tae-decoder: the stream calls self.tae(x0, scaling_factor) instead of pipe.decode_latents
        _tae = runner.tae
        runner.tae = ps.timed("tae_decode", lambda *a, **k: _tae(*a, **k))
    dsw.prepare_window = ps.timed("prepare_window(cpu+h2d)", dsw.prepare_window)
    if own.internals:
        ps.install_internal_timers(pipe, dcross, mcross)
        fs.stream_frame_attention = ps.timed_inner("stream attention total", fs.stream_frame_attention)
        fs._flash_lse = ps.timed_inner("  stream: A flash (own frame)", fs._flash_lse)
        fs._efficient_lse = ps.timed_inner("  stream: B tiles mem-efficient", fs._efficient_lse)
        fs.FrameKVCache.rotated_k = ps.timed_inner("  stream: cache.rotated_k (RoPE ring)", fs.FrameKVCache.rotated_k)
        fs.FrameKVCache.begin_step = ps.timed_inner("  stream: cache.begin_step (per step)", fs.FrameKVCache.begin_step)
        fs.FrameKVCache.store = ps.timed_inner("  stream: cache.store", fs.FrameKVCache.store)
    path = Path(own.video); c = av.open(str(path)); need = own.warmup + own.windows + 2; frames = []
    for f in c.decode(video=0):
        frames.append(f.to_rgb().to_ndarray())
        if len(frames) >= need: break
    stem = path.stem
    depth = np.load(Path(args.depth_dir) / f"{stem}.npy", mmap_mode="r"); motion = np.load(Path(args.motion_dir) / f"{stem}.npy", mmap_mode="r")
    push = lambda i: runner.push(frames[i], np.asarray(depth[i], dtype=np.float32), np.asarray(motion[i], dtype=np.float32))
    for i in range(own.warmup): push(i)
    ps.TIMES.clear(); ps.INNER.clear(); wall = []
    for i in range(own.warmup, own.warmup + own.windows):
        torch.cuda.synchronize(); t = time.perf_counter(); push(i); torch.cuda.synchronize(); wall.append(time.perf_counter() - t)
    n, mw = len(wall), float(np.mean(wall))
    print(f"\n{n} pushes after {own.warmup} warmup; cache frames {args.condition_frames}, radius {args.stream_radius}")
    print(f"{'stage':36s} {'ms/frame':>9s} {'% wall':>7s}")
    for k, v in sorted(ps.TIMES.items(), key=lambda kv: -sum(kv[1])):
        m = sum(v) / n; print(f"{k:36s} {m * 1e3:9.0f} {100 * m / mw:6.1f}%")
    print(f"{'WALL per frame':36s} {mw * 1e3:9.0f}   peak alloc {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    if own.internals:
        print(f"\nInternal timers (ms per frame, summed over layers; nested rows overlap; sync overhead included):")
        for k, v in sorted(ps.INNER.items(), key=lambda kv: -sum(kv[1])):
            if k.startswith("vae."): continue
            print(f"  {k:62s} {sum(v) / n * 1e3:8.1f}  x{len(v) / n:.0f}")
    if own.trace:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            push(own.warmup + own.windows); torch.cuda.synchronize()
        print(f"\nTop CUDA kernels, one push (self CUDA ms):")
        rows = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)[:16]
        for e in rows: print(f"  {e.key[:78]:78s} {e.self_device_time_total / 1000:8.1f} ms  x{e.count}")
        print(f"  total CUDA {sum(e.self_device_time_total for e in prof.key_averages()) / 1000:.0f} ms")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
