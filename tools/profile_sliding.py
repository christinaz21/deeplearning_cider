#!/usr/bin/env python3
"""Per-stage speed/memory profile of slurm/dove_sliding_window.py.

Takes the same CLI flags as dove_sliding_window.py plus --video, --warmup,
--windows, --stride-sweep and --trace. Times VAE encode, conditioner kwargs,
transformer, VAE decode and host-side work for real windows of one video.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "slurm"))
import dove_sliding_window as dsw  # noqa: E402

TIMES: dict[str, list[float]] = defaultdict(list)
PEAKS: dict[str, float] = {}


def timed(name, fn):
    def wrapper(*a, **k):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        TIMES[name].append(time.perf_counter() - t)
        STAGE_RESERVED[name] = torch.cuda.memory_reserved() / 2**30
        PEAKS[name] = max(PEAKS.get(name, 0), (torch.cuda.max_memory_allocated() - base) / 2**30)
        return out
    return wrapper


INNER: dict[str, list[float]] = defaultdict(list)
STAGE_RESERVED: dict[str, float] = {}


def hook_module(module, name):
    """Inclusive sync'd timer on a module's forward; per-call times go to INNER[name]."""
    starts = []

    def pre(_m, _a, _k=None):
        torch.cuda.synchronize(); starts.append(time.perf_counter())

    def post(_m, _a, _o, _k=None):
        torch.cuda.synchronize(); INNER[name].append(time.perf_counter() - starts.pop())

    module.register_forward_pre_hook(pre)
    module.register_forward_hook(post)


def install_internal_timers(pipe, dcross, mcross):
    tr = pipe.transformer
    for n in ("patch_embed", "time_embedding", "embedding_dropout", "norm_final", "norm_out", "proj_out"):
        if hasattr(tr, n) and isinstance(getattr(tr, n), torch.nn.Module):
            hook_module(getattr(tr, n), f"dit.{n}")
    for blk in tr.transformer_blocks:
        hook_module(blk, "dit.block (total)")
        hook_module(blk.attn1, "dit.block.attn1 (self+depth+motion)")
        hook_module(blk.ff, "dit.block.ff")
        hook_module(blk.norm1, "dit.block.norm1")
        hook_module(blk.norm2, "dit.block.norm2")
        for n in ("to_q", "to_k", "to_v"):
            hook_module(getattr(blk.attn1, n), "dit.attn.qkv proj")
        hook_module(blk.attn1.to_out[0], "dit.attn.out proj")
    if dcross is not None:
        dcross.depth_attend = timed_inner("dit.attn.depth branch (kv proj+local attn+out)", dcross.depth_attend)
    if mcross is not None:
        mcross.motion_attend = timed_inner("dit.attn.motion branch (kv proj+local attn+out)", mcross.motion_attend)
    import torch.nn.functional as F
    F.scaled_dot_product_attention = timed_inner("sdpa (all calls, incl. clip-token attends)", F.scaled_dot_product_attention)
    from finetune.models.dove import sparse_ctx as sc  # local-attention fast path (SPARSE_CTX=local)
    sc.local_tiled_attention = timed_inner("attn.local_tiled total (A + halo gather + B + merge + text)", sc.local_tiled_attention)
    sc._flash_lse = timed_inner("  local: A flash (own frame + text)", sc._flash_lse)
    sc._efficient_lse = timed_inner("  local: B tiles mem-efficient (per query frame)", sc._efficient_lse)
    vae = pipe.vae
    for part_name, part in (("enc", vae.encoder), ("dec", vae.decoder)):
        for n, m in part.named_children():
            if isinstance(m, torch.nn.ModuleList):
                for i, sub in enumerate(m):
                    hook_module(sub, f"vae.{part_name}.{n}[{i}]")
            else:
                hook_module(m, f"vae.{part_name}.{n}")


def timed_inner(name, fn):
    def wrapper(*a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize(); INNER[name].append(time.perf_counter() - t)
        return out
    return wrapper


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--video", required=True)
    pre.add_argument("--warmup", type=int, default=2)
    pre.add_argument("--windows", type=int, default=5)
    pre.add_argument("--internals", action="store_true", help="Per-module timers inside DiT and VAE (adds sync overhead).")
    pre.add_argument("--mem-trace", action="store_true", help="Print allocated/reserved memory after every window, with the reserved GB after each stage.")
    pre.add_argument("--empty-each-window", action="store_true", help="torch.cuda.empty_cache() after every window.")
    pre.add_argument("--trace", default=None, help="Write a chrome trace of one window here.")
    own, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0], "--input-dir", str(Path(own.video).parent), "--output-dir", "/tmp/unused", *rest]
    args = dsw.parse_args()
    dsw.validate_args(args)

    import av
    pipe, emb, dres, dcross, mcross = dsw.load_pipeline(args)
    torch.cuda.synchronize()
    print(f"weights resident: {torch.cuda.memory_allocated() / 2**30:.2f} GB")

    pipe.vae.encode = timed("vae_encode", pipe.vae.encode)
    pipe.transformer.forward = timed("transformer", pipe.transformer.forward)
    pipe.decode_latents = timed("vae_decode", pipe.decode_latents)
    if dcross is not None:
        dcross.attention_kwargs = timed("depth_kwargs", dcross.attention_kwargs)
    if mcross is not None:
        mcross.attention_kwargs = timed("motion_kwargs", mcross.attention_kwargs)
    dsw.prepare_window = timed("prepare_window(cpu+h2d)", dsw.prepare_window)
    if args.per_frame_latents:
        print("per-frame latents: VAE encode/decode timers cover only the new frame(s)")

    if own.internals:
        install_internal_timers(pipe, dcross, mcross)
    path = Path(own.video)
    c = av.open(str(path))
    frames = []
    need = args.condition_frames + args.predict_frames * (own.warmup + own.windows) + 1
    for f in c.decode(video=0):
        frames.append(f.to_rgb().to_ndarray())
        if len(frames) >= need:
            break
    depth = np.load(Path(args.depth_dir) / f"{path.stem}.npy", mmap_mode="r") if args.depth_dir else None
    motion = np.load(Path(args.motion_dir) / f"{path.stem}.npy", mmap_mode="r") if args.motion_dir else None

    latent_cache: dict[int, torch.Tensor] = {}

    history_module = getattr(pipe, "history_cross_attn", None)

    def window(i):
        if history_module is not None:
            # One new frame per step; the previous `history_frames` LR latents are the history. Use --warmup >= history_frames.
            asf = lambda a: [np.asarray(a[i], dtype=np.float32)] if a is not None else None
            history = [latent_cache[k] for k in range(max(0, i - history_module.history_frames), i)]
            out, new = dsw.run_window_history(pipe, [frames[i]], asf(depth), args, emb, history, dcross, asf(motion), mcross)
            latent_cache[i] = new[0]
            return out
        s = i * args.predict_frames
        lo, hi = s, s + args.condition_frames + args.predict_frames
        sl = lambda a: [np.asarray(a[k], dtype=np.float32) for k in range(lo, hi)] if a is not None else None
        if args.per_frame_latents:
            # Window 0 has no cached context, so it encodes everything; later windows only the new frame(s).
            first_new = lo if i == 0 else hi - args.predict_frames
            history = [latent_cache[k] for k in range(lo, first_new)]
            out, new = dsw.run_window_per_frame(
                pipe, frames[lo:hi], sl(depth), args, emb, history, dcross, sl(motion), mcross
            )
            latent_cache.update({first_new + j: l for j, l in enumerate(new)})
            return out
        return dsw.run_window(pipe, frames[lo:hi], None, sl(depth), args, emb, dres, dcross, sl(motion), mcross)

    def report(i):
        if own.empty_each_window:
            torch.cuda.empty_cache()
        if own.mem_trace:
            stages = " ".join(f"{k.split('(')[0]}={v:.0f}" for k, v in STAGE_RESERVED.items() if k in ("vae_encode", "transformer", "vae_decode"))
            print(f"window {i:3d}: allocated {torch.cuda.memory_allocated() / 2**30:5.1f} GB, "
                  f"reserved {torch.cuda.memory_reserved() / 2**30:6.1f} GB (after stages: {stages})", flush=True)

    for i in range(own.warmup):
        window(i)
        report(i)
    TIMES.clear(); PEAKS.clear(); INNER.clear()
    torch.cuda.reset_peak_memory_stats()
    wall = []
    for i in range(own.warmup, own.warmup + own.windows):
        torch.cuda.synchronize(); t = time.perf_counter()
        window(i)
        torch.cuda.synchronize(); wall.append(time.perf_counter() - t)
        report(i)
    total_peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30

    n = len(wall)
    print(f"\n{n} windows, {args.condition_frames}+{args.predict_frames} frames each, "
          f"{args.predict_frames} emitted/window")
    print(f"{'stage':28s} {'ms/window':>10s} {'% wall':>7s} {'peak +GB':>9s}")
    mw = np.mean(wall)
    for k, v in sorted(TIMES.items(), key=lambda kv: -sum(kv[1])):
        m = sum(v) / n
        print(f"{k:28s} {m * 1e3:10.0f} {100 * m / mw:6.1f}% {PEAKS[k]:9.2f}")
    print(f"{'WALL':28s} {mw * 1e3:10.0f}")
    print(f"per emitted frame: {mw / args.predict_frames * 1e3:.0f} ms; peak allocated {total_peak:.1f} GB, reserved {reserved:.1f} GB")

    if own.internals:
        print(f"\nInternal timers, ms per window (inclusive; nested rows overlap; sums across all layers/tiles):")
        print(f"{'module':58s} {'ms/win':>8s} {'calls/win':>9s} {'ms/call':>8s}")
        for k, v in sorted(INNER.items()):
            print(f"{k:58s} {sum(v) / n * 1e3:8.1f} {len(v) / n:9.1f} {sum(v) / len(v) * 1e3:8.2f}")

    if own.trace:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            window(own.warmup + own.windows)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=60))
        prof.export_chrome_trace(own.trace)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
