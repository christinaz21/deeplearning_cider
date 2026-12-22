#!/usr/bin/env python3
"""Cached frame stream vs recomputed causal window (transformer level, random latents/depth/motion).

For each step t the stream (one frame forward, K/V cache of the last --condition-frames frames) must equal a full
recompute of the causal window frames[max(0,t-C)..t] for t <= C (identical history). For t > C the cached states
carry deeper history than a window recompute, so a difference is expected; this prints both.
Same flags as profile_sliding.py plus --frame-stream --stream-radius R (-1 = dense) --condition-frames C.
"""
import argparse, sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / "slurm"))
import dove_sliding_window as dsw  # noqa: E402
from inference_script import prepare_rotary_positional_embeddings  # noqa: E402
from finetune.models.dove.depth_cross_attn import latent_token_grid  # noqa: E402


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--video"); pre.add_argument("--warmup"); pre.add_argument("--windows"); pre.add_argument("--steps", type=int, default=12)
    own, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0], "--input-dir", ".", "--output-dir", "/tmp/unused", *rest]
    args = dsw.parse_args(); dsw.validate_args(args)
    pipe, emb, dres, dcross, mcross = dsw.load_pipeline(args)
    dev, dt, cfg = pipe.vae.device, pipe.vae.dtype, pipe.transformer.config
    C, T, h, w = args.condition_frames, own.steps, 32, 32
    g = torch.Generator(device="cpu").manual_seed(0)
    z = [(torch.randn(1, 16, 1, h, w, generator=g) * 0.5).to(dev, dt) for _ in range(T)]
    depth = [torch.rand(1, 1, 1, h * 8, w * 8, generator=g).to(dev) for _ in range(T)]
    motion = [(torch.rand(1, 2, 1, h, w, generator=g) * 2 - 1).to(dev) for _ in range(T)]
    prompt = (emb if emb.ndim == 3 else emb.unsqueeze(0)).to(dev, dtype=dt)
    ts = torch.full((1,), args.sr_noise_step, dtype=torch.long, device=dev)
    grid = (h // cfg.patch_size, w // cfg.patch_size)

    def window_ref(lo, hi):
        """Recompute frames lo..hi (inclusive) as one causal window; return the last frame's denoised latent."""
        zz = torch.cat(z[lo:hi + 1], dim=2); dd = torch.cat(depth[lo:hi + 1], dim=2); mm = torch.cat(motion[lo:hi + 1], dim=2)
        n = hi - lo + 1
        with torch.inference_mode():
            kw = dcross.attention_kwargs(dd, zz, cfg.patch_size, cfg.patch_size_t, dtype=zz.dtype)
            kw.update(mcross.attention_kwargs(mm, zz, cfg.patch_size, cfg.patch_size_t, dtype=zz.dtype))
            kw["causal_token_grid"] = latent_token_grid(zz, cfg.patch_size, cfg.patch_size_t)
            if args.stream_radius >= 0:
                kw["local_tiled"] = {"frames": n, "grid": grid, "radius": args.stream_radius}
            rope = prepare_rotary_positional_embeddings(height=h * 8, width=w * 8, num_frames=n, transformer_config=cfg,
                                                       vae_scale_factor_spatial=8, device=dev)
            hidden = zz.permute(0, 2, 1, 3, 4)
            pred = pipe.transformer(hidden_states=hidden, encoder_hidden_states=prompt, timestep=ts, image_rotary_emb=rope,
                                    attention_kwargs=kw, return_dict=False)[0]
            return pipe.scheduler.get_velocity(pred, hidden, ts)[:, -1].float().cpu()  # [1,C,h,w]

    runner = dsw.FrameStreamRunner(pipe, args, emb, dcross, mcross)
    print(f"stream radius={args.stream_radius} cache_frames={C}")
    print("step  window  max|stream-recompute|   mean|.|   output scale")
    for t in range(T):
        out = runner.step_latent(z[t], depth[t], motion[t])[:, 0].float().cpu()
        ref = window_ref(max(0, t - C), t)
        d = (out - ref).abs()
        tag = "exact-history" if t <= C else "deeper-history"
        print(f"{t:4d}  {min(t, C) + 1:6d}  {d.max():.5f}              {d.mean():.5f}   {ref.abs().mean():.4f}   {tag}")


if __name__ == "__main__":
    main()
