#!/usr/bin/env python3
"""Frame-causality check of the full per-frame DiT (patch_size_t=1) with --causal-attention.

Runs the model on F random per-frame latents (+ depth + motion), then again with frame F-1's latent, depth and motion
replaced. Outputs of frames 0..F-2 must be identical (they may only depend on frames <= themselves). Also runs a
"control" where the *first* frame is changed: later frames must change. Takes the same flags as profile_sliding.py.
"""
import argparse, sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / "slurm"))
import dove_sliding_window as dsw  # noqa: E402
from inference_script import process_video  # noqa: E402


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--video"); pre.add_argument("--warmup"); pre.add_argument("--windows")
    own, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0], "--input-dir", ".", "--output-dir", "/tmp/unused", *rest]
    args = dsw.parse_args(); dsw.validate_args(args)
    pipe, emb, dres, dcross, mcross = dsw.load_pipeline(args)
    dev, dt = pipe.vae.device, pipe.vae.dtype
    F_, h, w = 4, 32, 32  # latent frames, latent size (LR grid); HR = 8x
    g = torch.Generator(device="cpu").manual_seed(0)
    def rnd(*s, scale=1.0): return (torch.randn(*s, generator=g) * scale).to(dev)
    z = rnd(1, 16, F_, h, w, scale=0.5).to(dt)
    depth = torch.rand(1, 1, F_, h * 8, w * 8, generator=g).to(dev)
    motion = (torch.rand(1, 2, F_, h, w, generator=g) * 2 - 1).to(dev)

    import os
    from inference_script import prepare_rotary_positional_embeddings
    grad = os.environ.get("GRAD") == "1"  # run in training mode (grad enabled): different conditioner code path
    tcfg = pipe.transformer.config

    def run(z, depth, motion, grad=grad):
        """Transformer-level forward (as the trainer does it), returns the predicted velocity [B,F,C,h,w]."""
        with (torch.enable_grad() if grad else torch.inference_mode()):
            kw = dcross.attention_kwargs(depth, z, tcfg.patch_size, tcfg.patch_size_t, dtype=z.dtype)
            kw.update(mcross.attention_kwargs(motion, z, tcfg.patch_size, tcfg.patch_size_t, dtype=z.dtype))
            if args.causal_attention:
                from finetune.models.dove.depth_cross_attn import latent_token_grid
                kw["causal_token_grid"] = latent_token_grid(z, tcfg.patch_size, tcfg.patch_size_t)
            hidden = z.permute(0, 2, 1, 3, 4)
            rope = prepare_rotary_positional_embeddings(height=h * 8, width=w * 8, num_frames=F_, transformer_config=tcfg,
                                                       vae_scale_factor_spatial=8, device=dev)
            t = torch.full((1,), args.sr_noise_step, dtype=torch.long, device=dev)
            out = pipe.transformer(hidden_states=hidden, encoder_hidden_states=(emb if emb.ndim == 3 else emb.unsqueeze(0)).to(dev, dtype=dt), timestep=t,
                                   image_rotary_emb=rope, attention_kwargs=kw, return_dict=False)[0]
        return out.detach().float().cpu().permute(0, 2, 1, 3, 4)  # [B,C,F,h,w]

    base = run(z, depth, motion)
    if grad:  # training-mode forward must equal the inference-mode forward
        ref = run(z, depth, motion, grad=False)
        print(f"training-mode vs inference-mode forward: max|diff| {(base - ref).abs().max():.6f} (output scale {base.abs().mean():.4f})")
    z2, d2, m2 = z.clone(), depth.clone(), motion.clone()
    z2[:, :, -1] = rnd(1, 16, h, w, scale=0.5).to(dt); d2[:, :, -1] = torch.rand_like(d2[:, :, -1]); m2[:, :, -1] = -m2[:, :, -1]
    alt = run(z2, d2, m2)
    z3, d3, m3 = z.clone(), depth.clone(), motion.clone()
    z3[:, :, 0] = rnd(1, 16, h, w, scale=0.5).to(dt); d3[:, :, 0] = torch.rand_like(d3[:, :, 0]); m3[:, :, 0] = -m3[:, :, 0]
    ctl = run(z3, d3, m3)
    print(f"causal_attention={args.causal_attention} grad_mode={grad}")
    for f in range(F_):
        print(f"frame {f}: max|diff| changing LAST frame {(base[:, :, f]-alt[:, :, f]).abs().max():.6f} | changing FIRST frame {(base[:, :, f]-ctl[:, :, f]).abs().max():.6f}")
    leak = max((base[:, :, f] - alt[:, :, f]).abs().max().item() for f in range(F_ - 1))
    print("RESULT:", "CAUSAL (no future leakage)" if leak == 0.0 else f"LEAKS FUTURE INFO (max {leak:.6f})")


if __name__ == "__main__":
    main()
