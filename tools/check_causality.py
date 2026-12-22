"""Verify frame causality of the DOVE transformer (and optionally the VAE).

Perturbs the inputs of the last temporal token and checks that the outputs of
earlier temporal tokens do not change. Run with the DOVE env:

    python tools/check_causality.py --model-path pretrained_models/DOVE
    python tools/check_causality.py --model-path pretrained_models/DOVE --vae
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel  # noqa: E402

from finetune.models.dove.causal_attention import (  # noqa: E402
    blockwise_causal_attention,
    causal_joint_attention,
    frame_causal_mask,
)
from finetune.models.dove.depth_cross_attn import (  # noqa: E402
    DepthCrossAttnConditioner,
    install_depth_cross_attn_processors,
    latent_token_grid,
)
from finetune.models.dove.motion_cross_attn import build_motion_cross_attn  # noqa: E402

TOKENS = 4  # temporal tokens -> 25 pixel frames, 7 latents padded to 8
PIXEL_FRAMES = 8 * (TOKENS - 1) + 1


def check_attention_vs_mask() -> None:
    """Block-wise causal attention must equal masked dense attention."""
    torch.manual_seed(0)
    frames, per_frame, text, heads, dim = 3, 5, 4, 2, 8
    total = text + frames * per_frame
    q, k, v = (torch.randn(1, heads, total, dim, dtype=torch.float64) for _ in range(3))
    mask = frame_causal_mask(frames, per_frame, text)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    out = causal_joint_attention(q, k, v, text, frames)
    err = (ref - out).abs().max().item()
    print(f"[attention] blockwise vs masked max abs diff: {err:.2e}")
    assert err < 1e-10
    video = blockwise_causal_attention(q[:, :, text:], k[:, :, text:], v[:, :, text:], frames)
    assert video.shape == q[:, :, text:].shape


def temporal_token_diff(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    """Max abs diff per temporal token; tensors are [B, F, C, H, W] with F = 2 * TOKENS."""
    per_token = (a.float() - b.float()).abs().amax(dim=(0, 2, 3, 4))
    return [per_token[2 * t:2 * t + 2].max().item() for t in range(TOKENS)]


@torch.no_grad()
def run_transformer(model, latent, prompt, kwargs, causal: bool) -> torch.Tensor:
    kwargs = dict(kwargs)
    if causal:
        kwargs["causal_token_grid"] = latent_token_grid(
            latent.permute(0, 2, 1, 3, 4), model.config.patch_size, model.config.patch_size_t
        )
    timestep = torch.full((latent.shape[0],), 399, dtype=torch.long, device=latent.device)
    return model(
        hidden_states=latent, encoder_hidden_states=prompt, timestep=timestep,
        attention_kwargs=kwargs or None, return_dict=False,
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--latent-size", type=int, default=16, help="Latent H=W (16 -> 8x8 tokens/frame).")
    parser.add_argument("--vae", action="store_true", help="Also check VAE prefix equivalence (loads the VAE).")
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()

    check_attention_vs_mask()

    device = "cuda"
    dtype = torch.bfloat16
    model = CogVideoXTransformer3DModel.from_pretrained(
        args.model_path, subfolder="transformer", torch_dtype=dtype
    ).to(device).eval()
    cfg = model.config
    inner = cfg.num_attention_heads * cfg.attention_head_dim
    size = args.latent_size
    tokens_hw = size // cfg.patch_size
    torch.manual_seed(0)
    latent = torch.randn(1, 2 * TOKENS, cfg.in_channels, size, size, device=device, dtype=dtype)
    perturbed = latent.clone()
    perturbed[:, -2:] += torch.randn_like(perturbed[:, -2:])  # last temporal token only
    prompt = torch.randn(1, cfg.max_text_seq_length, cfg.text_embed_dim, device=device, dtype=dtype)

    # Rotary embeddings are optional for this test (RoPE is per-token), so skip them.
    install_depth_cross_attn_processors(model, causal=True)
    out_a = run_transformer(model, latent, prompt, {}, causal=True)
    out_b = run_transformer(model, perturbed, prompt, {}, causal=True)
    diffs = temporal_token_diff(out_a, out_b)
    print(f"[rgb causal] per-token diff after perturbing last token: {diffs}")
    assert max(diffs[:-1]) < args.tol, "earlier tokens changed: attention is not causal"
    assert diffs[-1] > 10 * args.tol, "perturbation had no effect on its own token"

    # Reference: the stock bidirectional attention should leak the change backwards.
    model.set_attn_processor(
        {f"transformer_blocks.{i}.attn1.processor": __import__(
            "diffusers.models.attention_processor", fromlist=["x"]
        ).CogVideoXAttnProcessor2_0() for i in range(cfg.num_layers)}
    )
    leak = temporal_token_diff(
        run_transformer(model, latent, prompt, {}, causal=False),
        run_transformer(model, perturbed, prompt, {}, causal=False),
    )
    print(f"[rgb bidirectional] per-token diff (should be non-zero): {leak}")
    assert leak[0] > args.tol

    # Depth + motion conditioners, causal.
    depth_net = DepthCrossAttnConditioner(
        inner_dim=inner, num_layers=cfg.num_layers, hidden_channels=16, scale_init=1.0,
        window_radius=1, causal=True,
    ).to(device=device, dtype=dtype).eval()
    motion_net = build_motion_cross_attn(
        model, subpatch=1, scale_init=1.0, window_radius=1, hidden_channels=16, sr_scale=8, causal=True
    ).to(device=device, dtype=dtype).eval()
    install_depth_cross_attn_processors(model, depth_net, motion_net, causal=True)

    def cond_kwargs(depth, motion):
        grid_latent = latent.permute(0, 2, 1, 3, 4)
        kw = depth_net.attention_kwargs(depth, grid_latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype)
        kw.update(motion_net.attention_kwargs(motion, grid_latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype))
        return kw

    hr = tokens_hw * 16
    lr = tokens_hw * 2
    depth = torch.rand(1, 1, PIXEL_FRAMES, hr, hr, device=device, dtype=dtype)
    motion = torch.rand(1, 2, PIXEL_FRAMES, lr, lr, device=device, dtype=dtype) * 2 - 1
    depth_p, motion_p = depth.clone(), motion.clone()
    depth_p[:, :, -8:] = torch.rand_like(depth_p[:, :, -8:])  # frames of the last temporal token
    motion_p[:, :, -8:] = torch.rand_like(motion_p[:, :, -8:]) * 2 - 1
    out_a = run_transformer(model, latent, prompt, cond_kwargs(depth, motion), causal=True)
    out_b = run_transformer(model, latent, prompt, cond_kwargs(depth_p, motion_p), causal=True)
    diffs = temporal_token_diff(out_a, out_b)
    print(f"[depth+motion causal] per-token diff after perturbing last-token conditions: {diffs}")
    assert max(diffs[:-1]) < args.tol, "earlier tokens changed: conditioners leak future frames"
    print("transformer causality: OK")

    if args.vae:
        del model
        torch.cuda.empty_cache()
        vae = AutoencoderKLCogVideoX.from_pretrained(args.model_path, subfolder="vae", torch_dtype=dtype).to(device).eval()
        video = torch.randn(1, 3, PIXEL_FRAMES, 64, 64, device=device, dtype=dtype).clamp(-1, 1)
        with torch.no_grad():
            full = vae.encode(video).latent_dist.mode()
            prefix = vae.encode(video[:, :, :17]).latent_dist.mode()
            enc_err = (full[:, :, : prefix.shape[2]].float() - prefix.float()).abs().max().item()
            dec_full = vae.decode(full).sample
            dec_prefix = vae.decode(full[:, :, : prefix.shape[2]]).sample
            dec_err = (dec_full[:, :, : dec_prefix.shape[2]].float() - dec_prefix.float()).abs().max().item()
        print(f"[vae] encode prefix diff {enc_err:.3e}, decode prefix diff {dec_err:.3e}")


if __name__ == "__main__":
    main()
