"""Verify the streaming pieces of ``--kv-cache`` against the stock full-clip path.

    python tools/check_kv_cache.py --model-path pretrained_models/DOVE
    python tools/check_kv_cache.py --model-path pretrained_models/DOVE --vae-tiled

1. Transformer: running a clip token by token with the K/V cache must reproduce a
   single full frame-causal forward (up to bf16 noise).
2. VAE: chunked encode/decode with carried conv state vs ``vae.encode``/``vae.decode``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel  # noqa: E402

from finetune.models.dove.depth_cross_attn import (  # noqa: E402
    DepthCrossAttnConditioner,
    install_depth_cross_attn_processors,
    latent_token_grid,
)
from finetune.models.dove.kv_cache import KVCache  # noqa: E402
from finetune.models.dove.motion_cross_attn import build_motion_cross_attn  # noqa: E402
from finetune.models.dove.streaming_vae import StreamingVAE  # noqa: E402
from inference_script import prepare_rotary_positional_embeddings  # noqa: E402

TOKENS = 4


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6)).item()


@torch.no_grad()
def check_transformer(model_path: str, size: int, with_conditioners: bool) -> None:
    device, dtype = "cuda", torch.bfloat16
    model = CogVideoXTransformer3DModel.from_pretrained(model_path, subfolder="transformer", torch_dtype=dtype)
    model = model.to(device).eval()
    cfg = model.config
    inner = cfg.num_attention_heads * cfg.attention_head_dim
    torch.manual_seed(0)
    latent = torch.randn(1, 2 * TOKENS, cfg.in_channels, size, size, device=device, dtype=dtype)
    prompt = torch.randn(1, cfg.max_text_seq_length, cfg.text_embed_dim, device=device, dtype=dtype)
    timestep = torch.full((1,), 399, dtype=torch.long, device=device)
    rotary = prepare_rotary_positional_embeddings(
        height=size * 8, width=size * 8, num_frames=2 * TOKENS, transformer_config=cfg,
        vae_scale_factor_spatial=8, device=torch.device(device),
    )
    per_token = rotary[0].shape[0] // TOKENS

    depth_net = motion_net = None
    kw_full: dict = {}
    depth = motion = None
    hw = size // cfg.patch_size
    if with_conditioners:
        depth_net = DepthCrossAttnConditioner(
            inner_dim=inner, num_layers=cfg.num_layers, hidden_channels=16, scale_init=1.0,
            window_radius=1, causal=True,
        ).to(device=device, dtype=dtype).eval()
        motion_net = build_motion_cross_attn(
            model, subpatch=1, scale_init=1.0, window_radius=1, hidden_channels=16, sr_scale=8, causal=True
        ).to(device=device, dtype=dtype).eval()
        frames = 8 * (TOKENS - 1) + 1
        depth = torch.rand(1, 1, frames, hw * 16, hw * 16, device=device, dtype=dtype)
        motion = torch.rand(1, 2, frames, hw * 2, hw * 2, device=device, dtype=dtype) * 2 - 1
        grid_latent = latent.permute(0, 2, 1, 3, 4)
        kw_full = depth_net.attention_kwargs(depth, grid_latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype)
        kw_full.update(motion_net.attention_kwargs(motion, grid_latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype))
    install_depth_cross_attn_processors(model, depth_net, motion_net, causal=True)

    kw_full["causal_token_grid"] = latent_token_grid(
        latent.permute(0, 2, 1, 3, 4), cfg.patch_size, cfg.patch_size_t
    )
    full = model(
        hidden_states=latent, encoder_hidden_states=prompt, timestep=timestep,
        image_rotary_emb=rotary, attention_kwargs=kw_full, return_dict=False,
    )[0]

    cache = KVCache(cfg.num_layers)
    cache.commit = True
    cache.token_len = hw * hw
    outs = []
    # Runtime layout: the first block holds tokens 0-1 (frames 0-8), later blocks one token each.
    for start, count in [(0, 2)] + [(t, 1) for t in range(2, TOKENS)]:
        cache.new_tokens = count
        kw: dict = {"kv_cache": cache}
        block_latent = latent[:, 2 * start:2 * (start + count)]
        if with_conditioners:
            first = start == 0
            lo = 0 if first else 8 * (start - 1) + 1
            idx = list(range(0, 9)) if first else [lo - 1] + list(range(lo, lo + 8))  # lead frame: spatial-only dummy
            tok_latent = block_latent.permute(0, 2, 1, 3, 4)
            grid_latent = tok_latent if first else torch.cat([tok_latent, tok_latent], dim=2)
            for net, tensor, key in ((depth_net, depth, "depth"), (motion_net, motion, "motion")):
                packed = net.attention_kwargs(
                    tensor[:, :, idx], grid_latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype
                )
                if not first:
                    tokens = packed[f"{key}_hidden_states"]
                    packed[f"{key}_hidden_states"] = tokens[:, tokens.shape[1] // 2:]
                    packed[f"{key}_token_grid"] = (1, hw, hw)
                kw.update(packed)
        out = model(
            hidden_states=block_latent, encoder_hidden_states=prompt, timestep=timestep,
            image_rotary_emb=(
                rotary[0][start * per_token:(start + count) * per_token],
                rotary[1][start * per_token:(start + count) * per_token],
            ),
            attention_kwargs=kw, return_dict=False,
        )[0]
        outs.append(out)
    cached = torch.cat(outs, dim=1)
    label = "rgb+depth+motion" if with_conditioners else "rgb"
    errs = [rel(cached[:, 2 * t:2 * t + 2], full[:, 2 * t:2 * t + 2]) for t in range(TOKENS)]
    print(f"[transformer {label}] relative error per token (cache vs full): {[f'{e:.2e}' for e in errs]}")
    del model
    torch.cuda.empty_cache()
    assert max(errs) < 2e-2, "K/V-cached stream differs from the full causal forward"


@torch.no_grad()
def check_vae(model_path: str, height: int, width: int, tiled: bool) -> None:
    device, dtype = "cuda", torch.bfloat16
    vae = AutoencoderKLCogVideoX.from_pretrained(model_path, subfolder="vae", torch_dtype=dtype).to(device).eval()
    if tiled:
        vae.enable_tiling()
    torch.manual_seed(0)
    frames = 8 * (TOKENS - 1) + 1
    video = torch.rand(1, 3, frames, height, width, device=device, dtype=dtype) * 2 - 1
    ref = vae.encode(video).latent_dist.mode()
    stream = StreamingVAE(vae)
    bounds = [(0, 9)] + [(8 * t + 1, 8 * t + 9) for t in range(1, TOKENS - 1)]
    got = torch.cat([stream.encode_latent(video[:, :, lo:hi], sample=False) for lo, hi in bounds], dim=2)
    got = got / vae.config.scaling_factor
    per = [rel(got[:, :, i], ref[:, :, i]) for i in range(ref.shape[2])]
    print(f"[vae encode{' tiled' if tiled else ''}] rel error per latent frame: {[f'{e:.1e}' for e in per]}")

    dec_ref = vae.decode(ref).sample
    stream = StreamingVAE(vae)
    pieces = [stream.decode(ref[:, :, :3])] + [stream.decode(ref[:, :, 2 * t + 1:2 * t + 3]) for t in range(1, TOKENS - 1)]
    dec = torch.cat(pieces, dim=2)
    per = [rel(dec[:, :, i], dec_ref[:, :, i]) for i in range(0, dec_ref.shape[2], 4)]
    print(f"[vae decode{' tiled' if tiled else ''}] rel error every 4th frame: {[f'{e:.1e}' for e in per]}")
    del vae
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--latent-size", type=int, default=16)
    parser.add_argument("--vae-tiled", action="store_true", help="Use a frame large enough to trigger VAE tiling.")
    parser.add_argument("--skip-transformer", action="store_true")
    args = parser.parse_args()
    if not args.skip_transformer:
        check_transformer(args.model_path, args.latent_size, with_conditioners=False)
        check_transformer(args.model_path, args.latent_size, with_conditioners=True)
    check_vae(args.model_path, *((544, 800) if args.vae_tiled else (96, 128)), tiled=args.vae_tiled)
    check_vae(args.model_path, *((544, 800) if args.vae_tiled else (96, 128)), tiled=False) if args.vae_tiled else None


if __name__ == "__main__":
    main()
