#!/usr/bin/env python3
"""Compiled DiT glue (q/k LayerNorm + RoPE, block norms) vs the eager originals, at real shapes."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.normalization import CogVideoXLayerNormZero

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove import compiled_glue  # noqa: E402


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


@torch.inference_mode()
def main(heads=48, head_dim=64, text=226, video=6420, dim=3072, dtype=torch.bfloat16):
    torch.manual_seed(0)
    dev = "cuda"
    compiled_glue.enable()
    norm_q = nn.LayerNorm(head_dim, eps=1e-6).to(dev, dtype)
    norm_k = nn.LayerNorm(head_dim, eps=1e-6).to(dev, dtype)
    for n in (norm_q, norm_k):
        n.weight.normal_(1, 0.1); n.bias.normal_(0, 0.1)
    attn = type("A", (), {"norm_q": norm_q, "norm_k": norm_k, "is_cross_attention": False})()
    q = torch.randn(1, heads, text + video, head_dim, device=dev, dtype=dtype)
    k = torch.randn_like(q)
    ang = torch.randn(video, head_dim, device=dev)
    rope = (ang.cos(), ang.sin())
    assert compiled_glue.can_fuse_qk_norm_rope(attn, rope)
    q2, k2 = compiled_glue.qk_norm_rope(attn, q.clone(), k.clone(), rope, text)
    qe, ke = norm_q(q.clone()), norm_k(k.clone())
    qe[:, :, text:] = apply_rotary_emb(qe[:, :, text:], rope)
    ke[:, :, text:] = apply_rotary_emb(ke[:, :, text:], rope)
    eq, ek = rel(q2, qe), rel(k2, ke)
    print(f"qk_norm_rope: rel err q={eq:.2e} k={ek:.2e}")
    assert eq < 1e-2 and ek < 1e-2

    norm = CogVideoXLayerNormZero(512, dim, elementwise_affine=True, eps=1e-5, bias=True).to(dev, dtype)
    h = torch.randn(1, video, dim, device=dev, dtype=dtype)
    e = torch.randn(1, text, dim, device=dev, dtype=dtype)
    temb = torch.randn(1, 512, device=dev, dtype=dtype)
    want = norm(h, e, temb)
    got = torch.compile(norm, dynamic=False)(h, e, temb)
    errs = [rel(g, w) for g, w in zip(got, want)]
    print("norm1/2 (LayerNormZero) rel err:", " ".join(f"{x:.2e}" for x in errs))
    assert max(errs) < 1e-2
    print("OK")


if __name__ == "__main__":
    main()
