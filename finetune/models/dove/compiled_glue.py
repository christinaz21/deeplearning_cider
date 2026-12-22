"""``torch.compile``d elementwise glue for the CogVideoX/DOVE blocks (inference only).

At inference the DiT is GEMM- and attention-bound, but about a quarter of the GPU time is unfused
elementwise/LayerNorm kernels. Whole-block compile is avoided on purpose: the attention processor
reads ``layer_idx`` and keeps a per-forward K/V memo, so each of the 42 layers would specialise and
recompile. The pieces here depend only on tensors, so one compile per input shape serves all layers.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_ENABLED = False


def enable(flag: bool = True) -> None:
    global _ENABLED
    _ENABLED = bool(flag)


def enabled() -> bool:
    return _ENABLED and (not torch.is_grad_enabled() or bool(os.environ.get("COMPILED_GLUE_TRAIN")))


def _qk_norm_rope(query, key, cos, sin, text_len: int, wq, bq, wk, bk, eps: float):
    """LayerNorm over head_dim for q and k, then RoPE on the video part (text rows pass through)."""
    from diffusers.models.embeddings import apply_rotary_emb

    head_dim = query.shape[-1]
    query = F.layer_norm(query, (head_dim,), wq, bq, eps)
    key = F.layer_norm(key, (head_dim,), wk, bk, eps)
    rope = (cos, sin)
    query = torch.cat([query[:, :, :text_len], apply_rotary_emb(query[:, :, text_len:], rope)], dim=2)
    key = torch.cat([key[:, :, :text_len], apply_rotary_emb(key[:, :, text_len:], rope)], dim=2)
    return query, key


_compiled_qk_norm_rope = None


def can_fuse_qk_norm_rope(attn, image_rotary_emb) -> bool:
    return (
        enabled()
        and image_rotary_emb is not None
        and not attn.is_cross_attention
        and isinstance(attn.norm_q, nn.LayerNorm)
        and isinstance(attn.norm_k, nn.LayerNorm)
        and attn.norm_q.weight is not None
        and attn.norm_k.weight is not None
    )


def qk_norm_rope(attn, query, key, image_rotary_emb, text_len: int):
    global _compiled_qk_norm_rope
    if _compiled_qk_norm_rope is None:
        _compiled_qk_norm_rope = torch.compile(_qk_norm_rope, dynamic=False)
    nq, nk = attn.norm_q, attn.norm_k
    cos, sin = image_rotary_emb
    return _compiled_qk_norm_rope(
        query, key, cos, sin, text_len, nq.weight, nq.bias, nk.weight, nk.bias, float(nq.eps)
    )


def compile_block_norms(transformer) -> int:
    """Compile ``norm1``/``norm2`` (LayerNorm + AdaLN modulation) of every block. Returns how many were wrapped.

    The blocks are identical modules, and parameters are graph inputs, so the compiled code is shared.
    """
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    count = 0
    for block in transformer.transformer_blocks:
        for name in ("norm1", "norm2"):
            setattr(block, name, torch.compile(getattr(block, name), dynamic=False))
            count += 1
    return count
