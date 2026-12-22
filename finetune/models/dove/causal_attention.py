"""Frame-causal attention helpers for the CogVideoX/DOVE transformer.

Causality is over *temporal tokens*. With a causal VAE (x4 temporal) and
``patch_size_t=2`` the padded token grid for ``8k+1`` pixel frames is ``k+1``
tokens: token 0 covers pixel frame 0, token ``j >= 1`` covers pixel frames
``8(j-1)+1 .. 8j``. A video token in temporal token ``t`` may attend to every
spatial position of tokens ``<= t`` and to the text tokens. Text tokens attend
to text only, otherwise future video would leak into text and back.

Instead of a dense ``[L, L]`` mask, attention is run block by block: temporal
token ``j``'s queries see the contiguous key prefix ending at token ``j``. That
keeps the fused flash kernels (no mask tensor), and the prefix structure is also
what a KV cache needs later.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# VAE temporal compression (4) times patch_size_t (2).
FRAMES_PER_TOKEN = 8


def frame_causal_mask(
    frames: int,
    tokens_per_frame: int,
    text_len: int = 0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Bool ``[L, L]`` mask, True = may attend, for ``[text | video]`` order.

    Reference implementation for tests; the model uses ``causal_joint_attention``.
    """
    video = frames * tokens_per_frame
    total = text_len + video
    mask = torch.zeros(total, total, dtype=torch.bool, device=device)
    mask[:text_len, :text_len] = True
    mask[text_len:, :text_len] = True
    frame_ok = torch.tril(torch.ones(frames, frames, dtype=torch.bool, device=device))
    block = frame_ok.repeat_interleave(tokens_per_frame, 0).repeat_interleave(tokens_per_frame, 1)
    mask[text_len:, text_len:] = block
    return mask


def blockwise_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    frames: int,
    prefix_len: int = 0,
    band: int | None = None,
) -> torch.Tensor:
    """Causal-over-time SDPA for video queries.

    ``query``: ``[B, H, frames * n_q, D]``. ``key``/``value``:
    ``[B, H, prefix_len + frames * n_k, D]`` where the first ``prefix_len``
    entries (text) are visible to everyone. Query block ``j`` sees the prefix
    plus key blocks ``0..j``.
    """
    n_q, rem_q = divmod(query.shape[2], frames)
    n_k, rem_k = divmod(key.shape[2] - prefix_len, frames)
    if rem_q or rem_k or n_q == 0 or n_k == 0:
        raise ValueError(
            f"Cannot split {query.shape[2]} queries / {key.shape[2] - prefix_len} keys "
            f"into {frames} temporal blocks"
        )
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad):
        # Training: unbind once (backward = one stack) instead of one full-size zeros + add per sliced frame block (SliceBackward0
        # was ~40% of the P2 step). Same math as the slicing path below.
        qs = query.unflatten(2, (frames, n_q)).unbind(2)
        ks = key[:, :, prefix_len:].unflatten(2, (frames, n_k)).unbind(2)
        vs = value[:, :, prefix_len:].unflatten(2, (frames, n_k)).unbind(2)
        kp, vp = key[:, :, :prefix_len], value[:, :, :prefix_len]
        outs = []
        for j in range(frames):
            lo = max(0, j - band) if band else 0
            k_j = torch.cat([kp, *ks[lo:j + 1]], dim=2) if prefix_len else torch.cat(ks[lo:j + 1], dim=2)
            v_j = torch.cat([vp, *vs[lo:j + 1]], dim=2) if prefix_len else torch.cat(vs[lo:j + 1], dim=2)
            outs.append(F.scaled_dot_product_attention(qs[j], k_j, v_j, dropout_p=0.0, is_causal=False))
        return torch.cat(outs, dim=2)
    outs = []
    for j in range(frames):
        q_j = query[:, :, j * n_q:(j + 1) * n_q]
        end = prefix_len + (j + 1) * n_k
        start = prefix_len + max(0, j - band) * n_k if band else 0
        if start > prefix_len:  # banded: text prefix + the last ``band + 1`` frames
            k_j = torch.cat([key[:, :, :prefix_len], key[:, :, start:end]], dim=2)
            v_j = torch.cat([value[:, :, :prefix_len], value[:, :, start:end]], dim=2)
        else:
            k_j, v_j = key[:, :, :end], value[:, :, :end]
        outs.append(F.scaled_dot_product_attention(q_j, k_j, v_j, dropout_p=0.0, is_causal=False))
    return torch.cat(outs, dim=2)


def causal_joint_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    text_len: int,
    frames: int,
    band: int | None = None,
) -> torch.Tensor:
    """Frame-causal joint attention over ``[text | video]`` (all ``[B,H,L,D]``)."""
    video_out = blockwise_causal_attention(
        query[:, :, text_len:], key, value, frames, prefix_len=text_len, band=band
    )
    if text_len == 0:
        return video_out
    text_out = F.scaled_dot_product_attention(
        query[:, :, :text_len], key[:, :, :text_len], value[:, :, :text_len],
        dropout_p=0.0, is_causal=False,
    )
    return torch.cat([text_out, video_out], dim=2)


def causal_token_pool(feat: torch.Tensor, tokens: int) -> torch.Tensor:
    """Average per-frame features ``[B,C,F,h,w]`` into ``tokens`` temporal tokens.

    Token 0 is frame 0, token ``j`` the mean of frames ``8(j-1)+1 .. 8j``, so a
    token never sees a later frame. Requires ``F == 8 * (tokens - 1) + 1``.
    """
    batch, channels, frames, height, width = feat.shape
    expected = FRAMES_PER_TOKEN * (tokens - 1) + 1
    if frames != expected:
        raise ValueError(
            f"Causal conditioning needs {expected} frames for {tokens} temporal tokens, got {frames}"
        )
    if tokens == 1:
        return feat
    rest = feat[:, :, 1:].reshape(batch, channels, tokens - 1, FRAMES_PER_TOKEN, height, width).mean(3)
    return torch.cat([feat[:, :, :1], rest], dim=2)


def causal_frame_index(tokens: int, frames: int, device: torch.device) -> torch.Tensor:
    """Last pixel frame covered by each temporal token (frame 0, 8, 16, ...)."""
    index = torch.arange(tokens, device=device) * FRAMES_PER_TOKEN
    return index.clamp(max=frames - 1)
