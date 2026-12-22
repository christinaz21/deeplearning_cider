"""Per-layer K/V cache for frame-causal streaming with the CogVideoX/DOVE transformer.

With ``CAUSAL_ATTENTION`` a temporal token only reads text and earlier tokens, and
the one-step model always sees the same low-res inputs for a finished token. Its
post-RoPE keys/values in every layer are therefore fixed once the token is
complete, so a new token only needs its own forward pass: queries of the new
token attend to ``[text | cached K/V | its own K/V]``.

RoPE is applied before caching with absolute temporal positions, so attention
depends on position *differences* only; evicting old tokens never needs a
re-rotation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .causal_attention import blockwise_causal_attention


class KVCache:
    """Rolling video K/V per transformer layer (text K/V is recomputed each step)."""

    def __init__(self, num_layers: int, max_tokens: int = 0) -> None:
        self.num_layers = int(num_layers)
        self.max_tokens = int(max_tokens)  # 0 = keep everything
        self.keys: list[torch.Tensor | None] = [None] * self.num_layers
        self.values: list[torch.Tensor | None] = [None] * self.num_layers
        # When True the current step's K/V are stored (the block is complete).
        self.commit = False
        # Temporal tokens in the step being run (the first block of a stream holds two)
        # and positions per temporal token (h*w patches), used for eviction.
        self.new_tokens = 1
        self.token_len = 0

    def reset(self) -> None:
        self.keys = [None] * self.num_layers
        self.values = [None] * self.num_layers
        self.commit = False

    @property
    def cached_positions(self) -> int:
        first = self.keys[0]
        return 0 if first is None else first.shape[2]

    def past(self, layer: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return self.keys[layer], self.values[layer]

    def append(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Store the step's K/V ``[B,H,n,D]``; evict beyond ``max_tokens`` temporal tokens."""
        if self.keys[layer] is None:
            new_k, new_v = key.clone(), value.clone()
        else:
            new_k = torch.cat([self.keys[layer], key], dim=2)
            new_v = torch.cat([self.values[layer], value], dim=2)
        if self.max_tokens:
            keep = self.max_tokens * self.token_len
            new_k, new_v = new_k[:, :, -keep:], new_v[:, :, -keep:]
        self.keys[layer], self.values[layer] = new_k.contiguous(), new_v.contiguous()


def cached_joint_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    text_len: int,
    cache: KVCache,
    layer: int,
) -> torch.Tensor:
    """Joint attention for ``[text | one new temporal token]`` against the cache.

    Text rows see text only. Video rows see text, every cached token, and the new
    token(s): inside one token the frames are bidirectional (as in training); when
    the step holds several tokens (``cache.new_tokens``) they are causal among
    themselves.
    """
    text_out = F.scaled_dot_product_attention(
        query[:, :, :text_len], key[:, :, :text_len], value[:, :, :text_len],
        dropout_p=0.0, is_causal=False,
    )
    key_video, value_video = key[:, :, text_len:], value[:, :, text_len:]
    past_k, past_v = cache.past(layer)
    if past_k is None:
        keys, values = key, value
    else:
        keys = torch.cat([key[:, :, :text_len], past_k, key_video], dim=2)
        values = torch.cat([value[:, :, :text_len], past_v, value_video], dim=2)
    if cache.new_tokens > 1:
        video_out = blockwise_causal_attention(
            query[:, :, text_len:], keys, values, cache.new_tokens, prefix_len=keys.shape[2] - key_video.shape[2]
        )
    else:
        video_out = F.scaled_dot_product_attention(
            query[:, :, text_len:], keys, values, dropout_p=0.0, is_causal=False
        )
    if cache.commit:
        cache.append(layer, key_video, value_video)
    return torch.cat([text_out, video_out], dim=2)
