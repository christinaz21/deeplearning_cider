"""Depth as extra attention inside CogVideoX joint attn blocks.

CogVideoX has no separate cross-attn: each block runs joint self-attn over
``[text | video]``. This module adds an IP-Adapter-style second attention:

    depth_tokens = DepthTokenEncoder(depth, video_patch_grid)  # one token per video patch
    # inside each attn1 processor, after the stock joint attn:
    video += scale_ell * to_out( Softmax(Q_video K_depth^T) V_depth )

The token grid matches CogVideoX video patches (temporal patch, then height, then
width). ``window_radius=0`` lets every video query attend to the whole grid.
``window_radius=1`` keeps only the same-time 3x3 neighborhood, then adds a
clip-level depth token through a second scale. ``subpatch=4`` keeps the 4x4
feature cells inside each video patch instead of averaging them into one token.
``raw_pixels`` reads those cells from the depth map directly: each key is a
projection of its own 4x4 depth values, with no convolution and no pooling.
K/V are shared across layers; each layer has a softplus ``scale``.
"""

from __future__ import annotations

import os
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import compiled_glue
from .causal_attention import (
    blockwise_causal_attention,
    causal_frame_index,
    causal_joint_attention,
    causal_token_pool,
)

# CogVideoX VAE stride 8 times patch size 2. One video token covers this many
# depth pixels on a side when depth is aligned with the RGB frame.
PIXELS_PER_PATCH = 16


def latent_token_grid(
    latent: torch.Tensor,
    patch_size: int,
    patch_size_t: int | None,
) -> tuple[int, int, int]:
    """Video-token grid for a padded latent ``[B,C,F,H,W]``.

    Order matches ``CogVideoXPatchEmbed``: ``(frames / patch_size_t, H / patch, W / patch)``.
    """
    if latent.ndim != 5:
        raise ValueError(f"Expected latent [B,C,F,H,W], got {tuple(latent.shape)}")
    _, _, frames, height, width = latent.shape
    temporal = int(patch_size_t or 1)
    spatial = int(patch_size)
    if temporal <= 0 or spatial <= 0:
        raise ValueError(f"Invalid patch size patch_size={spatial} patch_size_t={temporal}")
    if frames % temporal or height % spatial or width % spatial:
        raise ValueError(
            f"Latent {(frames, height, width)} is not divisible by "
            f"patch_size_t={temporal}, patch_size={spatial}"
        )
    return frames // temporal, height // spatial, width // spatial


def _axis_position(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    half = max(dim // 2, 1)
    pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=device, dtype=dtype) / half)
    angle = pos * freq.unsqueeze(0)
    encoded = torch.cat([angle.sin(), angle.cos()], dim=1)
    if encoded.shape[-1] < dim:
        encoded = F.pad(encoded, (0, dim - encoded.shape[-1]))
    return encoded[:, :dim]


def _sinusoidal_grid(
    frames: int,
    height: int,
    width: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """``[frames * height * width, dim]`` with width as the fastest axis."""
    dims = [dim // 3, dim // 3, dim - 2 * (dim // 3)]
    time = _axis_position(frames, dims[0], device, dtype)
    y = _axis_position(height, dims[1], device, dtype)
    x = _axis_position(width, dims[2], device, dtype)
    grid = torch.cat(
        [
            time[:, None, None, :].expand(frames, height, width, dims[0]),
            y[None, :, None, :].expand(frames, height, width, dims[1]),
            x[None, None, :, :].expand(frames, height, width, dims[2]),
        ],
        dim=-1,
    )
    return grid.reshape(frames * height * width, dim)


def local_neighborhood_index(
    frames: int,
    height: int,
    width: int,
    radius: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[N, K]`` depth-token indices and a validity mask for each video query.

    Query ``(t, h, w)`` sees depth tokens at the same ``t`` and spatial offsets
    in ``[-radius, radius]``. Width is the fastest axis, matching the token order.
    """
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    t_idx = torch.arange(frames, device=device).view(frames, 1, 1).expand(frames, height, width).reshape(-1)
    h_idx = torch.arange(height, device=device).view(1, height, 1).expand(frames, height, width).reshape(-1)
    w_idx = torch.arange(width, device=device).view(1, 1, width).expand(frames, height, width).reshape(-1)
    delta = torch.arange(-radius, radius + 1, device=device)
    dh, dw = torch.meshgrid(delta, delta, indexing="ij")
    dh = dh.reshape(-1)
    dw = dw.reshape(-1)
    hh = h_idx[:, None] + dh[None, :]
    ww = w_idx[:, None] + dw[None, :]
    valid = (hh >= 0) & (hh < height) & (ww >= 0) & (ww < width)
    hh = hh.clamp(0, height - 1)
    ww = ww.clamp(0, width - 1)
    tt = t_idx[:, None].expand_as(hh)
    index = (tt * height + hh) * width + ww
    return index.long(), valid


def subpatch_index(
    frames: int,
    height: int,
    width: int,
    subpatch: int,
    device: torch.device,
) -> torch.Tensor:
    """``[N, subpatch * subpatch]`` depth-token indices for each video query.

    Depth tokens are stored on a grid ``subpatch`` times finer than the video
    patches, width fastest. Query ``(t, h, w)`` sees the ``subpatch x subpatch``
    cells that cover that patch and no cells from any other patch.
    """
    if subpatch < 2:
        raise ValueError(f"subpatch must be >= 2, got {subpatch}")
    fine_h = height * subpatch
    fine_w = width * subpatch
    t_idx = torch.arange(frames, device=device).view(frames, 1, 1).expand(frames, height, width).reshape(-1)
    h_idx = torch.arange(height, device=device).view(1, height, 1).expand(frames, height, width).reshape(-1)
    w_idx = torch.arange(width, device=device).view(1, 1, width).expand(frames, height, width).reshape(-1)
    delta = torch.arange(subpatch, device=device)
    di, dj = torch.meshgrid(delta, delta, indexing="ij")
    hh = h_idx[:, None] * subpatch + di.reshape(-1)[None, :]
    ww = w_idx[:, None] * subpatch + dj.reshape(-1)[None, :]
    tt = t_idx[:, None].expand_as(hh)
    return ((tt * fine_h + hh) * fine_w + ww).long()


def _local_window_attention(q, k, v, radius: int):
    """Attention from each query to its (2r+1)^2 spatial neighbours at the same frame.

    ``q/k/v``: [B, heads, T, H, W, head_dim]. Equivalent to gathering neighbours and
    running masked SDPA with one query per token, but without materialising the gather.
    """
    _, _, _, height, width, head_dim = q.shape
    pad = (0, 0, radius, radius, radius, radius)
    kp, vp = F.pad(k, pad), F.pad(v, pad)
    ok = F.pad(torch.ones(height, width, dtype=torch.bool, device=q.device), (radius,) * 4)
    offsets = [(i, j) for i in range(2 * radius + 1) for j in range(2 * radius + 1)]
    scores = torch.stack(
        [(q * kp[:, :, :, i:i + height, j:j + width]).sum(-1, dtype=torch.float32) for i, j in offsets], -1
    ) * head_dim ** -0.5
    mask = torch.stack([ok[i:i + height, j:j + width] for i, j in offsets], -1)
    probs = scores.masked_fill(~mask, float("-inf")).softmax(-1).to(q.dtype)
    out = torch.zeros_like(q)
    for n, (i, j) in enumerate(offsets):
        out = out + probs[..., n:n + 1] * vp[:, :, :, i:i + height, j:j + width]
    return out


_compiled_local_window_attention = None


def local_window_attention(query_video, k, v, token_grid, radius: int) -> torch.Tensor:
    """``[B, heads, N, head_dim]`` in and out; compiled once per grid shape (inference and training)."""
    global _compiled_local_window_attention
    if _compiled_local_window_attention is None:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _compiled_local_window_attention = torch.compile(_local_window_attention, dynamic=False)
    batch, heads, count, head_dim = query_video.shape
    frames, height, width = (int(x) for x in token_grid)
    shape = (batch, heads, frames, height, width, head_dim)
    out = _compiled_local_window_attention(query_video.reshape(shape), k.reshape(shape), v.reshape(shape), radius)
    return out.reshape(batch, heads, count, head_dim)


def position_grid(encoder: nn.Module, frames: int, height: int, width: int, like: torch.Tensor) -> torch.Tensor:
    """Sinusoidal token positions for ``encoder``. A width-pruned student sets ``pos_dim``/``pos_select`` so it adds
    the teacher's grid restricted to the channels it kept (default: a fresh grid of ``inner_dim`` channels)."""
    pos_dim = getattr(encoder, "pos_dim", None) or encoder.inner_dim
    grid = _sinusoidal_grid(frames, height, width, pos_dim, like.device, like.dtype)
    select = getattr(encoder, "pos_select", None)
    return grid if select is None else grid[:, select.to(grid.device)]


class DepthTokenEncoder(nn.Module):
    """Map normalized depth [B,1,F,H,W] to video-patch tokens.

    ``subpatch=1`` pools to one token per video patch. ``subpatch=4`` keeps the
    4x4 feature cells inside each patch. ``raw_pixels`` fills each cell from
    its own depth values instead of a convolution.
    """

    def __init__(
        self,
        inner_dim: int,
        num_tokens: int = 32,
        hidden_channels: int = 32,
        use_global: bool = False,
        subpatch: int = 1,
        raw_pixels: bool = False,
        causal: bool = False,
    ) -> None:
        super().__init__()
        # ``num_tokens`` is unused. The grid comes from the latent the transformer sees.
        del num_tokens
        self.inner_dim = int(inner_dim)
        self.subpatch = int(subpatch)
        self.raw_pixels = bool(raw_pixels)
        self.causal = bool(causal)
        if self.subpatch < 1:
            raise ValueError(f"subpatch must be >= 1, got {self.subpatch}")
        if self.raw_pixels:
            if PIXELS_PER_PATCH % self.subpatch:
                raise ValueError(f"subpatch must divide {PIXELS_PER_PATCH}, got {self.subpatch}")
            cell = PIXELS_PER_PATCH // self.subpatch
            # One weight per raw depth value inside the cell. No spatial kernel.
            self.raw_proj = nn.Linear(cell * cell, self.inner_dim)
            self.backbone = None
            self.proj = None
        else:
            self.raw_proj = None
            if self.causal:
                # Per-frame spatial convs; time is only mixed by ``causal_token_pool``
                # (each token averages its own frames), so no frame sees a later one.
                self.backbone = nn.Sequential(
                    nn.Conv3d(1, hidden_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
                    nn.SiLU(),
                    nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
                    nn.SiLU(),
                    nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
                    nn.SiLU(),
                )
            else:
                self.backbone = nn.Sequential(
                    nn.Conv3d(1, hidden_channels, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1),
                    nn.SiLU(),
                    nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1),
                    nn.SiLU(),
                )
            self.proj = nn.Linear(hidden_channels, self.inner_dim)
        self.global_embed = nn.Parameter(torch.zeros(1, 1, self.inner_dim)) if use_global else None

    def _raw_cell_tokens(
        self,
        depth: torch.Tensor,
        frames: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Project each non-overlapping depth cell to one token.

        A video patch covers ``PIXELS_PER_PATCH`` depth pixels on a side. Those
        pixels are split into ``subpatch`` by ``subpatch`` cells, and each cell's
        values are the linear layer's inputs. No cell shares a pixel with another.
        """
        batch, _, depth_frames, depth_h, depth_w = depth.shape
        if depth_h != height * PIXELS_PER_PATCH or depth_w != width * PIXELS_PER_PATCH:
            raise ValueError(
                f"Raw depth {(depth_h, depth_w)} does not cover video grid {(height, width)} "
                f"at {PIXELS_PER_PATCH} pixels per patch"
            )
        if self.causal:
            # Last frame each token covers, never a later one.
            index = causal_frame_index(frames, depth_frames, depth.device)
            depth = depth[:, :, index]
            frames_per_token = 1
        elif depth_frames % frames == 0:
            frames_per_token = depth_frames // frames
        else:
            index = torch.linspace(0, depth_frames - 1, frames, device=depth.device).round().long()
            depth = depth[:, :, index.clamp(0, depth_frames - 1)]
            frames_per_token = 1
        cell = PIXELS_PER_PATCH // self.subpatch
        fine_h = height * self.subpatch
        fine_w = width * self.subpatch
        values = depth[:, 0].reshape(
            batch, frames, frames_per_token, height, self.subpatch, cell, width, self.subpatch, cell
        )
        # Fine-grid order matches ``subpatch_index``. Frames inside one token
        # stay next to that cell so each frame remains its own key.
        values = values.permute(0, 1, 3, 4, 6, 7, 2, 5, 8).contiguous()
        values = values.reshape(batch, frames * fine_h * fine_w * frames_per_token, cell * cell)
        tokens = self.raw_proj(values.to(dtype=self.raw_proj.weight.dtype))
        grid = _sinusoidal_grid(frames, fine_h, fine_w, self.inner_dim, tokens.device, tokens.dtype)
        return tokens + grid.repeat_interleave(frames_per_token, dim=0)

    def forward(
        self,
        depth: torch.Tensor,
        token_grid: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if depth.ndim != 5 or depth.shape[1] != 1:
            raise ValueError(f"Expected depth [B,1,F,H,W], got {tuple(depth.shape)}")
        frames, height, width = (int(v) for v in token_grid)
        if frames <= 0 or height <= 0 or width <= 0:
            raise ValueError(f"Invalid token grid {token_grid}")
        if self.raw_pixels:
            tokens = self._raw_cell_tokens(depth, frames, height, width)
            global_token = None
            return tokens, global_token
        depth = depth.to(dtype=self.backbone[0].weight.dtype)
        feat = self.backbone(depth)
        fine_h = height * self.subpatch
        fine_w = width * self.subpatch
        if self.causal:
            pooled = F.adaptive_avg_pool3d(feat, (feat.shape[2], fine_h, fine_w))
            # one token per frame (patch_size_t=1): per-frame convs already keep time, so no 8-frame pooling
            local = pooled if feat.shape[2] == frames else causal_token_pool(pooled, frames)
        else:
            local = F.adaptive_avg_pool3d(feat, (frames, fine_h, fine_w))
        # [B, C, T, H, W] → [B, T*H*W, C], width fastest, same as CogVideoX patches.
        tokens = local.flatten(2).transpose(1, 2).contiguous()
        tokens = self.proj(tokens)
        tokens = tokens + position_grid(self, frames, fine_h, fine_w, tokens)
        global_token = None
        if self.global_embed is not None:
            pooled = F.adaptive_avg_pool3d(feat, (1, 1, 1)).flatten(2).transpose(1, 2).contiguous()
            global_token = self.proj(pooled) + self.global_embed.to(dtype=pooled.dtype)
        return tokens, global_token


class SharedKVMemo:
    """Inference-time memo for conditioners whose K/V/out projections are shared by every layer.

    The conditioning tokens are one tensor object in all layers of a forward, so their K/V projection
    (and the clip token's output, whose softmax runs over a single key) is computed once per forward
    instead of once per layer. Keyed on tensor identity; the strong reference keeps the id from being
    reused. Never used with autograd on.
    """

    def _memoized(self, name: str, source: torch.Tensor, heads: int, build):
        memo = self.__dict__.setdefault("_kv_memo", {})
        try:
            version = source._version
        except RuntimeError:  # inference tensors do not track versions
            version = None
        entry = memo.get(name)
        if entry is not None and entry[0] is source and entry[1] == (heads, version):
            return entry[2]
        value = build()
        memo[name] = (source, (heads, version), value)
        return value

    def _project_heads_memo(self, tokens: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``_project_heads`` that is computed once per forward at inference (contiguous ``[B,H,N,hd]``)."""
        if torch.is_grad_enabled():
            return self._project_heads(tokens, heads)
        return self._memoized("kv", tokens, heads, lambda: tuple(t.contiguous() for t in self._project_heads(tokens, heads)))

    def _clip_attend(
        self, query_video: torch.Tensor, global_tokens: torch.Tensor, heads: int, scale: torch.Tensor
    ) -> torch.Tensor:
        """Clip-token branch. One global key means softmax weight 1, so every query gets ``to_out(to_v(g))``.

        Returns ``[B,1,D]`` at inference (broadcasts over queries); the dense ``[B,N,D]`` result otherwise.
        """
        if torch.is_grad_enabled() or global_tokens.shape[1] != 1:
            return self._attend(query_video, global_tokens, heads, scale)
        row = self._memoized("clip", global_tokens, heads, lambda: self.to_out(self.to_v(global_tokens)))
        return row * scale.to(dtype=row.dtype)


class DepthCrossAttnConditioner(SharedKVMemo, nn.Module):
    """Shared depth encoder + K/V + per-layer scales for CogVideoX attn1."""

    def __init__(
        self,
        inner_dim: int,
        num_layers: int,
        num_tokens: int = 32,
        hidden_channels: int = 32,
        scale_init: float = 1.0,
        window_radius: int = 0,
        subpatch: int = 1,
        raw_pixels: bool = False,
        causal: bool = False,
    ) -> None:
        super().__init__()
        # Kept so existing launchers can still pass --depth_cross_tokens.
        del num_tokens
        self.inner_dim = int(inner_dim)
        self.num_layers = int(num_layers)
        self.causal = bool(causal)
        self.window_radius = int(window_radius)
        self.subpatch = int(subpatch)
        self.raw_pixels = bool(raw_pixels)
        if self.window_radius < 0:
            raise ValueError(f"window_radius must be >= 0, got {self.window_radius}")
        if self.subpatch < 1:
            raise ValueError(f"subpatch must be >= 1, got {self.subpatch}")
        if self.subpatch > 1 and self.window_radius > 0:
            raise ValueError("depth_cross_subpatch and depth_cross_window cannot both be set")
        if self.raw_pixels and self.window_radius > 0:
            raise ValueError("depth_cross_raw and depth_cross_window cannot both be set")
        self.encoder = DepthTokenEncoder(
            inner_dim=inner_dim,
            hidden_channels=hidden_channels,
            use_global=self.window_radius > 0 and not self.causal,
            subpatch=self.subpatch,
            raw_pixels=self.raw_pixels,
            causal=self.causal,
        )
        self.to_k = nn.Linear(inner_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(inner_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, inner_dim, bias=True)
        # Non-zero K/V so depth can contribute immediately; mild to_out gain
        # (not exact zeros) so gradients are not killed by a dead path.
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        nn.init.xavier_uniform_(self.to_out.weight, gain=0.1)
        nn.init.zeros_(self.to_out.bias)

        init = max(float(scale_init), 0.0)
        if init <= 0:
            raw_init = -4.0
        else:
            raw_init = float(torch.log(torch.expm1(torch.tensor(init))))
        self.scale_raw = nn.Parameter(torch.full((self.num_layers,), raw_init))
        self.global_scale_raw = (
            nn.Parameter(torch.full((self.num_layers,), raw_init))
            if self.window_radius > 0 and not self.causal
            else None
        )

    def layer_scale(self, layer_idx: int) -> torch.Tensor:
        return F.softplus(self.scale_raw[layer_idx])

    def global_layer_scale(self, layer_idx: int) -> torch.Tensor:
        if self.global_scale_raw is None:
            raise RuntimeError("global scale is only used when window_radius > 0")
        return F.softplus(self.global_scale_raw[layer_idx])

    def attention_kwargs(
        self,
        depth: torch.Tensor,
        latent: torch.Tensor,
        patch_size: int,
        patch_size_t: int | None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        grid = latent_token_grid(latent, patch_size, patch_size_t)
        local, global_token = self.encoder(depth, grid)
        if dtype is not None:
            local = local.to(dtype=dtype)
            if global_token is not None:
                global_token = global_token.to(dtype=dtype)
        packed: dict[str, Any] = {
            "depth_hidden_states": local,
            "depth_token_grid": grid,
        }
        if global_token is not None:
            packed["depth_global_states"] = global_token
        return packed

    def _neighborhood(self, frames: int, height: int, width: int, device: torch.device):
        key = (frames, height, width, self.window_radius, str(device))
        cached = getattr(self, "_neighborhood_cache", None)
        if cached is None or cached[0] != key:
            index, valid = local_neighborhood_index(frames, height, width, self.window_radius, device)
            self._neighborhood_cache = (key, index, valid)
        return self._neighborhood_cache[1], self._neighborhood_cache[2]

    def _project_heads(self, tokens: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, _ = tokens.shape
        k = self.to_k(tokens)
        v = self.to_v(tokens)
        head_dim = k.shape[-1] // heads
        k = k.view(batch, -1, heads, head_dim).transpose(1, 2)
        v = v.view(batch, -1, heads, head_dim).transpose(1, 2)
        return k, v

    def _attend(
        self,
        query_video: torch.Tensor,
        tokens: torch.Tensor,
        heads: int,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Dense attention from every video query to ``tokens`` ``[B,S,D]``."""
        batch, _, _, head_dim = query_video.shape
        k, v = self._project_heads(tokens, heads)
        out = F.scaled_dot_product_attention(query_video, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(batch, -1, heads * head_dim)
        out = self.to_out(out)
        return out * scale.to(dtype=out.dtype)

    def _attend_causal(
        self,
        query_video: torch.Tensor,
        tokens: torch.Tensor,
        heads: int,
        scale: torch.Tensor,
        token_grid: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        """Dense attention where temporal token ``t`` sees depth tokens ``<= t`` only."""
        if token_grid is None:
            raise ValueError("Causal depth attention requires depth_token_grid")
        batch, _, _, head_dim = query_video.shape
        k, v = self._project_heads(tokens, heads)
        out = blockwise_causal_attention(query_video, k, v, int(token_grid[0]))
        out = out.transpose(1, 2).reshape(batch, -1, heads * head_dim)
        return self.to_out(out) * scale.to(dtype=out.dtype)

    def depth_attend(
        self,
        layer_idx: int,
        query_video: torch.Tensor,
        depth_tokens: torch.Tensor,
        heads: int,
        token_grid: tuple[int, int, int] | None = None,
        global_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``query_video``: [B, heads, T_v, head_dim] → output [B, T_v, D]."""
        if self.subpatch > 1:
            return self._attend_subpatch(layer_idx, query_video, depth_tokens, heads, token_grid)
        if self.window_radius <= 0:
            if self.causal:
                return self._attend_causal(query_video, depth_tokens, heads, self.layer_scale(layer_idx), token_grid)
            return self._attend(query_video, depth_tokens, heads, self.layer_scale(layer_idx))
        if token_grid is None or (global_tokens is None and not self.causal):
            raise ValueError("Local depth attention requires depth_token_grid and depth_global_states")
        frames, height, width = (int(v) for v in token_grid)
        count = frames * height * width
        if depth_tokens.shape[1] != count or query_video.shape[2] != count:
            raise ValueError(
                f"Local depth grid {token_grid} has {count} tokens, "
                f"got depth {tuple(depth_tokens.shape)} and queries {tuple(query_video.shape)}"
            )
        batch, _, _, head_dim = query_video.shape
        k, v = self._project_heads_memo(depth_tokens, heads)
        if not torch.is_grad_enabled() or not os.environ.get("LOCAL_ATTN_GATHER"):   # shift-based window (no 9x gather) also for training; LOCAL_ATTN_GATHER=1 restores the old path
            local = local_window_attention(query_video, k, v, token_grid, self.window_radius)
            local = local.transpose(1, 2).reshape(batch, count, heads * head_dim)
            local = self.to_out(local) * self.layer_scale(layer_idx).to(dtype=local.dtype)
            if self.causal:
                return local
            clip = self._clip_attend(query_video, global_tokens, heads, self.global_layer_scale(layer_idx))
            return local + clip.to(dtype=local.dtype)
        index, valid = self._neighborhood(frames, height, width, query_video.device)
        k_local = k[:, :, index, :].contiguous()
        v_local = v[:, :, index, :].contiguous()
        _, _, _, window, _ = k_local.shape
        query = query_video.reshape(batch * heads * count, 1, head_dim)
        keys = k_local.reshape(batch * heads * count, window, head_dim)
        values = v_local.reshape(batch * heads * count, window, head_dim)
        mask = valid.to(device=query_video.device)
        mask = mask.view(1, 1, count, window).expand(batch, heads, count, window)
        mask = mask.reshape(batch * heads * count, 1, window)
        local = F.scaled_dot_product_attention(
            query, keys, values, attn_mask=mask, dropout_p=0.0, is_causal=False
        )
        local = local.reshape(batch, heads, count, head_dim).transpose(1, 2).reshape(batch, count, heads * head_dim)
        local = self.to_out(local) * self.layer_scale(layer_idx).to(dtype=local.dtype)
        if self.causal:
            # The clip-level token averages the whole clip, so it would leak future frames.
            return local
        clip = self._clip_attend(query_video, global_tokens, heads, self.global_layer_scale(layer_idx))
        return local + clip.to(dtype=local.dtype)

    def _subpatch_index(self, frames: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        key = (frames, height, width, self.subpatch, str(device))
        cached = getattr(self, "_subpatch_cache", None)
        if cached is None or cached[0] != key:
            index = subpatch_index(frames, height, width, self.subpatch, device)
            self._subpatch_cache = (key, index)
        return self._subpatch_cache[1]

    def _attend_subpatch(
        self,
        layer_idx: int,
        query_video: torch.Tensor,
        depth_tokens: torch.Tensor,
        heads: int,
        token_grid: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        if token_grid is None:
            raise ValueError("Subpatch depth attention requires depth_token_grid")
        frames, height, width = (int(v) for v in token_grid)
        queries = frames * height * width
        cells = self.subpatch * self.subpatch
        if query_video.shape[2] != queries or depth_tokens.shape[1] % (queries * cells) != 0:
            raise ValueError(
                f"Subpatch {self.subpatch} on video grid {token_grid} needs {queries} queries and "
                f"a multiple of {queries * cells} depth tokens, got queries {tuple(query_video.shape)} "
                f"and depth {tuple(depth_tokens.shape)}"
            )
        frames_per_token = depth_tokens.shape[1] // (queries * cells)
        batch, _, _, head_dim = query_video.shape
        index = self._subpatch_index(frames, height, width, query_video.device)
        if frames_per_token > 1:
            offsets = torch.arange(frames_per_token, device=index.device)
            index = (index[:, :, None] * frames_per_token + offsets).reshape(queries, cells * frames_per_token)
        keys_per_query = cells * frames_per_token
        k, v = self._project_heads_memo(depth_tokens, heads)
        k_local = k[:, :, index, :].contiguous()
        v_local = v[:, :, index, :].contiguous()
        query = query_video.reshape(batch * heads * queries, 1, head_dim)
        keys = k_local.reshape(batch * heads * queries, keys_per_query, head_dim)
        values = v_local.reshape(batch * heads * queries, keys_per_query, head_dim)
        local = F.scaled_dot_product_attention(query, keys, values, dropout_p=0.0, is_causal=False)
        local = local.reshape(batch, heads, queries, head_dim).transpose(1, 2).reshape(batch, queries, heads * head_dim)
        return self.to_out(local) * self.layer_scale(layer_idx).to(dtype=local.dtype)


def target_only_joint_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, text_len: int, num_frames: int
) -> torch.Tensor:
    """Joint attention where the newest frame's queries see only text and their own frame (context frames hidden).

    Text and context-frame queries attend to everything as usual, so the context tokens keep evolving through the
    blocks. Tokens are ``[text; frame 0; ...; frame F-1]`` and the newest frame is last.
    """
    video = query.shape[2] - text_len
    if video % num_frames:
        raise ValueError(f"{video} video tokens do not split into {num_frames} frames")
    split = query.shape[2] - video // num_frames
    out_rest = F.scaled_dot_product_attention(query[:, :, :split], key, value, dropout_p=0.0, is_causal=False)
    keep = torch.cat([key[:, :, :text_len], key[:, :, split:]], dim=2)
    keep_v = torch.cat([value[:, :, :text_len], value[:, :, split:]], dim=2)
    out_target = F.scaled_dot_product_attention(query[:, :, split:], keep, keep_v, dropout_p=0.0, is_causal=False)
    return torch.cat([out_rest, out_target], dim=2)


class DepthCogVideoXAttnProcessor:
    """Drop-in CogVideoX attn processor with optional depth and motion branches.

    Not an ``nn.Module``: weights live on the conditioner modules.
    """

    def __init__(
        self,
        layer_idx: int,
        conditioner: DepthCrossAttnConditioner | None = None,
        motion_conditioner: nn.Module | None = None,
        causal: bool = False,
        history_conditioner: nn.Module | None = None,
    ) -> None:
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("DepthCogVideoXAttnProcessor requires PyTorch 2.0+")
        if conditioner is None and motion_conditioner is None and history_conditioner is None and not causal:
            raise ValueError("DepthCogVideoXAttnProcessor needs a depth, motion or history conditioner")
        self.causal = bool(causal)
        self.layer_idx = int(layer_idx)
        self.conditioner = conditioner
        self.motion_conditioner = motion_conditioner
        self.history_conditioner = history_conditioner

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        depth_hidden_states: torch.Tensor | None = None,
        depth_token_grid: tuple[int, int, int] | None = None,
        depth_global_states: torch.Tensor | None = None,
        motion_hidden_states: torch.Tensor | None = None,
        motion_token_grid: tuple[int, int, int] | None = None,
        motion_global_states: torch.Tensor | None = None,
        causal_token_grid: tuple[int, int, int] | None = None,
        kv_cache: Any = None,
        history_k: torch.Tensor | None = None,
        history_v: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        history_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        history_tokens: torch.Tensor | None = None,
        history_index: torch.Tensor | None = None,
        ctx_visible: tuple[int, int] | None = None,
        ctx_hidden: tuple[int, ...] | None = None,
        ctx_num_frames: int | None = None,
        ctx_record: Any = None,
        ctx_kv: Any = None,
        sparse_ctx_mask: torch.Tensor | None = None,
        attn_probe: Any = None,
        local_block_mask: Any = None,
        local_tiled: dict | None = None,
        frame_cache: Any = None,
        causal_band: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        text_seq_length = encoder_hidden_states.size(1)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        batch_size, sequence_length, _ = hidden_states.shape

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        key_pre = None
        if ctx_record is None and frame_cache is None and compiled_glue.can_fuse_qk_norm_rope(attn, image_rotary_emb):
            query, key = compiled_glue.qk_norm_rope(attn, query, key, image_rotary_emb, text_seq_length)
        else:
            if attn.norm_q is not None:
                query = attn.norm_q(query)
            if attn.norm_k is not None:
                key = attn.norm_k(key)
            if ctx_record is not None:
                # K/V of this frame's video tokens for later frames to read: post norm_k, before RoPE.
                ctx_record.store(self.layer_idx, key[:, :, text_seq_length:].clone(), value[:, :, text_seq_length:])
            if frame_cache is not None:
                key_pre = key[:, :, text_seq_length:].clone()  # streamed per-frame cache stores un-rotated K

            if image_rotary_emb is not None:
                from diffusers.models.embeddings import apply_rotary_emb

                query[:, :, text_seq_length:] = apply_rotary_emb(
                    query[:, :, text_seq_length:], image_rotary_emb
                )
                if not attn.is_cross_attention:
                    key[:, :, text_seq_length:] = apply_rotary_emb(
                        key[:, :, text_seq_length:], image_rotary_emb
                    )

        # Text-free student: the (constant) text K/V live on the module, the text stream is never computed. Zero text
        # queries keep every attention path below (causal, frame cache, kv cache) unchanged; their rows are dropped.
        const_text = getattr(attn, "text_k", None)
        if const_text is not None:
            n_text = const_text.shape[2]
            key = torch.cat([attn.text_k.to(key.dtype).expand(batch_size, -1, -1, -1), key], dim=2)
            value = torch.cat([attn.text_v.to(value.dtype).expand(batch_size, -1, -1, -1), value], dim=2)
            query = torch.cat([query.new_zeros(batch_size, query.shape[1], n_text, query.shape[3]), query], dim=2)
            text_seq_length = n_text

        # Keep a RoPE'd video query for the depth branch before SDPA overwrites naming.
        query_video = query[:, :, text_seq_length:]

        if ctx_kv is not None:
            if self.causal or kv_cache is not None or attention_mask is not None or history_tokens is not None or ctx_visible is not None:
                raise ValueError("ctx_kv cannot be combined with causal, kv_cache, attention_mask, history memory or ctx_visible")
            hist_k, hist_v = ctx_kv.layer(self.layer_idx, key.device, key.dtype)
            key = torch.cat([key, hist_k], dim=2)
            value = torch.cat([value, hist_v], dim=2)

        if attn_probe is not None:
            attn_probe.update(self.layer_idx, query[:, :, text_seq_length:], key)

        memory = None
        if history_tokens is not None:
            if self.history_conditioner is None:
                raise RuntimeError("History memory was passed but no history conditioner is installed")
            memory = self.history_conditioner.memory_kv(
                self.layer_idx, attn, history_tokens, history_index, history_rope, dtype=key.dtype
            )

        if frame_cache is not None:
            if kv_cache is not None or attention_mask is not None or memory is not None:
                raise ValueError("frame_cache cannot be combined with kv_cache, attention_mask or history memory")
            from .frame_stream import stream_frame_attention

            attn_out = stream_frame_attention(query, key, value, text_seq_length, frame_cache, self.layer_idx)
            frame_cache.store(self.layer_idx, key_pre, value[:, :, text_seq_length:])
        elif memory is not None:
            if self.causal or kv_cache is not None:
                raise ValueError("History memory cannot be combined with causal attention")
            attn_out = self.history_conditioner.attend_with_memory(
                query, key, value, memory, attention_mask, layer_idx=self.layer_idx
            )
        elif local_tiled is not None:
            if kv_cache is not None or attention_mask is not None:
                raise ValueError("local_tiled cannot be combined with kv_cache or attention_mask")
            from .sparse_ctx import local_tiled_attention

            attn_out = local_tiled_attention(
                query, key, value, local_tiled["frames"], local_tiled["grid"], text_seq_length,
                local_tiled["radius"], local_tiled.get("tile", 8), causal=self.causal,
            )
        elif local_block_mask is not None:
            if self.causal or kv_cache is not None or attention_mask is not None:
                raise ValueError("local_block_mask cannot be combined with causal, kv_cache or attention_mask")
            from .sparse_ctx import flex_local_attention

            attn_out = flex_local_attention(query, key, value, local_block_mask)
        elif sparse_ctx_mask is not None:
            if self.causal or kv_cache is not None or attention_mask is not None:
                raise ValueError("sparse_ctx cannot be combined with causal, kv_cache or attention_mask")
            from .sparse_ctx import sparse_ctx_joint_attention

            attn_out = sparse_ctx_joint_attention(query, key, value, sparse_ctx_mask.to(query.device))
        elif ctx_hidden is not None and self.layer_idx in ctx_hidden:
            if self.causal or kv_cache is not None or attention_mask is not None:
                raise ValueError("ctx_hidden ablation cannot be combined with causal, kv_cache or attention_mask")
            attn_out = target_only_joint_attention(query, key, value, text_seq_length, int(ctx_num_frames))
        elif ctx_visible is not None and not ctx_visible[0] <= self.layer_idx < ctx_visible[1]:
            if self.causal or kv_cache is not None or attention_mask is not None:
                raise ValueError("ctx_visible probe cannot be combined with causal, kv_cache or attention_mask")
            attn_out = target_only_joint_attention(query, key, value, text_seq_length, int(ctx_num_frames))
        elif kv_cache is not None:
            # Streaming: hidden_states holds one new temporal token; earlier tokens come from the cache.
            if not self.causal:
                raise ValueError("kv_cache needs causal attention processors")
            from .kv_cache import cached_joint_attention

            attn_out = cached_joint_attention(query, key, value, text_seq_length, kv_cache, self.layer_idx)
        elif self.causal:
            if causal_token_grid is None:
                raise ValueError("Causal attention needs causal_token_grid in attention_kwargs")
            if attention_mask is not None:
                raise ValueError("attention_mask cannot be combined with causal attention")
            attn_out = causal_joint_attention(query, key, value, text_seq_length, int(causal_token_grid[0]), band=causal_band)
        else:
            attn_out = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
        if const_text is not None:
            attn_out = attn_out[:, :, text_seq_length:]  # drop the dummy text rows before the output projection
            text_seq_length = 0
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        attn_out = attn.to_out[0](attn_out)
        attn_out = attn.to_out[1](attn_out)

        encoder_out, video_out = attn_out.split(
            [text_seq_length, attn_out.size(1) - text_seq_length], dim=1
        )

        if depth_hidden_states is not None:
            if self.conditioner is None:
                raise RuntimeError("Depth tokens were passed but no depth conditioner is installed")
            depth_tokens = depth_hidden_states.to(dtype=video_out.dtype, device=video_out.device)
            if depth_tokens.ndim != 3:
                raise ValueError(
                    f"depth_hidden_states must be [B,N,D], got {tuple(depth_tokens.shape)}"
                )
            if depth_global_states is not None:
                depth_global_states = depth_global_states.to(dtype=video_out.dtype, device=video_out.device)
            depth_delta = self.conditioner.depth_attend(
                self.layer_idx,
                query_video,
                depth_tokens,
                attn.heads,
                token_grid=depth_token_grid,
                global_tokens=depth_global_states,
            )
            video_out = video_out + depth_delta.to(dtype=video_out.dtype)

        if motion_hidden_states is not None:
            if self.motion_conditioner is None:
                raise RuntimeError("Motion tokens were passed but no motion conditioner is installed")
            motion_tokens = motion_hidden_states.to(dtype=video_out.dtype, device=video_out.device)
            if motion_tokens.ndim != 3:
                raise ValueError(
                    f"motion_hidden_states must be [B,N,D], got {tuple(motion_tokens.shape)}"
                )
            if motion_global_states is not None:
                motion_global_states = motion_global_states.to(dtype=video_out.dtype, device=video_out.device)
            motion_delta = self.motion_conditioner.motion_attend(
                self.layer_idx,
                query_video,
                motion_tokens,
                attn.heads,
                token_grid=motion_token_grid,
                global_tokens=motion_global_states,
            )
            video_out = video_out + motion_delta.to(dtype=video_out.dtype)

        if history_k is not None:
            if self.history_conditioner is None:
                raise RuntimeError("History tokens were passed but no history conditioner is installed")
            history_delta = self.history_conditioner.history_attend(
                self.layer_idx, query_video, attn, history_k.to(video_out.device), history_v.to(video_out.device),
                history_mask, tuple(t.to(video_out.device) for t in history_rope),
            )
            video_out = video_out + history_delta.to(dtype=video_out.dtype)

        return video_out, encoder_out


def install_depth_cross_attn_processors(
    transformer: nn.Module,
    conditioner: DepthCrossAttnConditioner | None = None,
    motion_conditioner: nn.Module | None = None,
    causal: bool = False,
    history_conditioner: nn.Module | None = None,
) -> None:
    """Replace every CogVideoX attn1 processor with a depth/motion/history-aware one.

    With ``causal=True`` the processors also run frame-causal joint attention
    (needs ``causal_token_grid`` in ``attention_kwargs``) and no conditioner is
    required, so RGB-only models can be made causal too.
    """
    if conditioner is None and motion_conditioner is None and history_conditioner is None and not causal:
        raise ValueError("install_depth_cross_attn_processors needs a depth, motion or history conditioner")
    reference = next((c for c in (conditioner, motion_conditioner, history_conditioner) if c is not None), None)
    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None and hasattr(transformer, "module"):
        blocks = getattr(transformer.module, "transformer_blocks", None)
    if blocks is None:
        raise ValueError("Could not find transformer_blocks on transformer")
    if reference is not None and len(blocks) != reference.num_layers:
        raise ValueError(
            f"Conditioner num_layers={reference.num_layers} != transformer blocks={len(blocks)}"
        )
    if (
        conditioner is not None
        and motion_conditioner is not None
        and conditioner.num_layers != motion_conditioner.num_layers
    ):
        raise ValueError(
            f"Depth layers {conditioner.num_layers} != motion layers {motion_conditioner.num_layers}"
        )
    processor_map = {
        f"transformer_blocks.{i}.attn1.processor": DepthCogVideoXAttnProcessor(
            i, conditioner, motion_conditioner, causal=causal, history_conditioner=history_conditioner
        )
        for i in range(len(blocks))
    }
    # Prefer the unwrapped module for set_attn_processor when PEFT/DDP wrapped.
    target = transformer
    if hasattr(transformer, "set_attn_processor"):
        target.set_attn_processor(processor_map)
    elif hasattr(transformer, "module") and hasattr(transformer.module, "set_attn_processor"):
        transformer.module.set_attn_processor(processor_map)
    else:
        raise ValueError("transformer has no set_attn_processor")


def save_depth_cross_attn(module: nn.Module, output_dir: str | Path) -> Path:
    path = Path(output_dir) / "depth_cross_attn.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(module.state_dict(), path)
    return path


def adapt_state_to_causal(module: nn.Module, state: dict) -> dict:
    """Load a non-causal conditioner checkpoint into a causal one.

    The causal encoders use per-frame (1,3,3) convs, so each (3,3,3) kernel is reduced by summing its temporal taps
    (exact for inputs that are constant in time). The clip-global parameters have no counterpart and are dropped.
    """
    if not getattr(module, "causal", False):
        return state
    target = module.state_dict()
    out = {}
    for key, value in state.items():
        if key not in target:
            continue
        want = target[key]
        if (value.shape != want.shape and value.ndim == 5 and want.ndim == 5 and value.shape[2] == 3
                and want.shape[2] == 1 and value.shape[:2] == want.shape[:2] and value.shape[3:] == want.shape[3:]):
            value = value.sum(dim=2, keepdim=True)
        out[key] = value
    return out


def load_depth_cross_attn(module: nn.Module, path: str | Path, strict: bool = True) -> None:
    state = adapt_state_to_causal(module, torch.load(path, map_location="cpu"))
    module.load_state_dict(state, strict=strict)
