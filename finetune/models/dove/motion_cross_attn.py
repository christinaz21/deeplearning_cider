"""Low-resolution velocity as extra attention inside CogVideoX joint attn.

RGB still goes through the frozen VAE alone. Motion is not a VAE channel and
is not upsampled to the high-resolution depth grid.

One video token covers 16 RGB pixels (VAE stride 8, patch size 2). On the x4
grid that token covers a 4x4 block of ``(vx, vy)``; on the x8 grid it covers
a 2x2 block. ``pixels_per_patch`` follows that scale.

The local setting matches the local low-resolution depth ablation.
``window_radius=1`` and ``subpatch=1`` run a conv encoder, pool that block
to one token, attend to the same-time 3x3 neighborhood, then add a
clip-level token through a second scale. ``subpatch=4`` instead keeps each
low-resolution pixel as its own key and does not use the neighborhood.

Inside each attn1 processor, after the depth residual if depth is enabled:

    video += scale_ell * to_out( Softmax(Q_video K_motion^T) V_motion )
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_attention import blockwise_causal_attention, causal_frame_index, causal_token_pool
from .depth_cross_attn import (
    SharedKVMemo,
    local_window_attention,
    PIXELS_PER_PATCH,
    _sinusoidal_grid,
    position_grid,
    latent_token_grid,
    local_neighborhood_index,
    subpatch_index,
)
from .rgbd import match_depth_resolution

# x4 grid: one video patch covers this many motion pixels on a side.
LR_PIXELS_PER_PATCH = PIXELS_PER_PATCH // 4


def _motion_downsample_strides(pixels_per_patch: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Spatial stride product equals ``pixels_per_patch``. Time is unchanged.

    Two stride-2 layers match the x4 grid (4 pixels per token). The x8 grid
    has 2 pixels per token, so the second layer keeps its temporal stride and
    does not downsample space again. Weight shapes stay the same.
    """
    if pixels_per_patch not in (1, 2, 4, 8, 16):
        raise ValueError(f"pixels_per_patch must be 1, 2, 4, 8, or 16, got {pixels_per_patch}")
    # Two layers. Their spatial strides multiply to pixels_per_patch.
    # 16 is the full 480p grid (VAE stride 8 times patch size 2).
    if pixels_per_patch <= 4:
        first_spatial = 2 if pixels_per_patch >= 2 else 1
        second_spatial = 2 if pixels_per_patch >= 4 else 1
    elif pixels_per_patch == 8:
        first_spatial, second_spatial = 4, 2
    else:
        first_spatial, second_spatial = 4, 4
    return (2, first_spatial, first_spatial), (2, second_spatial, second_spatial)


class MotionTokenEncoder(nn.Module):
    """Map normalized motion ``[B, 2, F, H, W]`` in ``[-1, 1]`` to patch tokens.

    ``H`` and ``W`` are the low-resolution grid. ``subpatch=1`` uses the same
    conv-and-pool encoder as local depth, with two input channels. A larger
    subpatch projects each raw ``(vx, vy)`` cell with a linear layer.
    """

    def __init__(
        self,
        inner_dim: int,
        subpatch: int = 1,
        hidden_channels: int = 32,
        use_global: bool = False,
        pixels_per_patch: int = LR_PIXELS_PER_PATCH,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.inner_dim = int(inner_dim)
        self.causal = bool(causal)
        self.subpatch = int(subpatch)
        self.pixels_per_patch = int(pixels_per_patch)
        self.in_channels = 2
        if self.subpatch < 1:
            raise ValueError(f"subpatch must be >= 1, got {self.subpatch}")
        if self.pixels_per_patch < 1:
            raise ValueError(f"pixels_per_patch must be >= 1, got {self.pixels_per_patch}")
        if self.pixels_per_patch % self.subpatch:
            raise ValueError(
                f"motion subpatch must divide {self.pixels_per_patch} LR pixels per video patch, "
                f"got {self.subpatch}"
            )
        if self.subpatch == 1:
            self.raw_proj = None
            self.cell = None
            stride_a, stride_b = _motion_downsample_strides(self.pixels_per_patch)
            if self.causal:
                # Per-frame spatial convs; time is mixed only by ``causal_token_pool``.
                stride_a = (1,) + stride_a[1:]
                stride_b = (1,) + stride_b[1:]
                kernel, pad = (1, 3, 3), (0, 1, 1)
            else:
                kernel, pad = 3, 1
            self.backbone = nn.Sequential(
                nn.Conv3d(2, hidden_channels, kernel_size=kernel, padding=pad),
                nn.SiLU(),
                nn.Conv3d(hidden_channels, hidden_channels, kernel_size=kernel, stride=stride_a, padding=pad),
                nn.SiLU(),
                nn.Conv3d(hidden_channels, hidden_channels, kernel_size=kernel, stride=stride_b, padding=pad),
                nn.SiLU(),
            )
            self.proj = nn.Linear(hidden_channels, self.inner_dim)
            self.global_embed = nn.Parameter(torch.zeros(1, 1, self.inner_dim)) if use_global else None
        else:
            cell = self.pixels_per_patch // self.subpatch
            self.cell = cell
            self.raw_proj = nn.Linear(cell * cell * 2, self.inner_dim)
            self.backbone = None
            self.proj = None
            self.global_embed = None

    def forward(
        self,
        motion: torch.Tensor,
        token_grid: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if motion.ndim != 5 or motion.shape[1] != self.in_channels:
            raise ValueError(f"Expected motion [B,{self.in_channels},F,H,W], got {tuple(motion.shape)}")
        frames, height, width = (int(v) for v in token_grid)
        if frames <= 0 or height <= 0 or width <= 0:
            raise ValueError(f"Invalid token grid {token_grid}")
        batch, _, motion_frames, motion_h, motion_w = motion.shape
        expected = (height * self.pixels_per_patch, width * self.pixels_per_patch)
        if (motion_h, motion_w) != expected:
            raise ValueError(
                f"Low-resolution motion {(motion_h, motion_w)} does not cover video grid "
                f"{(height, width)} at {self.pixels_per_patch} motion pixels per patch. "
                "Pass the low-resolution velocity grid, not a high-resolution buffer."
            )
        if self.backbone is not None:
            motion = motion.to(dtype=self.backbone[0].weight.dtype)
            feat = self.backbone(motion)
            fine_h = height * self.subpatch
            fine_w = width * self.subpatch
            if feat.shape[-2] != fine_h or feat.shape[-1] != fine_w:
                raise ValueError(
                    f"Motion encoder spatial {tuple(feat.shape[-2:])} does not match token grid "
                    f"{(fine_h, fine_w)} at {self.pixels_per_patch} pixels per patch."
                )
            if self.causal:
                pooled = F.adaptive_avg_pool3d(feat, (feat.shape[2], fine_h, fine_w))
                # one token per frame (patch_size_t=1): per-frame convs already keep time, so no 8-frame pooling
                local = pooled if feat.shape[2] == frames else causal_token_pool(pooled, frames)
            else:
                local = F.adaptive_avg_pool3d(feat, (frames, fine_h, fine_w))
            tokens = local.flatten(2).transpose(1, 2).contiguous()
            tokens = self.proj(tokens)
            tokens = tokens + position_grid(self, frames, fine_h, fine_w, tokens)
            global_token = None
            if self.global_embed is not None:
                pooled = F.adaptive_avg_pool3d(feat, (1, 1, 1)).flatten(2).transpose(1, 2).contiguous()
                global_token = self.proj(pooled) + self.global_embed.to(dtype=pooled.dtype)
            return tokens, global_token
        if self.causal:
            index = causal_frame_index(frames, motion_frames, motion.device)
            motion = motion[:, :, index]
            frames_per_token = 1
        elif motion_frames % frames == 0:
            frames_per_token = motion_frames // frames
        else:
            index = torch.linspace(0, motion_frames - 1, frames, device=motion.device).round().long()
            motion = motion[:, :, index.clamp(0, motion_frames - 1)]
            frames_per_token = 1
        cell = self.cell
        fine_h = height * self.subpatch
        fine_w = width * self.subpatch
        values = motion.reshape(
            batch, 2, frames, frames_per_token, height, self.subpatch, cell, width, self.subpatch, cell
        )
        # Width-fastest fine grid, then the frames that share one video token,
        # then the raw (vx, vy) values inside the cell. Matches ``subpatch_index``.
        values = values.permute(0, 2, 4, 5, 7, 8, 3, 6, 9, 1).contiguous()
        values = values.reshape(batch, frames * fine_h * fine_w * frames_per_token, cell * cell * 2)
        tokens = self.raw_proj(values.to(dtype=self.raw_proj.weight.dtype))
        grid = _sinusoidal_grid(frames, fine_h, fine_w, self.inner_dim, tokens.device, tokens.dtype)
        return tokens + grid.repeat_interleave(frames_per_token, dim=0), None


class MotionCrossAttnConditioner(SharedKVMemo, nn.Module):
    """Motion encoder plus its own K/V and per-layer scales."""

    def __init__(
        self,
        inner_dim: int,
        num_layers: int,
        subpatch: int = 1,
        scale_init: float = 1.0,
        window_radius: int = 0,
        hidden_channels: int = 32,
        pixels_per_patch: int = LR_PIXELS_PER_PATCH,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.inner_dim = int(inner_dim)
        self.num_layers = int(num_layers)
        self.causal = bool(causal)
        self.subpatch = int(subpatch)
        self.window_radius = int(window_radius)
        self.pixels_per_patch = int(pixels_per_patch)
        if self.window_radius < 0:
            raise ValueError(f"window_radius must be >= 0, got {self.window_radius}")
        if self.subpatch > 1 and self.window_radius > 0:
            raise ValueError("motion subpatch and window_radius cannot both be set")
        self.encoder = MotionTokenEncoder(
            inner_dim=inner_dim,
            subpatch=self.subpatch,
            hidden_channels=hidden_channels,
            use_global=self.window_radius > 0 and not self.causal,
            pixels_per_patch=self.pixels_per_patch,
            causal=self.causal,
        )
        self.to_k = nn.Linear(inner_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(inner_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, inner_dim, bias=True)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        nn.init.xavier_uniform_(self.to_out.weight, gain=0.1)
        nn.init.zeros_(self.to_out.bias)

        # alpha = softplus(scale_raw). softplus(0) is ln(2) ≈ 0.693, so a raw
        # init of 0 is not a small residual. scale_init is that alpha.
        # scale_init <= 0 stores raw=-4, and softplus(-4) ≈ 0.018.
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
        motion: torch.Tensor,
        latent: torch.Tensor,
        patch_size: int,
        patch_size_t: int | None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        grid = latent_token_grid(latent, patch_size, patch_size_t)
        tokens, global_token = self.encoder(motion, grid)
        if dtype is not None:
            tokens = tokens.to(dtype=dtype)
            if global_token is not None:
                global_token = global_token.to(dtype=dtype)
        packed: dict[str, Any] = {"motion_hidden_states": tokens, "motion_token_grid": grid}
        if global_token is not None:
            packed["motion_global_states"] = global_token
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
        batch, _, _, head_dim = query_video.shape
        k, v = self._project_heads(tokens, heads)
        out = F.scaled_dot_product_attention(query_video, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(batch, -1, heads * head_dim)
        return self.to_out(out) * scale.to(dtype=out.dtype)

    def _attend_causal(
        self,
        query_video: torch.Tensor,
        tokens: torch.Tensor,
        heads: int,
        scale: torch.Tensor,
        token_grid: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        """Dense attention where temporal token ``t`` sees motion tokens ``<= t`` only."""
        if token_grid is None:
            raise ValueError("Causal motion attention requires motion_token_grid")
        batch, _, _, head_dim = query_video.shape
        k, v = self._project_heads(tokens, heads)
        out = blockwise_causal_attention(query_video, k, v, int(token_grid[0]))
        out = out.transpose(1, 2).reshape(batch, -1, heads * head_dim)
        return self.to_out(out) * scale.to(dtype=out.dtype)

    def _subpatch_index(self, frames: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        key = (frames, height, width, self.subpatch, str(device))
        cached = getattr(self, "_subpatch_cache", None)
        if cached is None or cached[0] != key:
            index = subpatch_index(frames, height, width, self.subpatch, device)
            self._subpatch_cache = (key, index)
        return self._subpatch_cache[1]

    def motion_attend(
        self,
        layer_idx: int,
        query_video: torch.Tensor,
        motion_tokens: torch.Tensor,
        heads: int,
        token_grid: tuple[int, int, int] | None = None,
        global_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``query_video``: [B, heads, T_v, head_dim] → output [B, T_v, D]."""
        if self.subpatch > 1:
            return self._attend_subpatch(layer_idx, query_video, motion_tokens, heads, token_grid)
        if self.window_radius <= 0:
            if self.causal:
                return self._attend_causal(query_video, motion_tokens, heads, self.layer_scale(layer_idx), token_grid)
            return self._attend(query_video, motion_tokens, heads, self.layer_scale(layer_idx))
        if token_grid is None or (global_tokens is None and not self.causal):
            raise ValueError("Local motion attention requires motion_token_grid and motion_global_states")
        frames, height, width = (int(v) for v in token_grid)
        count = frames * height * width
        if motion_tokens.shape[1] != count or query_video.shape[2] != count:
            raise ValueError(
                f"Local motion grid {token_grid} has {count} tokens, "
                f"got motion {tuple(motion_tokens.shape)} and queries {tuple(query_video.shape)}"
            )
        batch, _, _, head_dim = query_video.shape
        k, v = self._project_heads_memo(motion_tokens, heads)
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
            # The clip-level token averages the whole clip and would leak future frames.
            return local
        clip = self._clip_attend(query_video, global_tokens, heads, self.global_layer_scale(layer_idx))
        return local + clip.to(dtype=local.dtype)

    def _attend_subpatch(
        self,
        layer_idx: int,
        query_video: torch.Tensor,
        motion_tokens: torch.Tensor,
        heads: int,
        token_grid: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        if token_grid is None:
            raise ValueError("Subpatch motion attention requires motion_token_grid")
        frames, height, width = (int(v) for v in token_grid)
        queries = frames * height * width
        cells = self.subpatch * self.subpatch
        if query_video.shape[2] != queries or motion_tokens.shape[1] % (queries * cells) != 0:
            raise ValueError(
                f"Subpatch {self.subpatch} on video grid {token_grid} needs {queries} queries and "
                f"a multiple of {queries * cells} motion tokens, got queries {tuple(query_video.shape)} "
                f"and motion {tuple(motion_tokens.shape)}"
            )
        frames_per_token = motion_tokens.shape[1] // (queries * cells)
        batch, _, _, head_dim = query_video.shape
        index = self._subpatch_index(frames, height, width, query_video.device)
        if frames_per_token > 1:
            offsets = torch.arange(frames_per_token, device=index.device)
            index = (index[:, :, None] * frames_per_token + offsets).reshape(queries, cells * frames_per_token)
        keys_per_query = cells * frames_per_token
        k, v = self._project_heads_memo(motion_tokens, heads)
        k_local = k[:, :, index, :].contiguous()
        v_local = v[:, :, index, :].contiguous()
        query = query_video.reshape(batch * heads * queries, 1, head_dim)
        keys = k_local.reshape(batch * heads * queries, keys_per_query, head_dim)
        values = v_local.reshape(batch * heads * queries, keys_per_query, head_dim)
        local = F.scaled_dot_product_attention(query, keys, values, dropout_p=0.0, is_causal=False)
        local = local.reshape(batch, heads, queries, head_dim).transpose(1, 2).reshape(batch, queries, heads * head_dim)
        return self.to_out(local) * self.layer_scale(layer_idx).to(dtype=local.dtype)


def build_motion_cross_attn(
    transformer: nn.Module,
    subpatch: int,
    scale_init: float,
    window_radius: int = 0,
    hidden_channels: int = 32,
    sr_scale: int = 4,
    motion_at_hr: bool = False,
    causal: bool = False,
) -> MotionCrossAttnConditioner:
    cfg = transformer.config
    inner_dim = cfg.num_attention_heads * cfg.attention_head_dim
    if sr_scale < 2 or PIXELS_PER_PATCH % int(sr_scale):
        raise ValueError(f"sr_scale must divide {PIXELS_PER_PATCH} RGB pixels per patch, got {sr_scale}")
    # HR velocity covers every 480p pixel, so one token sees 16 of them.
    # The low-resolution grid sees 16/sr_scale pixels per token.
    pixels_per_patch = PIXELS_PER_PATCH if motion_at_hr else PIXELS_PER_PATCH // int(sr_scale)
    return MotionCrossAttnConditioner(
        inner_dim=inner_dim,
        num_layers=cfg.num_layers,
        subpatch=subpatch,
        scale_init=scale_init,
        window_radius=window_radius,
        hidden_channels=hidden_channels,
        pixels_per_patch=pixels_per_patch,
        causal=causal,
    )


def load_lr_motion(
    path: str | Path,
    n_frames: int,
    lq_height: int,
    lq_width: int,
    motion_scale: float,
    scale: int = 4,
    motion_at_hr: bool = False,
) -> torch.Tensor:
    """Load velocity as ``[1, 2, F, H, W]`` in ``[-1, 1]``.

    ``motion_at_hr`` keeps the 480p grid. Otherwise a full-frame array is
    center-sampled back to the low-resolution grid.
    """
    if motion_scale <= 0:
        raise ValueError(f"motion_scale must be > 0, got {motion_scale}")
    array = np.load(path, mmap_mode="r")
    if array.ndim != 4 or array.shape[1] != 2:
        raise ValueError(f"Expected motion [F,2,H,W], got {array.shape}: {path}")
    if array.shape[0] < n_frames:
        if array.shape[0] == 0:
            raise ValueError(f"Empty motion array: {path}")
        array = np.concatenate([array, np.repeat(array[-1:], n_frames - array.shape[0], axis=0)], axis=0)
    elif array.shape[0] > n_frames:
        array = array[:n_frames]
    array = match_depth_resolution(array, lq_height, lq_width, motion_at_hr, name="Motion", scale=scale)
    motion = torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).permute(1, 0, 2, 3).unsqueeze(0)
    return (motion / motion_scale).clamp(-1, 1)


def save_motion_cross_attn(module: nn.Module, output_dir: str | Path) -> Path:
    path = Path(output_dir) / "motion_cross_attn.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(module.state_dict(), path)
    return path


def extend_motion_channels(module: nn.Module, extra: int) -> None:
    """Add ``extra`` zero-initialised input channels to the motion encoder (function unchanged at init)."""
    enc = module.encoder
    old = enc.backbone[0]
    if old.in_channels >= 2 + extra:
        return
    new = nn.Conv3d(2 + extra, old.out_channels, kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, : old.in_channels] = old.weight
        new.bias.copy_(old.bias)
    enc.backbone[0] = new.to(device=old.weight.device, dtype=old.weight.dtype)
    enc.in_channels = 2 + extra


def load_motion_cross_attn(module: nn.Module, path: str | Path, strict: bool = True) -> None:
    from .depth_cross_attn import adapt_state_to_causal

    raw = torch.load(path, map_location="cpu")
    w = raw.get("encoder.backbone.0.weight")
    if w is not None and w.shape[1] > module.encoder.in_channels:
        extend_motion_channels(module, w.shape[1] - 2)
    state = adapt_state_to_causal(module, raw)
    module.load_state_dict(state, strict=strict)
