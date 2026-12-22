"""Trainable attention-gated depth residual for DOVE latents.

Unlike the RGBD VAE path (frozen 4th input channel), this keeps the RGB VAE
unchanged and adds a residual in latent space:

    depth_feat = Conv3d(depth)
    gate       = σ( (Q(rgb) ⊙ K(depth_feat)).sum / √d )   # spatial / temporal
    residual   = fuse_scale * Out(gate ⊙ V(depth_feat))
    latent     = rgb_latent + residual

The gate is conditioned on the RGB latent so the model can learn *where* depth
should matter (edges, occlusions) vs. be ignored (flat / unreliable regions).

``fuse_scale`` starts near zero so training can warm-start from a strong
RGB-only LoRA without immediately shifting the latent distribution.
``to_out`` is zero-initialized for the same reason.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthResidualEncoder(nn.Module):
    """Map normalized depth [B,1,F,H,W] to an attention-gated latent residual."""

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_channels: int = 32,
        fuse_init: float = 0.0,
        attn_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.attn_dim = int(attn_dim) if attn_dim is not None else min(32, hidden_channels)

        self.net = nn.Sequential(
            nn.Conv3d(1, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv3d(hidden_channels, latent_channels, kernel_size=3, padding=1),
        )
        # Pointwise (1x1x1) projections: Q from RGB latent, K/V from depth features.
        self.to_q = nn.Conv3d(latent_channels, self.attn_dim, kernel_size=1)
        self.to_k = nn.Conv3d(latent_channels, self.attn_dim, kernel_size=1)
        self.to_v = nn.Conv3d(latent_channels, latent_channels, kernel_size=1)
        self.to_out = nn.Conv3d(latent_channels, latent_channels, kernel_size=1)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

        # Softplus(raw) keeps the scale non-negative and starts near fuse_init.
        init = max(float(fuse_init), 0.0)
        # softplus(x)=init => x = log(exp(init)-1); for init~0 use a small neg.
        if init <= 0:
            raw_init = -4.0
        else:
            raw_init = float(torch.log(torch.expm1(torch.tensor(init))))
        self.fuse_raw = nn.Parameter(torch.tensor(raw_init))

    @property
    def fuse_scale(self) -> torch.Tensor:
        return F.softplus(self.fuse_raw)

    def forward(
        self,
        depth: torch.Tensor,
        rgb_latent: torch.Tensor | tuple[int, int, int, int, int],
    ) -> torch.Tensor:
        """Return residual matching the RGB latent.

        ``rgb_latent`` should be the encoded LQ latent ``[B,C,F,H,W]`` so the
        gate can attend to it. A bare ``latent_shape`` tuple is still accepted
        for older call sites / checkpoints without attention (gate=1).
        """
        if depth.ndim != 5 or depth.shape[1] != 1:
            raise ValueError(f"Expected depth [B,1,F,H,W], got {tuple(depth.shape)}")

        if isinstance(rgb_latent, tuple):
            _, channels, frames, height, width = rgb_latent
            query = None
        else:
            if rgb_latent.ndim != 5:
                raise ValueError(f"Expected rgb_latent [B,C,F,H,W], got {tuple(rgb_latent.shape)}")
            _, channels, frames, height, width = rgb_latent.shape
            query = rgb_latent

        if channels != self.latent_channels:
            raise ValueError(
                f"Latent channels {channels} != encoder channels {self.latent_channels}"
            )

        depth = depth.to(dtype=self.net[0].weight.dtype)
        depth = F.interpolate(depth, size=(frames, height, width), mode="trilinear", align_corners=False)
        depth_feat = self.net(depth)

        if query is None:
            # Legacy shape-only call: dense residual (no spatial gate).
            residual = depth_feat
        else:
            query = query.to(dtype=depth_feat.dtype)
            q = self.to_q(query)
            k = self.to_k(depth_feat)
            v = self.to_v(depth_feat)
            # Per-location affinity in [0, 1]: high where RGB wants depth.
            scale = 1.0 / math.sqrt(float(self.attn_dim))
            gate = torch.sigmoid((q * k).sum(dim=1, keepdim=True) * scale)
            residual = self.to_out(gate * v)

        return residual * self.fuse_scale.to(dtype=residual.dtype)


def normalize_depth(depth: torch.Tensor, depth_scale: float) -> torch.Tensor:
    if depth_scale <= 0:
        raise ValueError(f"depth_scale must be > 0, got {depth_scale}")
    return (depth / depth_scale).clamp(0, 1)


def save_depth_residual(module: nn.Module, output_dir: str | Path) -> Path:
    path = Path(output_dir) / "depth_residual.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(module.state_dict(), path)
    return path


def load_depth_residual(module: nn.Module, path: str | Path, strict: bool = True) -> None:
    """Load weights; older dense-only checkpoints omit attention keys."""
    state = torch.load(path, map_location="cpu")
    missing, unexpected = module.load_state_dict(state, strict=False)
    attn_prefixes = ("to_q.", "to_k.", "to_v.", "to_out.")
    only_attn_missing = missing and all(k.startswith(attn_prefixes) for k in missing)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading depth residual from {path}: {unexpected}")
    if missing and not only_attn_missing and strict:
        raise RuntimeError(f"Missing keys loading depth residual from {path}: {missing}")
    if only_attn_missing:
        # Fresh attention heads stay at init (to_out zeros); net + fuse_scale reuse.
        pass
