"""Single-frame tiny decoder (``TAE1F``) derived from the CogVideoX TAE (TAEHV ``taecvx``).

The stock TAE decoder is temporal: one latent frame goes through two ``TGrow`` stages (1 -> 2 -> 4 frames) and the stream keeps
only the last of the 4 raw frames, so the expensive full-resolution convs run on 4x the frames they need to. In the stream the
latent is decoded alone, so every ``MemBlock`` also sees a zero "past" (half of its first conv's input channels multiply zeros).

TAE1F removes both: ``MemBlock`` -> plain residual block over the current frame (first conv keeps only the ``x`` half of its
weights), ``TGrow(stride=2)`` -> 1x1 conv with the last-frame output channels. Initialised from taecvx weights it is an
approximation of the original last-frame decode (the previous-frame memory is dropped), so it needs fine-tuning, but it costs
roughly 1/4 of the full-resolution compute.

``taehv.py`` comes from github.com/madebyollin/taehv (pass its directory as ``tae_dir``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class Block1F(nn.Module):
    """MemBlock without memory: relu(conv(x) + skip(x))."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        c = lambda i, o: nn.Conv2d(i, o, 3, padding=1)
        self.conv = nn.Sequential(c(n_in, n_out), nn.ReLU(inplace=True), c(n_out, n_out), nn.ReLU(inplace=True), c(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class TAE1F(nn.Module):
    """``forward(z [B,16,h,w])`` -> RGB ``[B,3,8h,8w]`` (not clamped; the stream clamps to [0, 1])."""

    def __init__(self, n_f=(256, 128, 64, 64), latent_channels: int = 16):
        super().__init__()
        c = lambda i, o, **k: nn.Conv2d(i, o, 3, padding=1, **k)
        g = lambda n: nn.Conv2d(n, n, 1, bias=False)  # former TGrow (last-frame slice)
        self.decoder = nn.Sequential(
            Clamp(), c(latent_channels, n_f[0]), nn.ReLU(inplace=True),
            Block1F(n_f[0], n_f[0]), Block1F(n_f[0], n_f[0]), Block1F(n_f[0], n_f[0]), nn.Upsample(scale_factor=2), g(n_f[0]), c(n_f[0], n_f[1], bias=False),
            Block1F(n_f[1], n_f[1]), Block1F(n_f[1], n_f[1]), Block1F(n_f[1], n_f[1]), nn.Upsample(scale_factor=2), g(n_f[1]), c(n_f[1], n_f[2], bias=False),
            Block1F(n_f[2], n_f[2]), Block1F(n_f[2], n_f[2]), Block1F(n_f[2], n_f[2]), nn.Upsample(scale_factor=2), g(n_f[2]), c(n_f[2], n_f[3], bias=False),
            nn.ReLU(inplace=True), c(n_f[3], 3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    @classmethod
    def from_taehv(cls, tae_dir: str | Path, weights: str | Path | None) -> "TAE1F":
        """Convert a (fine-tuned) taecvx state dict (``None`` = the stock taecvx.pth) to the single-frame decoder."""
        sys.path.insert(0, str(tae_dir))
        from taehv import TAEHV, MemBlock, TGrow  # noqa: E402

        tae = TAEHV(str(Path(tae_dir) / "taecvx.pth"))
        if weights is not None:
            tae.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        new = cls()
        assert len(new.decoder) == len(tae.decoder), (len(new.decoder), len(tae.decoder))
        for src, dst in zip(tae.decoder, new.decoder):
            if isinstance(src, MemBlock):
                n_in = src.conv[0].in_channels // 2
                sd = {k: v.clone() for k, v in src.state_dict().items()}
                sd["conv.0.weight"] = sd["conv.0.weight"][:, :n_in].contiguous()  # keep the x half, drop the (zero) past half
                dst.load_state_dict(sd)
            elif isinstance(src, TGrow):
                w = src.conv.weight.detach()  # [stride*C, C, 1, 1]
                dst.weight.data.copy_(w[-dst.weight.shape[0]:])  # last-frame output channels
            elif isinstance(src, (nn.Conv2d,)):
                dst.load_state_dict(src.state_dict())
        return new
