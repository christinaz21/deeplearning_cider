"""Light per-frame projection from low-res RGB to the DOVE VAE latent grid.

Distills ``VAE.encode(bilinear_xS(lr)) * scaling_factor`` (T=1) into a small
fully-convolutional net. The VAE downsamples by 8 and the bilinear upscale is
xS=8, so the latent grid equals the LR grid and the net never changes resolution.
Frames are independent: callers fold time into the batch.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LR_LATENT_PROJ_FILE = "lr_latent_proj.pt"


class _ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class LRLatentProjection(nn.Module):
    """LR RGB ``[B,3,H,W]`` in [-1,1] -> scaled VAE latent ``[B,out_channels,H,W]``."""

    def __init__(
        self, channels: int = 128, dilations: tuple[int, ...] = (1, 2, 4, 1), in_channels: int = 3,
        out_channels: int = 16, resample: str = "none",
    ) -> None:
        super().__init__()
        # resample: "none" = latent grid == LR grid (x8); "down2" = LR is 2x the latent grid (x4: pixel-unshuffle first);
        #           "up2" = latent grid is 2x the LR grid (x16: head makes 4x channels, pixel-shuffle last)
        if resample not in ("none", "down2", "up2"):
            raise ValueError(resample)
        self.config = {
            "channels": channels, "dilations": tuple(dilations), "in_channels": in_channels,
            "out_channels": out_channels, "resample": resample,
        }
        self.resample, self.out_channels = resample, out_channels
        self.stem = nn.Conv2d(in_channels * (4 if resample == "down2" else 1), channels, 3, padding=1)
        self.blocks = nn.Sequential(*[_ResBlock(channels, d) for d in dilations])
        self.head_norm = nn.GroupNorm(32, channels)
        self.head = nn.Conv2d(channels, out_channels * (4 if resample == "up2" else 1), 3, padding=1)
        self.act = nn.SiLU()
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.resample == "down2":
            x = F.pixel_unshuffle(x, 2)
        y = self.head(self.act(self.head_norm(self.blocks(self.stem(x)))))
        return F.pixel_shuffle(y, 2) if self.resample == "up2" else y

    def out_hw(self, h: int, w: int) -> tuple[int, int]:
        """Latent grid size for an LR frame of h x w."""
        return {"none": (h, w), "down2": (h // 2, w // 2), "up2": (h * 2, w * 2)}[self.resample]

    def load_init(self, state: dict[str, torch.Tensor]) -> list[str]:
        """Warm start from a resample="none" projection (x8): shared body copied; the stem/head are adapted so the initial output is the
        x8 net applied to the 2x2-averaged input (down2) or nearest-upsampled (up2). Returns the keys that were not copied as-is."""
        own, adapted = self.state_dict(), []
        for k, v in state.items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                own[k] = v.clone()
            elif k == "stem.weight" and self.resample == "down2":   # [C,3,3,3] -> [C,12,3,3]; channel order of pixel_unshuffle is (c, i, j)
                own[k] = v.repeat_interleave(4, dim=1) / 4; adapted.append(k)
            elif k in ("head.weight", "head.bias") and self.resample == "up2":   # replicate every output channel over the 4 sub-positions
                own[k] = v.repeat_interleave(4, dim=0); adapted.append(k)
        self.load_state_dict(own)
        return adapted

    @property
    def receptive_radius(self) -> int:
        # stem + head + per block (dilated conv + plain conv)
        return 2 + sum(d + 1 for d in self.config["dilations"])


def save_lr_latent_proj(model: LRLatentProjection, path: str | Path) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_lr_latent_proj(path: str | Path, device: str | torch.device = "cpu") -> LRLatentProjection:
    blob = torch.load(path, map_location="cpu")
    model = LRLatentProjection(**blob["config"])
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval()
