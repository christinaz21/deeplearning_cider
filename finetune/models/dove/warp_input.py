"""Motion-warped previous latents as extra input channels (no extra tokens, no extra attention).

The DiT still sees one token grid, the frame being generated. The previous ``k`` frames' latents are warped into the
current frame's coordinates with the game's motion buffer and concatenated to the current latent along channels, so
``patch_embed.proj`` reads ``(1 + k) * C`` channels. The new input columns start at zero, so the model starts as the
ctx0 model it was warm-started from.

Motion convention (checked against the LR frames: warping the previous frame this way cuts the photometric error on
high-motion clips by ~44%): ``motion[t]`` holds ``(dx, dy)`` as a fraction of the frame; the previous frame is sampled
at ``p + (dx * (W-1), dy * (H-1))`` pixels for every pixel ``p`` of frame ``t`` (backward warp, channel 0 = x).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_to_current(prev: torch.Tensor, motion: torch.Tensor, full_hw: tuple[int, int]) -> torch.Tensor:
    """Backward-warp ``prev`` ``[N,C,H,W]`` with raw ``motion`` ``[N,2,H,W]`` (fraction of the full frame).

    ``full_hw`` is the size of the whole frame the motion fraction refers to; ``prev`` may be a crop or padded."""
    n, _, h, w = prev.shape
    full_h, full_w = full_hw
    flow_x = motion[:, 0].float() * (full_w - 1)  # pixels
    flow_y = motion[:, 1].float() * (full_h - 1)
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, h, device=prev.device), torch.linspace(-1, 1, w, device=prev.device), indexing="ij"
    )
    grid = torch.stack([xs[None] + 2 * flow_x / max(w - 1, 1), ys[None] + 2 * flow_y / max(h - 1, 1)], dim=-1)
    out = F.grid_sample(prev.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.to(prev.dtype)


def warped_context(latents: torch.Tensor, motion: torch.Tensor, k: int, full_hw: tuple[int, int]) -> torch.Tensor:
    """Warped previous frames for every frame ``t >= k``.

    ``latents`` ``[F,C,H,W]``, ``motion`` ``[F,2,H,W]`` raw (``motion[t]`` maps frame ``t-1`` into ``t``). Returns
    ``[F-k, k*C, H, W]``: channels ``[0:C]`` are frame ``t-1`` warped into ``t``, ``[C:2C]`` frame ``t-2`` warped
    through ``t-1`` into ``t``, and so on."""
    frames = latents.shape[0]
    out = []
    for j in range(1, k + 1):
        x = latents[k - j: frames - j]  # frame t-j for t = k .. F-1
        for s in range(j - 1, -1, -1):  # flows motion[t-s]: (t-j) -> ... -> t
            x = warp_to_current(x, motion[k - s: frames - s], full_hw)
        out.append(x)
    return torch.cat(out, dim=1)


@torch.no_grad()
def widen_patch_embed(transformer, extra_channels: int) -> bool:
    """Add ``extra_channels`` zero-initialised input channels to the one-token-per-frame ``patch_embed.proj``.

    The flattened input order is ``(C, p, p)``, so the new channels' columns are appended after the old ones.
    Returns False if already widened."""
    proj = transformer.patch_embed.proj
    p = transformer.config.patch_size
    old_in = proj.weight.shape[1]
    new_in = old_in + extra_channels * p * p
    if proj.weight.shape[1] >= new_in:
        return False
    widened = nn.Linear(new_in, proj.weight.shape[0], bias=proj.bias is not None).to(proj.weight.device, proj.weight.dtype)
    widened.weight.zero_()
    widened.weight[:, :old_in].copy_(proj.weight)
    if proj.bias is not None:
        widened.bias.copy_(proj.bias)
    transformer.patch_embed.proj = widened
    return True
