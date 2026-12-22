"""Learned compression of the previous ``N`` frames into ONE memory frame that the DiT reads as an ordinary context frame.

The DiT sees a 2-frame window ``[memory, current]`` (the same explicit-context path as ctx1, one extra token grid of attention),
so the cost does not grow with ``N``. The memory frame lives in LR-latent space (same shape as a frame latent), no pooling:

    memory = latent[t-1] + gain * net(cat[current, latent[t-1], warped(latent[t-1]), ..., warped(latent[t-N])])

``net`` ends in a zero-initialised conv, so at initialisation the memory frame IS the previous frame (= explicit ctx1, which the
base model already handles) and training only has to learn what older frames add. The previous frames are warped into the
current frame with the motion buffer so the convolutions see them aligned. ``use`` < ``N`` hides the older frames (control /
masked eval): the compressor then only sees frame t-1.

Lives on the transformer as ``transformer.mem_compress`` so it is trained and saved with ``patch_io.pt``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .warp_input import warped_context


class _Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1)
        self.b = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.silu(self.a(F.silu(x))))


class MemCompressor(nn.Module):
    def __init__(self, channels: int, frames: int, width: int = 128, blocks: int = 4, gain: float = 5.0):
        super().__init__()
        self.channels, self.frames, self.gain = channels, frames, gain
        self.inp = nn.Conv2d(channels * (2 + frames), width, 3, padding=1)
        self.body = nn.Sequential(*[_Res(width) for _ in range(blocks)])
        self.out = nn.Conv2d(width, channels, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, current, prev, warped, use: int | None = None):
        """``current``, ``prev`` ``[T,C,h,w]``; ``warped`` ``[T,N*C,h,w]`` (frame t-1 first). Returns the memory frame."""
        if use is not None and use < self.frames:
            warped = torch.cat([warped[:, : use * self.channels], torch.zeros_like(warped[:, use * self.channels:])], 1)
        x = torch.cat([current, prev, warped], 1).to(self.inp.weight.dtype)
        return prev.float() + self.gain * self.out(self.body(F.silu(self.inp(x)))).float()


def build_mem_compress(transformer, frames: int) -> MemCompressor:
    module = MemCompressor(transformer.config.in_channels, frames)
    ref = transformer.patch_embed.proj.weight
    module.to(ref.device)  # parameters stay fp32; the trainer casts trainables to fp32 anyway
    transformer.mem_compress = module
    return module


def memory_frames(compressor: MemCompressor, latents: torch.Tensor, motion: torch.Tensor, full_hw, use: int | None = None):
    """Memory frame for every frame ``t >= N`` of ``latents`` ``[F,C,h,w]`` (``motion`` ``[F,2,h,w]`` raw fraction).
    Returns ``(memory [F-N,C,h,w], current [F-N,C,h,w])``."""
    n = compressor.frames
    frames = latents.shape[0]
    warped = warped_context(latents.float(), motion.float(), n, full_hw)  # [F-n, n*C, h, w]
    current = latents[n:].float()
    prev = latents[n - 1: frames - 1].float()
    return compressor(current, prev, warped, use), current
