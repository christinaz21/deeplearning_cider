"""Chunk-by-chunk CogVideoX VAE encode/decode that keeps the causal-conv state.

Diffusers' ``encode``/``decode`` loop over temporal chunks (8 pixel frames /
2 latent frames) carrying a ``conv_cache``, and, for big frames, over spatial
tiles with one cache per tile. This class runs the same loops one chunk at a
time so a stream can be encoded/decoded as frames arrive.

``commit=False`` computes a chunk without advancing the state, which is how a
partially filled temporal token is previewed and later recomputed.
"""

from __future__ import annotations

import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution


class StreamingVAE:
    def __init__(self, vae) -> None:
        self.vae = vae
        self.enc_cache: dict = {}
        self.dec_cache: dict = {}

    def reset(self) -> None:
        self.enc_cache, self.dec_cache = {}, {}

    # ------------------------------------------------------------------ tiles
    def _run(self, x, cache, tile_h, tile_w, step_h, step_w, fn, commit):
        """Apply ``fn(tile, conv_cache) -> (out, new_cache)`` over overlapping tiles."""
        height, width = x.shape[-2:]
        rows, new_cache = [], {}
        for i in range(0, height, step_h):
            row = []
            for j in range(0, width, step_w):
                out, state = fn(x[..., i:i + tile_h, j:j + tile_w], cache.get((i, j)))
                new_cache[(i, j)] = state
                row.append(out)
            rows.append(row)
        if commit:
            cache.clear()
            cache.update(new_cache)
        return rows

    def _blend(self, rows, blend_h, blend_w, limit_h, limit_w):
        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.vae.blend_v(rows[i - 1][j], tile, blend_h)
                if j > 0:
                    tile = self.vae.blend_h(row[j - 1], tile, blend_w)
                result_row.append(tile[:, :, :, :limit_h, :limit_w])
            result_rows.append(torch.cat(result_row, dim=4))
        return torch.cat(result_rows, dim=3)

    # ----------------------------------------------------------------- encode
    def encode(self, x: torch.Tensor, commit: bool = True) -> torch.Tensor:
        """``x`` is ``[B,3,f,H,W]`` with f = 1 (first token) or 8. Returns moments."""
        vae = self.vae

        def fn(tile, state):
            out, state = vae.encoder(tile, conv_cache=state)
            if vae.quant_conv is not None:
                out = vae.quant_conv(out)
            return out, state

        height, width = x.shape[-2:]
        if not (vae.use_tiling and (width > vae.tile_sample_min_width or height > vae.tile_sample_min_height)):
            return self._run(x, self.enc_cache, height, width, height, width, fn, commit)[0][0]
        step_h = int(vae.tile_sample_min_height * (1 - vae.tile_overlap_factor_height))
        step_w = int(vae.tile_sample_min_width * (1 - vae.tile_overlap_factor_width))
        blend_h = int(vae.tile_latent_min_height * vae.tile_overlap_factor_height)
        blend_w = int(vae.tile_latent_min_width * vae.tile_overlap_factor_width)
        rows = self._run(
            x, self.enc_cache, vae.tile_sample_min_height, vae.tile_sample_min_width, step_h, step_w, fn, commit
        )
        return self._blend(
            rows, blend_h, blend_w, vae.tile_latent_min_height - blend_h, vae.tile_latent_min_width - blend_w
        )

    def encode_latent(self, x: torch.Tensor, commit: bool = True, sample: bool = True) -> torch.Tensor:
        dist = DiagonalGaussianDistribution(self.encode(x, commit))
        latent = dist.sample() if sample else dist.mode()
        return latent * self.vae.config.scaling_factor

    # ----------------------------------------------------------------- decode
    def decode(self, z: torch.Tensor, commit: bool = True) -> torch.Tensor:
        """``z`` is ``[B,C,f,h,w]`` (already divided by the scaling factor), f = 1 or 2."""
        vae = self.vae

        def fn(tile, state):
            if vae.post_quant_conv is not None:
                tile = vae.post_quant_conv(tile)
            return vae.decoder(tile, conv_cache=state)

        height, width = z.shape[-2:]
        if not (vae.use_tiling and (width > vae.tile_latent_min_width or height > vae.tile_latent_min_height)):
            return self._run(z, self.dec_cache, height, width, height, width, fn, commit)[0][0]
        step_h = int(vae.tile_latent_min_height * (1 - vae.tile_overlap_factor_height))
        step_w = int(vae.tile_latent_min_width * (1 - vae.tile_overlap_factor_width))
        blend_h = int(vae.tile_sample_min_height * vae.tile_overlap_factor_height)
        blend_w = int(vae.tile_sample_min_width * vae.tile_overlap_factor_width)
        rows = self._run(
            z, self.dec_cache, vae.tile_latent_min_height, vae.tile_latent_min_width, step_h, step_w, fn, commit
        )
        return self._blend(
            rows, blend_h, blend_w, vae.tile_sample_min_height - blend_h, vae.tile_sample_min_width - blend_w
        )
