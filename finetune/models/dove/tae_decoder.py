"""Single-latent-frame decoder built on the CogVideoX tiny VAE (TAEHV ``taecvx``), replacing the stock VAE decode in the per-frame stream.

``taehv.py`` comes from github.com/madebyollin/taehv (not vendored; pass its directory as ``tae_dir``, the same dir used by
``finetune/train_tae_decoder.py``). ``weights`` is a state dict saved by that script (or None for the stock ``taecvx.pth``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


class TAEFrameDecoder:
    def __init__(self, tae_dir: str | Path, weights: str | Path | None, device, dtype=torch.bfloat16, compile: bool = False):
        self.single = False
        if weights is not None:  # a TAE1F state dict (finetune/models/dove/tae1f.py): MemBlock first convs take n_in, not 2*n_in, channels
            sd = torch.load(weights, map_location="cpu", weights_only=True)
            if sd["decoder.4.conv.0.weight"].shape[1] == sd["decoder.4.conv.0.weight"].shape[0]:
                from .tae1f import TAE1F

                m = TAE1F()
                m.load_state_dict(sd)
                self.tae1f = m.to(device, dtype).eval().requires_grad_(False)
                if compile:
                    self.tae1f = torch.compile(self.tae1f, dynamic=False)
                self.single, self.dtype = True, dtype
                return
        sys.path.insert(0, str(tae_dir))
        from taehv import TAEHV, apply_model_with_memblocks  # noqa: E402

        tae = TAEHV(str(Path(tae_dir) / "taecvx.pth"))
        if weights is not None:
            tae.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.tae = tae.to(device, dtype).eval().requires_grad_(False)
        self.dtype, self._apply = dtype, apply_model_with_memblocks
        # `compile` is accepted but ignored: taehv's block loop iterates the decoder's layers and checks their types
        # (MemBlock/TGrow), which a torch.compile wrapper breaks. The TAE is ~0.1 s/frame uncompiled anyway.

    @torch.inference_mode()
    def __call__(self, x0: torch.Tensor, scaling_factor: float) -> torch.Tensor:
        """``x0`` [B,1,16,h,w] DiT output latent -> [B,3,1,H,W] in [0,1] (the stock path keeps the last of the 4 raw frames)."""
        z = (x0 / scaling_factor).to(self.dtype)
        if self.single:  # [B,1,16,h,w] -> [B,3,1,H,W]
            return self.tae1f(z[:, 0]).clamp(0, 1)[:, :, None]
        out = self._apply(self.tae.decoder, z, True, False)[:, self.tae.frames_to_trim:]  # [B,1,3,H,W]
        return out.clamp(0, 1).permute(0, 2, 1, 3, 4)
