#!/usr/bin/env python3
"""Copy a depth+velocity checkpoint and raise both residual scales.

The trained ×8 checkpoint left every layer at the starting scale of 0.01.
softplus is nearly flat there, so the multiplier never moved. This writes a
new checkpoint whose LoRA and branch weights are unchanged and whose scale
parameters start at a larger alpha. Stage 2 can then be continued from it.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch


WEIGHT_FILES = (
    "pytorch_lora_weights.safetensors",
    "depth_cross_attn.pt",
    "motion_cross_attn.pt",
)


def raw_for_alpha(alpha: float) -> float:
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    return float(torch.log(torch.expm1(torch.tensor(alpha))))


def raise_scales(state: dict, alpha: float) -> None:
    raw = raw_for_alpha(alpha)
    found = False
    for key in ("scale_raw", "global_scale_raw"):
        value = state.get(key)
        if not torch.is_tensor(value):
            continue
        state[key] = torch.full_like(value, raw)
        found = True
    if not found:
        raise KeyError("checkpoint has no scale_raw parameter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)

    for name in WEIGHT_FILES:
        source = args.checkpoint / name
        if not source.is_file():
            raise FileNotFoundError(source)
        if name.endswith(".pt"):
            state = torch.load(source, map_location="cpu", weights_only=False)
            raise_scales(state, args.alpha)
            torch.save(state, args.output / name)
        else:
            shutil.copy2(source, args.output / name)
    print(f"Wrote {args.output} with depth and velocity alpha={args.alpha}")


if __name__ == "__main__":
    main()
