"""Full fine-tuning helpers: warm start from a LoRA checkpoint by merging it into the base weights, and a plain
``transformer_sft.pt`` checkpoint (bf16 state dict) that the sliding-window eval loads instead of a LoRA."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

SFT_FILE = "transformer_sft.pt"


@torch.no_grad()
def merge_lora_into_transformer(transformer: torch.nn.Module, lora_dir, scale: float = 1.0) -> int:
    """W += scale * B @ A for every LoRA pair in ``lora_dir/pytorch_lora_weights.safetensors`` (alpha == rank, as the
    S2 wrapper trains it, so scale 1). Done in fp32 and written back in the parameter's dtype."""
    state = load_file(str(Path(lora_dir) / "pytorch_lora_weights.safetensors"))
    modules = dict(transformer.named_modules())
    merged = 0
    for key, a in state.items():
        if ".lora_A." not in key:
            continue
        b = state[key.replace(".lora_A.", ".lora_B.")]
        path = key.split(".lora_A.")[0]
        if path.startswith("transformer."):
            path = path[len("transformer."):]
        module = modules.get(path)
        if module is None or not hasattr(module, "weight"):
            raise KeyError(f"LoRA target {path} not found in the transformer")
        delta = scale * (b.float().to(module.weight.device) @ a.float().to(module.weight.device))
        if delta.shape != module.weight.shape:
            raise ValueError(f"LoRA delta {tuple(delta.shape)} != weight {tuple(module.weight.shape)} for {path}")
        module.weight.copy_((module.weight.float() + delta).to(module.weight.dtype))
        merged += 1
    if merged == 0:
        raise ValueError(f"No LoRA pairs found in {lora_dir}")
    return merged


def sft_state_dict(transformer: torch.nn.Module) -> dict:
    return {k: v.detach().to(torch.bfloat16).cpu() for k, v in transformer.state_dict().items()}


def load_sft(transformer: torch.nn.Module, directory) -> bool:
    path = Path(directory) / SFT_FILE
    if not path.is_file():
        return False
    sd = {k: v for k, v in torch.load(path, map_location="cpu").items() if not k.startswith("pix_decoder.")}  # pixel-FT adds the decoder
    result = transformer.load_state_dict(sd, strict=False)
    if result.unexpected_keys or result.missing_keys:
        raise ValueError(f"{path}: missing {result.missing_keys[:3]} unexpected {result.unexpected_keys[:3]}")
    return True
