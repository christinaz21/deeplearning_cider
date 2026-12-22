"""CogVideoX 1.5 packs ``patch_size_t=2`` consecutive latent frames into one DiT token.

``convert_to_patch_size_t_1`` turns that into one token per latent frame. Only the two layers that
see the packing change shape; the 42 transformer blocks are untouched:

* ``patch_embed.proj``: ``Linear(C*pt*p*p, dim)``, input order ``(C, pt, p, p)``. The new
  ``Linear(C*p*p, dim)`` sums the weights over ``pt``, so a frame embeds exactly like the old token
  built from that frame repeated ``pt`` times.
* ``proj_out``: ``Linear(dim, out*pt*p*p)``, output order ``(out, pt, p, p)``. The new layer averages
  the ``pt`` slots.

Both stay trainable and are saved next to the LoRA as ``patch_io.pt``.
"""

from pathlib import Path

import torch
import torch.nn as nn

PATCH_IO_FILE = "patch_io.pt"


@torch.no_grad()
def convert_to_patch_size_t_1(transformer) -> bool:
    """Convert in place. Returns False if the model already has ``patch_size_t == 1``."""
    pt = transformer.config.patch_size_t
    if pt == 1:
        return False
    if pt is None:
        raise ValueError("Expected a CogVideoX 1.5 transformer (patch_size_t=2), got patch_size_t=None.")
    p, channels, out_channels = transformer.config.patch_size, transformer.config.in_channels, transformer.config.out_channels

    old = transformer.patch_embed.proj
    dim = old.weight.shape[0]
    proj = nn.Linear(channels * p * p, dim, bias=old.bias is not None).to(old.weight.device, old.weight.dtype)
    proj.weight.copy_(old.weight.view(dim, channels, pt, p * p).sum(dim=2).reshape(dim, channels * p * p))
    if old.bias is not None:
        proj.bias.copy_(old.bias)
    transformer.patch_embed.proj = proj
    transformer.patch_embed.patch_size_t = 1

    old = transformer.proj_out
    proj_out = nn.Linear(dim, out_channels * p * p, bias=old.bias is not None).to(old.weight.device, old.weight.dtype)
    proj_out.weight.copy_(old.weight.view(out_channels, pt, p * p, dim).mean(dim=1).reshape(out_channels * p * p, dim))
    if old.bias is not None:
        proj_out.bias.copy_(old.bias.view(out_channels, pt, p * p).mean(dim=1).reshape(-1))
    transformer.proj_out = proj_out

    transformer.register_to_config(patch_size_t=1)
    return True


def patch_io_modules(transformer) -> dict[str, nn.Module]:
    modules = {"patch_embed.proj": transformer.patch_embed.proj, "proj_out": transformer.proj_out}
    if getattr(transformer, "mem_compress", None) is not None:  # --mem_compress_frames: trained and saved with the patch IO
        modules["mem_compress"] = transformer.mem_compress
    return modules


def patch_io_state_dict(transformer) -> dict[str, torch.Tensor]:
    return {
        f"{name}.{key}": value.detach().cpu()
        for name, module in patch_io_modules(transformer).items()
        for key, value in module.state_dict().items()
    }


def load_patch_io(transformer, path) -> None:
    path = Path(path)
    if path.is_dir():
        path = path / PATCH_IO_FILE
    state = torch.load(path, map_location="cpu")
    for name, module in patch_io_modules(transformer).items():
        sub = {k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + ".")}
        if not sub and name == "mem_compress":
            continue  # checkpoint from before the memory compressor existed: keep its (identity) initialisation
        target = module.state_dict()
        loaded = {}
        for key, value in sub.items():
            value = value.to(target[key].dtype)
            if value.ndim == 2 and value.shape[0] == target[key].shape[0] and value.shape[1] < target[key].shape[1]:
                # Checkpoint from before extra input channels (--warp_frames) were appended: keep the new columns as is.
                full = target[key].clone()
                full[:, : value.shape[1]] = value
                value = full
            loaded[key] = value
        module.load_state_dict(loaded)


def set_patch_io_trainable(transformer, trainable: bool = True) -> None:
    for module in patch_io_modules(transformer).values():
        module.requires_grad_(trainable)
