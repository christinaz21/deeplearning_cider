"""Shared RGBD VAE input helpers for depth-conditioned DOVE."""

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLCogVideoX


def match_depth_resolution(
    array: np.ndarray,
    lowres_height: int,
    lowres_width: int,
    depth_at_hr: bool,
    name: str = "Depth",
    scale: int = 4,
) -> np.ndarray:
    """Keep a full-frame depth array at LR, or at the HR grid when requested.

    ``lowres_height`` and ``lowres_width`` are the validation video before the
    bilinear upsample. Legacy HR arrays are center-sampled back to that grid
    unless ``depth_at_hr`` is set. ``scale`` is 4 for 120p and 8 for 60p.
    """
    if scale < 2 or scale % 2:
        raise ValueError(f"scale must be an even integer >= 2, got {scale}")
    hr_shape = (lowres_height * scale, lowres_width * scale)
    lr_shape = (lowres_height, lowres_width)
    spatial = tuple(array.shape[-2:])
    if depth_at_hr:
        if spatial != hr_shape:
            raise ValueError(f"High-resolution {name.lower()} must be {hr_shape}, got {spatial}")
        return array
    if spatial == hr_shape:
        offset = scale // 2
        array = array[:, :, offset::scale, offset::scale]
        spatial = tuple(array.shape[-2:])
    if spatial != lr_shape:
        raise ValueError(f"{name} resolution {spatial} does not match validation LR {lr_shape}")
    return array


def add_depth_input_channel(vae: AutoencoderKLCogVideoX) -> None:
    """Expand the frozen CogVideoX VAE encoder from RGB to RGBD."""
    conv = vae.encoder.conv_in
    kernel = conv.conv if hasattr(conv, "conv") else conv
    if kernel.in_channels == 4:
        return
    if kernel.in_channels != 3 or not isinstance(kernel, torch.nn.Conv3d):
        raise ValueError(f"Expected a 3-channel Conv3d VAE input, got {conv!r}")
    if hasattr(conv, "conv"):
        rgbd_conv = type(conv)(
            in_channels=4, out_channels=kernel.out_channels, kernel_size=kernel.kernel_size,
            stride=kernel.stride[0], dilation=kernel.dilation[0], pad_mode=conv.pad_mode,
        ).to(device=kernel.weight.device, dtype=kernel.weight.dtype)
        rgbd_kernel = rgbd_conv.conv
    else:
        rgbd_conv = torch.nn.Conv3d(
            4, kernel.out_channels, kernel.kernel_size, kernel.stride, kernel.padding,
            kernel.dilation, kernel.groups, kernel.bias is not None, kernel.padding_mode,
        ).to(device=kernel.weight.device, dtype=kernel.weight.dtype)
        rgbd_kernel = rgbd_conv
    with torch.no_grad():
        rgbd_kernel.weight[:, :3].copy_(kernel.weight)
        rgbd_kernel.weight[:, 3:4].copy_(kernel.weight.mean(dim=1, keepdim=True))
        if kernel.bias is not None:
            rgbd_kernel.bias.copy_(kernel.bias)
    vae.encoder.conv_in = rgbd_conv
    vae.config.in_channels = 4


def append_depth(rgb: torch.Tensor, depth: torch.Tensor | None) -> torch.Tensor:
    """Append [0,1] depth as a fourth channel matching RGB's [-1,1] range."""
    if depth is None:
        depth = torch.zeros_like(rgb[:, :1])
    else:
        depth = depth.to(device=rgb.device, dtype=rgb.dtype)
        depth = F.interpolate(depth, size=rgb.shape[2:], mode="trilinear", align_corners=False)
        depth = depth * 2.0 - 1.0
    return torch.cat([rgb, depth], dim=1)
