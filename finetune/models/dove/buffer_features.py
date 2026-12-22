"""Derived temporal features from the engine buffers + the LR frames, fed to the motion branch as extra input channels.

depth [B,1,F,H,W] in [0,1] (normalized), motion [B,2,F,H,W] in [-1,1] (current -> previous, fraction of the frame / motion_scale),
lr [B,3,F,H,W] in [-1,1], all on the same (padded) LR grid. Returns [B,3,F,H,W] in [0,1]:
  0  |motion|                                   (how far the pixel moved)
  1  |D_t(p) - D_{t-1}(p + v)|  * 8             (depth reprojection residual: disocclusion / bad motion)
  2  |L_t(p) - L_{t-1}(p + v)|  * 4             (motion-compensated LR residual: where warped history disagrees)
Frame 0 of a clip (or a stream start) has zero residuals. Everything is causal (frame f uses f and f-1 only).
"""
import torch
import torch.nn.functional as F

LR_W, LR_H = 212, 120  # unpadded LR size of the dataset; motion is a fraction of it
NUM_FEATURES = 3
GAIN_D, GAIN_L = 8.0, 4.0


def warp_prev(prev: torch.Tensor, motion: torch.Tensor, motion_scale: float) -> torch.Tensor:
    """prev [B,C,H,W] (frame t-1) sampled at p + v(p); motion [B,2,H,W] normalized (frame t)."""
    _, _, h, w = prev.shape
    dx = motion[:, 0] * motion_scale * LR_W
    dy = motion[:, 1] * motion_scale * LR_H
    yy, xx = torch.meshgrid(torch.arange(h, device=prev.device, dtype=torch.float32), torch.arange(w, device=prev.device, dtype=torch.float32), indexing="ij")
    gx = (xx[None] + dx.float()) / (w - 1) * 2 - 1
    gy = (yy[None] + dy.float()) / (h - 1) * 2 - 1
    return F.grid_sample(prev.float(), torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)


def residuals(depth_t, depth_prev, gray_t, gray_prev, motion_t, motion_scale):
    """Single-frame pair version, all [B,C,H,W]; returns [B,3,H,W]."""
    mag = motion_t.float().norm(dim=1, keepdim=True).clamp(0, 1.5)
    if depth_t is None or depth_prev is None:
        rd = torch.zeros_like(mag)
    else:
        rd = ((depth_t.float() - warp_prev(depth_prev, motion_t, motion_scale)).abs() * GAIN_D).clamp(0, 1)
    if gray_prev is None:
        rl = torch.zeros_like(mag)
    else:
        rl = ((gray_t.float() - warp_prev(gray_prev, motion_t, motion_scale)).abs() * GAIN_L).clamp(0, 1)
    return torch.cat([mag, rd, rl], 1)


def derive_clip(depth, motion, lr, motion_scale: float) -> torch.Tensor:
    gray = lr.float().mean(1, keepdim=True)
    frames = motion.shape[2]
    out = []
    for f in range(frames):
        if f == 0:
            out.append(residuals(None, None, gray[:, :, 0], None, motion[:, :, 0], motion_scale))
        else:
            out.append(residuals(None if depth is None else depth[:, :, f], None if depth is None else depth[:, :, f - 1],
                                 gray[:, :, f], gray[:, :, f - 1], motion[:, :, f], motion_scale))
    return torch.stack(out, 2)
