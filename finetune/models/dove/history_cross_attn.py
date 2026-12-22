"""History cross-attention: the past low-res frames as a compact side input to the DiT.

The DiT sees one token grid (the frame being generated). The previous ``history_frames`` low-res
frames reach it through an extra cross-attention branch in every block, next to depth and motion:

* Each past frame's VAE latent (the latent the DiT would otherwise get as a context token grid) goes
  through a small conv encoder to one token per ``patch_size`` x ``patch_size`` patch, optionally
  average-pooled ``pool`` x ``pool`` for fewer keys.
* One shared K/V projection (layer independent, as in the depth branch) turns them into keys and
  values once per pass. Per layer the keys get the layer's own ``norm_k`` and RoPE, so a query sees
  history at the same relative position it would have as a context token: the current frame sits at
  temporal position ``history_frames`` and history slot ``j`` (oldest first) at position ``j``.
* A null key/value keeps the softmax defined when no history exists (stream start), and a mask hides
  slots that are missing.
* The output is projected and added to the attention output, scaled per layer by a learned gain.

Checkpoints store the hyperparameters next to the weights (``history_cross_attn.pt``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb, get_1d_rotary_pos_embed

HISTORY_FILE = "history_cross_attn.pt"


def _axis_dims(head_dim: int) -> tuple[int, int, int]:
    """Same split as ``get_3d_rotary_pos_embed``: time, height, width."""
    return head_dim // 4, head_dim // 8 * 3, head_dim // 8 * 3


def _cell_centers(grid: int, pool: int, device: torch.device) -> torch.Tensor:
    """Position (in patch units) of each ``pool``-wide cell of a ``grid``-wide axis, partial last cell included."""
    cells = -(-grid // pool)
    start = torch.arange(cells, device=device, dtype=torch.float32) * pool
    width = torch.clamp(grid - start, max=pool)
    return start + (width - 1) / 2


def rotary_for_positions(
    head_dim: int, times: torch.Tensor, ys: torch.Tensor, xs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE cos/sin ``[T*H*W, head_dim]`` (time major, width fastest) for arbitrary, possibly fractional, positions."""
    dim_t, dim_h, dim_w = _axis_dims(head_dim)
    t_cos, t_sin = get_1d_rotary_pos_embed(dim_t, times, use_real=True)
    h_cos, h_sin = get_1d_rotary_pos_embed(dim_h, ys, use_real=True)
    w_cos, w_sin = get_1d_rotary_pos_embed(dim_w, xs, use_real=True)
    frames, height, width = len(times), len(ys), len(xs)

    def combine(t, h, w):
        t = t[:, None, None, :].expand(-1, height, width, -1)
        h = h[None, :, None, :].expand(frames, -1, width, -1)
        w = w[None, None, :, :].expand(frames, height, -1, -1)
        return torch.cat([t, h, w], dim=-1).reshape(frames * height * width, -1)

    return combine(t_cos, h_cos, w_cos), combine(t_sin, h_sin, w_sin)


def current_frame_rotary(
    head_dim: int, grid_h: int, grid_w: int, time: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``image_rotary_emb`` for a one-frame token grid placed at temporal position ``time``."""
    return rotary_for_positions(
        head_dim,
        torch.tensor([float(time)], device=device),
        torch.arange(grid_h, device=device, dtype=torch.float32),
        torch.arange(grid_w, device=device, dtype=torch.float32),
    )


class HistoryCrossAttnConditioner(nn.Module):
    def __init__(
        self,
        inner_dim: int,
        num_layers: int,
        head_dim: int = 64,
        in_channels: int = 16,
        hidden_channels: int = 64,
        history_frames: int = 8,
        pool: int = 2,
        patch_size: int = 2,
        scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        if inner_dim % head_dim:
            raise ValueError(f"inner_dim {inner_dim} is not a multiple of head_dim {head_dim}")
        if pool < 1 or history_frames < 1:
            raise ValueError(f"pool and history_frames must be >= 1, got {pool}, {history_frames}")
        self.config = dict(
            inner_dim=int(inner_dim), num_layers=int(num_layers), head_dim=int(head_dim), in_channels=int(in_channels),
            hidden_channels=int(hidden_channels), history_frames=int(history_frames), pool=int(pool),
            patch_size=int(patch_size), scale_init=float(scale_init),
        )
        self.inner_dim, self.num_layers, self.head_dim = int(inner_dim), int(num_layers), int(head_dim)
        self.heads = self.inner_dim // self.head_dim
        self.history_frames, self.pool, self.patch_size = int(history_frames), int(pool), int(patch_size)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=self.patch_size, padding=1),
            nn.SiLU(),
        )
        self.proj = nn.Linear(hidden_channels, inner_dim)
        self.norm = nn.LayerNorm(inner_dim)
        self.to_k = nn.Linear(inner_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(inner_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, inner_dim, bias=True)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        nn.init.xavier_uniform_(self.to_out.weight, gain=0.1)
        nn.init.zeros_(self.to_out.bias)
        self.null_k = nn.Parameter(torch.zeros(inner_dim))
        self.null_v = nn.Parameter(torch.zeros(inner_dim))
        init = max(float(scale_init), 1e-4)
        self.scale_raw = nn.Parameter(torch.full((self.num_layers,), float(torch.log(torch.expm1(torch.tensor(init))))))

    def layer_scale(self, layer_idx: int) -> torch.Tensor:
        return F.softplus(self.scale_raw[layer_idx])

    def encode_frames(self, frame_latents: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
        """``[N,C,h,w]`` latents -> tokens ``[N, ph*pw, D]``, the patch grid ``(gh, gw)`` and the pooled grid."""
        x = self.encoder(frame_latents.to(self.proj.weight.dtype))
        grid = (x.shape[-2], x.shape[-1])
        if self.pool > 1:
            x = F.avg_pool2d(x, self.pool, stride=self.pool, ceil_mode=True, count_include_pad=False)
        pooled = (x.shape[-2], x.shape[-1])
        tokens = self.norm(self.proj(x.flatten(2).transpose(1, 2)))
        return tokens, grid, pooled

    def attention_kwargs(
        self, frame_latents: torch.Tensor, index: torch.Tensor, dtype: torch.dtype | None = None,
        patch_embed: nn.Module | None = None,
    ) -> dict[str, Any]:
        """Keys/values for a batch of samples.

        ``frame_latents`` is ``[N,C,h,w]`` (every distinct past frame once) and ``index`` is ``[B,S]``:
        for each sample, which of those frames sit in history slots ``0..S-1`` (oldest first), or ``-1``
        for a missing slot. ``S`` must equal ``history_frames``.
        """
        batch, slots = index.shape
        if slots != self.history_frames:
            raise ValueError(f"Expected {self.history_frames} history slots, got {slots}")
        tokens, grid, pooled = self.encode_frames(frame_latents)
        per_frame = tokens.shape[1]
        valid = index >= 0
        safe = index.clamp(min=0)

        def gather(projected: torch.Tensor) -> torch.Tensor:
            out = projected[safe].reshape(batch, slots * per_frame, self.heads, self.head_dim)
            return out.transpose(1, 2).contiguous()

        k, v = gather(self.to_k(tokens)), gather(self.to_v(tokens))
        mask = valid[:, :, None].expand(batch, slots, per_frame).reshape(batch, slots * per_frame)
        device = tokens.device
        ys = _cell_centers(grid[0], self.pool, device)
        xs = _cell_centers(grid[1], self.pool, device)
        rope = rotary_for_positions(self.head_dim, torch.arange(slots, device=device, dtype=torch.float32), ys, xs)
        packed: dict[str, Any] = {"history_k": k, "history_v": v, "history_mask": mask, "history_rope": rope}
        if dtype is not None:
            packed["history_k"], packed["history_v"] = k.to(dtype), v.to(dtype)
        return packed

    def history_attend(
        self,
        layer_idx: int,
        query_video: torch.Tensor,
        attn: Any,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        rope: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """``query_video`` ``[B,heads,Nq,head_dim]`` (already normed and RoPE'd) -> ``[B,Nq,D]``."""
        batch, heads, count, head_dim = query_video.shape
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        k = apply_rotary_emb(k, rope)
        null_k = self.null_k.to(k.dtype).view(1, heads, 1, head_dim).expand(batch, -1, -1, -1)
        null_v = self.null_v.to(v.dtype).view(1, heads, 1, head_dim).expand(batch, -1, -1, -1)
        k = torch.cat([k, null_k], dim=2)
        v = torch.cat([v, null_v], dim=2)
        attn_mask = None
        if mask is not None:
            mask = torch.cat([mask.to(query_video.device), mask.new_ones(batch, 1)], dim=1)
            if batch == 1:
                # Drop missing slots instead of masking them: a mask forces the materialized-scores SDPA path,
                # which is tens of GB at inference resolution. The null slot is always kept.
                keep = mask[0].nonzero(as_tuple=True)[0]
                k, v = k[:, :, keep], v[:, :, keep]
            else:
                attn_mask = mask[:, None, None, :]
        out = F.scaled_dot_product_attention(query_video, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(batch, count, heads * head_dim)
        return self.to_out(out) * self.layer_scale(layer_idx).to(dtype=out.dtype)


def save_history_cross_attn(module: HistoryCrossAttnConditioner, output_dir: str | Path) -> Path:
    path = Path(output_dir) / HISTORY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": module.config, "state_dict": module.state_dict()}, path)
    return path


def load_history_cross_attn(module: nn.Module, path: str | Path) -> None:
    path = Path(path)
    if path.is_dir():
        path = path / HISTORY_FILE
    payload = torch.load(path, map_location="cpu")
    module.load_state_dict(payload["state_dict"])


def build_history_cross_attn_from_checkpoint(path: str | Path) -> HistoryCrossAttnConditioner:
    path = Path(path)
    if path.is_dir():
        path = path / HISTORY_FILE
    payload = torch.load(path, map_location="cpu")
    config = dict(payload["config"])
    if config.pop("kind", "branch") == "memory":
        from .history_memory import HistoryMemoryKV

        module = HistoryMemoryKV(**config)
    else:
        module = HistoryCrossAttnConditioner(**config)
    module.load_state_dict(payload["state_dict"])
    return module
