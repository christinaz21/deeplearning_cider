"""Previous-frame keys/values read through the DiT's own self-attention (no extra module, no new weights).

The DiT sees one token grid, the frame being generated. Every earlier frame is first run through the same
model *alone* (its own depth/motion tokens, same timestep) while a ``CtxKVRecorder`` captures each block's
keys (after ``norm_k``, before RoPE) and values of its video tokens. The current frame's self-attention then
runs one softmax over ``[K_history; K_current]``:

    O_t = Attention(Q_t, [K_{t-n..t-1}; K_t], [V_{t-n..t-1}; V_t])

History K/V are detached. They are re-rotated to temporal positions ``0..n-1`` with the current frame at ``n``,
the relative offsets the explicit ctx-n path (frames stacked as extra token blocks) gives them. Because a frame
is run alone, its K/V do not depend on which frame later reads them, so inference can cache them per frame.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb

from .history_cross_attn import rotary_for_positions


class CtxKVRecorder:
    """Filled by the attention processors during a record pass: per block, video-token K (post norm_k, pre RoPE) and V."""

    def __init__(self) -> None:
        self.keys: dict[int, torch.Tensor] = {}
        self.values: dict[int, torch.Tensor] = {}

    def store(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> None:
        self.keys[layer_idx] = key.detach()
        self.values[layer_idx] = value.detach()


class CtxKVState:
    """History for a batch: ``keys[layer]`` / ``values[layer]`` are ``[N,H,tokens,hd]`` (N distinct frames), or a list
    of N tensors ``[1,H,tokens,hd]``, and
    ``index`` is ``[B,n]``, which of those frames each sample reads (oldest first)."""

    def __init__(
        self, keys: dict[int, torch.Tensor], values: dict[int, torch.Tensor], index: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor], cur_rope: tuple[torch.Tensor, torch.Tensor],
        pool: int = 1, grid: tuple[int, int] | None = None,
    ) -> None:
        self.keys, self.values, self.index, self.rope, self.cur_rope = keys, values, index, rope, cur_rope
        # pool > 1: history K/V are average-pooled pool x pool over the (grid_h, grid_w) token grid before use; `rope`
        # is then the RoPE of the pooled cells (ctx_rotary(..., pool=pool)).
        self.pool, self.grid = pool, grid

    def layer(self, layer_idx: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotated history keys and values ``[B,H,n*tokens,hd]`` for one block."""
        index = self.index.to(device)
        out = []
        for source in (self.keys[layer_idx], self.values[layer_idx]):
            if isinstance(source, list):  # one [1,H,tokens,hd] tensor per frame: joined per layer, never all layers at once
                source = torch.cat(source)
            x = source.to(device)[index]  # [B,n,H,tokens,hd]
            batch, slots, heads, tokens, head_dim = x.shape
            if self.pool > 1:
                gh, gw = self.grid
                x = x.reshape(batch * slots * heads, gh, gw, head_dim).permute(0, 3, 1, 2)
                x = F.avg_pool2d(x.float(), self.pool, ceil_mode=True).to(x.dtype)  # [.., hd, gh', gw']
                tokens = x.shape[-2] * x.shape[-1]
                x = x.flatten(2).transpose(1, 2).reshape(batch, slots, heads, tokens, head_dim)
            out.append(x.permute(0, 2, 1, 3, 4).reshape(batch, heads, slots * tokens, head_dim).to(dtype))
        rope = tuple(t.to(device) for t in self.rope)
        return apply_rotary_emb(out[0], rope), out[1]


def _pooled_centers(size: int, pool: int, device: torch.device) -> torch.Tensor:
    """Mean position of each pool-wide cell along one axis (the last cell may be partial)."""
    starts = torch.arange(0, size, pool, device=device, dtype=torch.float32)
    ends = (starts + pool).clamp(max=size)
    return (starts + ends - 1) / 2


def ctx_rotary(
    head_dim: int, grid_h: int, grid_w: int, slots: int, device: torch.device, pool: int = 1
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """RoPE for ``slots`` history frames at positions ``0..slots-1`` and for the current frame at ``slots``.
    With ``pool > 1`` the history RoPE is for the pooled cells, at their mean (row, column) positions."""
    cur = rotary_for_positions(
        head_dim,
        torch.tensor([float(slots)], device=device),
        torch.arange(grid_h, device=device, dtype=torch.float32),
        torch.arange(grid_w, device=device, dtype=torch.float32),
    )
    if slots == 0:
        empty = cur[0].new_zeros(0, cur[0].shape[-1])
        return (empty, empty), cur
    hist = rotary_for_positions(
        head_dim,
        torch.arange(slots, device=device, dtype=torch.float32),
        _pooled_centers(grid_h, pool, device) if pool > 1 else torch.arange(grid_h, device=device, dtype=torch.float32),
        _pooled_centers(grid_w, pool, device) if pool > 1 else torch.arange(grid_w, device=device, dtype=torch.float32),
    )
    return hist, cur
