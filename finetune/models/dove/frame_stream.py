"""True frame-by-frame streaming for the frame-causal per-frame model (patch_size_t=1, ``CAUSAL_ATTENTION=true``).

One DiT forward per new frame. Frame t's queries attend to the text, to their own frame and to earlier frames, so the
per-layer K/V of earlier frames can be cached and reused instead of recomputing the whole window. Text tokens attend
to text only, so they never depend on the video; they are simply recomputed each step (226 tokens).

Cache layout: per layer a ring of the last ``max_frames`` frames' K (after ``norm_k``, *before* RoPE) and V, each
token-major ``[N, H, D]`` so that one row gather yields the halo tiles in a layout the attention kernel reads by strides. K is stored un-rotated so that every step can rotate the cached keys to window-relative positions
0..Fc-1 and the new frame to position Fc, exactly the positions the model sees when the window is recomputed
(and was trained on), without ever needing large absolute positions.

Attention for the new frame (``radius`` is the same-position window of earlier frames, None = dense over all cached):
  A: own frame, flash                                       (lse)
  B: [text | halo tiles of the cached frames] with a static bias keeping the (2r+1)^2 window   (lse)
  merged exactly through the two log-sum-exps.
For the first ``max_frames`` frames the result equals the window recompute exactly; afterwards cached states carry
deeper history than a recomputed window would (they were computed when *their* windows reached further back).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .sparse_ctx import _efficient_lse, _flash_lse


def _rope_rows(k, cos, sin):
    """RoPE (diffusers ``apply_rotary_emb`` convention: interleaved pairs) on ``k [R,H,D]`` with ``cos/sin [R,1,D]``."""
    r, h, d = k.shape
    xr = k.reshape(r, h, d // 2, 2)
    rot = torch.stack([-xr[..., 1], xr[..., 0]], dim=-1).reshape(r, h, d)
    return (k.float() * cos + rot.float() * sin).to(k.dtype)


_rope_rows_compiled = None


class FrameKVCache:
    def __init__(self, layers: int, max_frames: int, heads: int, grid: tuple[int, int], dim: int, text_len: int,
                 device, dtype, rope: tuple[torch.Tensor, torch.Tensor], radius: int | None, tile: int = 8):
        self.layers, self.max_frames, self.heads, self.grid, self.dim = layers, max_frames, heads, grid, dim
        self.n = grid[0] * grid[1]
        self.text_len, self.device, self.dtype = text_len, device, dtype
        self.radius, self.tile = radius, tile
        self.k = torch.zeros(layers, max_frames, self.n, heads, dim, device=device, dtype=dtype)  # pre-RoPE
        self.v = torch.zeros_like(self.k)
        self.rope = rope  # cos/sin tables for positions 0..max_frames, rows frame-major [(max_frames+1)*N, D]
        self.count = 0
        self.head = 0
        self._plans: dict = {}
        self._ring_rope = None

    # ---- ring bookkeeping -------------------------------------------------------------------------------------
    def rope_for_new(self) -> tuple[torch.Tensor, torch.Tensor]:
        n, p = self.n, self.count
        return self.rope[0][p * n:(p + 1) * n], self.rope[1][p * n:(p + 1) * n]

    def _order(self) -> list[int]:
        return [(self.head + i) % self.max_frames for i in range(self.count)]

    def begin_step(self) -> None:
        """Per-step (not per-layer) tables: RoPE cos/sin of every ring slot at its window position (= its age)."""
        n, f = self.n, self.max_frames
        ages = torch.zeros(f, dtype=torch.long, device=self.device)
        for age, slot in enumerate(self._order()):
            ages[slot] = age
        d = self.rope[0].shape[-1]
        cos = self.rope[0][: f * n].view(f, n, d)[ages].reshape(f * n, 1, d)
        sin = self.rope[1][: f * n].view(f, n, d)[ages].reshape(f * n, 1, d)
        self._ring_rope = (cos.float(), sin.float())

    def store(self, layer: int, key_pre_rope: torch.Tensor, value: torch.Tensor) -> None:
        """Write the new frame's K (pre-RoPE) / V ``[1,H,N,D]`` for ``layer``; evicts the oldest slot when full."""
        if self.max_frames == 0:  # no context frames: nothing to keep
            return
        slot = (self.head + self.count) % self.max_frames if self.count < self.max_frames else self.head
        self.k[layer, slot] = key_pre_rope[0].permute(1, 0, 2)
        self.v[layer, slot] = value[0].permute(1, 0, 2)

    def advance(self) -> None:
        if self.max_frames == 0:
            return
        if self.count < self.max_frames:
            self.count += 1
        else:
            self.head = (self.head + 1) % self.max_frames

    def reset(self) -> None:
        self.count = self.head = 0

    # ---- reading ----------------------------------------------------------------------------------------------
    def rotated_k(self, layer: int) -> torch.Tensor:
        """All ring slots' K rotated to their window positions, ``[F*N, H, D]`` (slots not yet filled are junk)."""
        global _rope_rows_compiled
        if _rope_rows_compiled is None:
            _rope_rows_compiled = torch.compile(_rope_rows, dynamic=False)
        if self._ring_rope is None:
            self.begin_step()
        return _rope_rows_compiled(self.k[layer].reshape(-1, self.heads, self.dim), *self._ring_rope)

    def plan(self, fc: int):
        """Static bias ``[tiles,1,t2,text+Fc*halo^2]`` (text + same-position window of cached frames) and the row
        index ``[tiles*(text+Fc*halo^2)]`` into ``[text rows ; ring rows of slots 0..Fc-1]`` that gathers the halo tiles.
        Key order is slot order; the window mask is identical for every cached frame, so age order is irrelevant."""
        key = fc
        if key in self._plans:
            return self._plans[key]
        hp, wp = self.grid
        tile, r, t, n = self.tile, self.radius, self.text_len, self.n
        if hp % tile or wp % tile:
            raise ValueError(f"token grid {self.grid} must be divisible by the tile size {tile}")
        dev = self.device
        ty, tx, halo = hp // tile, wp // tile, tile + 2 * r
        qy, ky = torch.arange(tile, device=dev), torch.arange(halo, device=dev) - r
        by, bx = torch.arange(ty, device=dev) * tile, torch.arange(tx, device=dev) * tile
        q_rows = (by[:, None] + qy[None])[:, None, :, None].expand(ty, tx, tile, tile).reshape(ty * tx, tile * tile)
        q_cols = (bx[:, None] + qy[None])[None, :, None, :].expand(ty, tx, tile, tile).reshape(ty * tx, tile * tile)
        k_rows = (by[:, None] + ky[None])[:, None, :, None].expand(ty, tx, halo, halo).reshape(ty * tx, halo * halo)
        k_cols = (bx[:, None] + ky[None])[None, :, None, :].expand(ty, tx, halo, halo).reshape(ty * tx, halo * halo)
        inside = (k_rows >= 0) & (k_rows < hp) & (k_cols >= 0) & (k_cols < wp)
        near = ((q_rows[:, :, None] - k_rows[:, None, :]).abs() <= r) & ((q_cols[:, :, None] - k_cols[:, None, :]).abs() <= r)
        ok = near & inside[:, None, :]  # [tiles, t2, halo^2]
        tiles, t2, h2 = ty * tx, tile * tile, halo * halo
        allow = torch.cat([torch.ones(tiles, t2, t, dtype=torch.bool, device=dev), ok.repeat(1, 1, fc)], dim=-1)
        keys = allow.shape[-1]
        neg = torch.finfo(self.dtype).min
        padded = torch.full((tiles, 1, t2, -(-keys // 8) * 8), neg, dtype=self.dtype, device=dev)
        padded[:, 0, :, :keys] = torch.where(allow, 0.0, neg).to(self.dtype)
        # row gather: text rows first, then for each cached slot the halo positions (off-grid ones are masked by the bias)
        pos = (k_rows.clamp(0, hp - 1) * wp + k_cols.clamp(0, wp - 1))  # [tiles, halo^2]
        slot_off = (torch.arange(fc, device=dev) * n + t)[None, :, None]  # [1, fc, 1]
        halo_idx = (pos[:, None, :] + slot_off).reshape(tiles, fc * h2)
        text_idx = torch.arange(t, device=dev)[None].expand(tiles, t)
        index = torch.cat([text_idx, halo_idx], dim=1).reshape(-1)
        plan = dict(ty=ty, tx=tx, halo=halo, tiles=tiles, t2=t2, keys=keys, bias=padded[..., :keys], index=index)
        self._plans[key] = plan
        return plan


def _merge_one(out_a, lse_a, out_b, lse_b, heads: int, ty: int, tx: int, tile: int, n: int):
    """LSE merge of A (``[1,H,N,D]``, ``[1,H,N]``) and B (tile layout) -> ``[1,H,N,D]``."""
    dim = out_a.shape[-1]
    ob = out_b.view(ty, tx, heads, tile, tile, dim).permute(2, 0, 3, 1, 4, 5).reshape(heads, n, dim)
    lb = lse_b[..., : tile * tile].reshape(ty, tx, heads, tile, tile).permute(2, 0, 3, 1, 4).reshape(heads, n)
    oa, la = out_a[0], lse_a[0]
    m = torch.maximum(la, lb)
    wa, wb = torch.exp(la - m), torch.exp(lb - m)
    out = (oa.float() * wa[..., None] + ob.float() * wb[..., None]) / (wa + wb)[..., None]
    return out.to(out_a.dtype)[None]


_merge_one_compiled = None
_FUSED = os.environ.get("FUSED_STREAM_ATTN", "1") == "1"


def stream_frame_attention(query, key, value, text_len: int, cache: FrameKVCache, layer: int) -> torch.Tensor:
    """Joint attention for ``[text | new frame]`` (all ``[1,H,text+N,D]``, new-frame K already rotated)."""
    global _merge_one_compiled
    heads, n, dim = cache.heads, cache.n, cache.dim
    text_out = F.scaled_dot_product_attention(
        query[:, :, :text_len], key[:, :, :text_len], value[:, :, :text_len], dropout_p=0.0, is_causal=False
    )
    q_v, k_v, v_v = query[:, :, text_len:], key[:, :, text_len:], value[:, :, text_len:]
    fc = cache.count
    if fc == 0:
        video = F.scaled_dot_product_attention(q_v, key, value, dropout_p=0.0, is_causal=False)
        return torch.cat([text_out, video], dim=2)
    k_rot = cache.rotated_k(layer)  # [F*N, H, D]
    if cache.radius is None:  # dense reference: text + every cached frame (age order) + own frame
        order = torch.tensor(cache._order(), device=cache.device)
        k_all = k_rot.view(cache.max_frames, n, heads, dim)[order].permute(2, 0, 1, 3).reshape(1, heads, fc * n, dim)
        v_all = cache.v[layer][order].permute(2, 0, 1, 3).reshape(1, heads, fc * n, dim)
        keys = torch.cat([key[:, :, :text_len], k_all, k_v], dim=2)
        values = torch.cat([value[:, :, :text_len], v_all, v_v], dim=2)
        video = F.scaled_dot_product_attention(q_v, keys, values, dropout_p=0.0, is_causal=False)
        return torch.cat([text_out, video], dim=2)

    if _FUSED:  # one Triton kernel: window attention over the ring + merge with the own-frame flash result
        from .fused_stream_attn import fused_stream_attention

        out_a, lse_a = _flash_lse(q_v, k_v, v_v)
        full = torch.empty(1, heads, text_len + n, dim, device=query.device, dtype=query.dtype)
        full[:, :, :text_len] = text_out
        fused_stream_attention(q_v, out_a, lse_a, k_rot, cache.v[layer].reshape(-1, heads, dim), key[:, :, :text_len],
                               value[:, :, :text_len], full[:, :, text_len:], cache.grid, cache.radius, cache.tile, fc)
        return full

    plan = cache.plan(fc)
    ty, tx, tiles, t2, keys_n = plan["ty"], plan["tx"], plan["tiles"], plan["t2"], plan["keys"]
    tile = cache.tile
    out_a, lse_a = _flash_lse(q_v, k_v, v_v)

    def halo_kv(ring_rows, text):  # ring_rows [F*N,H,D], text [1,H,T,D] -> strided view [tiles,H,keys,D], one gather
        src = torch.cat([text[0].permute(1, 0, 2), ring_rows[: fc * n]], dim=0)  # [T+Fc*N, H, D]
        return src.index_select(0, plan["index"]).view(tiles, keys_n, heads, dim).permute(0, 2, 1, 3)

    k_t = halo_kv(k_rot, key[:, :, :text_len])
    v_t = halo_kv(cache.v[layer].reshape(-1, heads, dim), value[:, :, :text_len])
    q_t = q_v.reshape(heads, ty, tile, tx, tile, dim).permute(1, 3, 0, 2, 4, 5).reshape(tiles, heads, t2, dim)
    out_b, lse_b = _efficient_lse(q_t, k_t, v_t, plan["bias"].expand(-1, heads, -1, -1))
    if _merge_one_compiled is None:
        _merge_one_compiled = torch.compile(_merge_one, dynamic=False)
    video = _merge_one_compiled(out_a, lse_a, out_b, lse_b, heads, ty, tx, tile, n)
    return torch.cat([text_out, video], dim=2)
