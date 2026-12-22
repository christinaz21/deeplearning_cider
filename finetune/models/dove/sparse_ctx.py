"""Motion-guided sparse attention over explicit context frames (per-frame latents, patch_size_t=1).

Token order in the transformer is ``[text | frame 0 | ... | frame F-1]`` with the newest frame last. Only the
newest frame's queries are restricted: they see text, their own frame densely, and from every context frame only a
(2r+1)x(2r+1) neighborhood of the token they correspond to. Context-frame queries stay dense (as before), and the
stored K/V are untouched: motion decides *where to read*, not what is stored.

Modes: ``same`` centres the window at the query's own position (tests locality alone); ``motion`` centres it at the
position reached by composing the current->previous motion field back through the intermediate frames.

Motion buffer convention (verified on the Cyberpunk captures by warping frame t-1 onto frame t): the field at frame t
is current->previous displacement in *fractions of frame width/height* (x, y), i.e. ``p_{t-1} = p_t + v_t(p_t)``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _sample(field: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Bilinear-sample ``field [2,h,w]`` at fractional token positions ``pos [N,2]`` (y, x); border-clamped."""
    _, h, w = field.shape
    gy = 2.0 * pos[:, 0] / max(h - 1, 1) - 1.0
    gx = 2.0 * pos[:, 1] / max(w - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    out = F.grid_sample(field[None], grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out[0, :, :, 0].t()  # [N,2]


def token_motion(motion: torch.Tensor, motion_scale: float, grid: tuple[int, int], frames: int, device) -> torch.Tensor:
    """Current->previous displacement per token, ``[F,2,hp,wp]`` as (dy, dx) in token units."""
    hp, wp = grid
    field = motion[0].to(device=device, dtype=torch.float32) * motion_scale  # [2,F,h,w] width/height fractions
    if field.shape[1] != frames:
        raise ValueError(f"motion has {field.shape[1]} frames, window has {frames}")
    pooled = F.avg_pool2d(field.permute(1, 0, 2, 3), 2)  # [F,2,hp,wp] one value per token
    if pooled.shape[-2:] != (hp, wp):
        pooled = F.interpolate(pooled, size=(hp, wp), mode="bilinear", align_corners=False)
    return torch.stack([pooled[:, 1] * hp, pooled[:, 0] * wp], dim=1)


@torch.no_grad()
def build_sparse_ctx_mask(
    motion: torch.Tensor | None,
    motion_scale: float,
    grid: tuple[int, int],
    frames: int,
    text_len: int,
    mode: str,
    radius: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Bool ``[N, text_len + frames*N]`` mask (True = may attend) for the newest frame's queries, plus the
    fraction of context keys kept.

    ``motion``: ``[B,2,F,h,w]`` as handed to the motion branch (divided by ``motion_scale`` and clamped to [-1,1]);
    ``h, w`` are the latent size (one latent pixel = one LR pixel), so a token is 2x2 of them.
    """
    hp, wp = grid
    n = hp * wp
    ctx = frames - 1
    keep = torch.zeros(n, ctx * n, dtype=torch.bool, device=device)
    yy, xx = torch.meshgrid(torch.arange(hp, device=device), torch.arange(wp, device=device), indexing="ij")
    base = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1).float()  # [N,2] (y, x)
    offsets = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    dy, dx = dy.reshape(1, -1), dx.reshape(1, -1)
    if mode == "motion":
        if motion is None:
            raise ValueError("SPARSE_CTX=motion needs the motion buffer (MOTION=1).")
        tokens = token_motion(motion, motion_scale, grid, frames, device)
    pos = base
    for f in range(frames - 1, 0, -1):
        if mode == "motion":
            pos = pos + _sample(tokens[f], pos)
        cy = pos[:, 0].round().long().clamp(0, hp - 1).unsqueeze(1) + dy  # [N,K]
        cx = pos[:, 1].round().long().clamp(0, wp - 1).unsqueeze(1) + dx
        cy, cx = cy.clamp(0, hp - 1), cx.clamp(0, wp - 1)
        idx = (cy * wp + cx) + (f - 1) * n
        keep.scatter_(1, idx, True)
    fraction = keep.float().mean().item()
    mask = torch.cat(
        [
            torch.ones(n, text_len, dtype=torch.bool, device=device),
            keep,
            torch.ones(n, n, dtype=torch.bool, device=device),
        ],
        dim=1,
    )
    return mask, fraction


def sparse_ctx_joint_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Everything dense except the newest frame's queries, which use ``mask [N, L]``."""
    n = mask.shape[0]
    split = query.shape[2] - n
    out_rest = F.scaled_dot_product_attention(query[:, :, :split], key, value, dropout_p=0.0, is_causal=False)
    out_new = F.scaled_dot_product_attention(
        query[:, :, split:], key, value, attn_mask=mask, dropout_p=0.0, is_causal=False
    )
    return torch.cat([out_rest, out_new], dim=2)


class AttnMassProbe:
    """Accumulates where the dense model's newest-frame queries put their softmax mass (per layer).

    Per ctx frame (0 = oldest) and window (same/motion, radius 1/2): attention mass inside the window, the share of
    queries whose top-1 context key is inside it, and the window's uniform-attention baseline. Reported for all
    queries and for fast ones (motion magnitude >= ``fast`` tokens at the newest frame).
    """

    WINDOWS = ("same1", "same2", "motion1", "motion2")

    def __init__(self, queries: int = 1536, fast: float = 1.5):
        self.queries, self.fast, self.calls = queries, fast, 0
        self.sums: dict[tuple, float] = {}
        self.counts: dict[tuple, int] = {}
        self.masks = None

    def begin(self, masks: dict, mag: torch.Tensor, text_len: int, n: int, ctx: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(self.calls)
        idx = torch.randperm(n, generator=g)[: self.queries].to(mag.device)
        self.idx, self.text_len, self.n, self.ctx = idx, text_len, n, ctx
        self.masks = {k: v[idx] for k, v in masks.items()}  # [S, ctx*n]
        self.fast_q = (mag.reshape(-1)[idx] >= self.fast)
        self.calls += 1

    def _acc(self, key, values: torch.Tensor, sel: torch.Tensor) -> None:
        if sel.any():
            self.sums[key] = self.sums.get(key, 0.0) + values[sel].sum().item()
            self.counts[key] = self.counts.get(key, 0) + int(sel.sum())

    @torch.no_grad()
    def update(self, layer: int, query: torch.Tensor, key: torch.Tensor) -> None:
        t, n, ctx = self.text_len, self.n, self.ctx
        split = query.shape[2] - n
        q = query[:, :, split:][:, :, self.idx].float()
        k = key.float()
        heads = q.shape[1]
        scale = q.shape[-1] ** -0.5
        stats: dict[str, torch.Tensor] = {}
        for h0 in range(0, heads, 8):
            probs = torch.softmax(torch.einsum("bhsd,bhld->bhsl", q[:, h0:h0 + 8], k[:, h0:h0 + 8]) * scale, dim=-1)[0]
            part = {"text": probs[..., :t].sum(-1), "own": probs[..., t + ctx * n:].sum(-1)}
            for cf in range(ctx):
                block = probs[..., t + cf * n: t + (cf + 1) * n]
                part[f"cf{cf}/total"] = block.sum(-1)
                top = block.argmax(-1)  # [h,S]
                for name, m in self.masks.items():
                    mc = m[:, cf * n:(cf + 1) * n]
                    part[f"cf{cf}/{name}/mass"] = (block * mc).sum(-1)
                    part[f"cf{cf}/{name}/top1"] = mc.gather(1, top.t()).t().float()
            for k_, v in part.items():
                stats[k_] = stats.get(k_, 0) + v.sum(0)  # sum over heads -> [S]
        for k_, v in stats.items():
            v = v / heads
            self._acc((layer, "all", k_), v, torch.ones_like(self.fast_q))
            self._acc((layer, "fast", k_), v, self.fast_q)

    def dump(self, path: str) -> None:
        import json

        out: dict = {}
        for (layer, group, name), total in self.sums.items():
            out.setdefault(group, {}).setdefault(name, {})[layer] = total / self.counts[(layer, group, name)]
        out["_meta"] = {"calls": self.calls, "queries_per_call": self.queries, "fast_threshold_tokens": self.fast,
                        "fast_query_count": {g: max((c for (l, gg, nm), c in self.counts.items() if gg == g), default=0) for g in ("all", "fast")}}
        with open(path, "w") as f:
            json.dump(out, f)


# ---------------------------------------------------------------------------------------------------------------
# Fast path: static same-position local attention with FlexAttention block sparsity.
#
# Pattern (token order [text | frame 0 | ... | frame F-1], N = hp*wp tokens per frame):
#   * text queries see everything (226 queries, negligible);
#   * video queries see all text keys, their own frame densely, and from every other frame a (2r+1)^2 window at the
#     same spatial position. ``queries="newest"`` restricts only the newest frame's queries (the quality-tested
#     pattern, ceiling ~1.1x); ``queries="all"`` also localises the context frames' queries, which is where the
#     attention FLOPs go.
# The mask depends only on (frames, grid, text_len, r, queries), so the block mask is built once and cached.
# ---------------------------------------------------------------------------------------------------------------
_BLOCK_MASKS: dict = {}
_FLEX = None


def _flex():
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


def local_block_mask(frames: int, grid: tuple[int, int], text_len: int, radius: int, queries: str, device):
    from torch.nn.attention.flex_attention import create_block_mask

    key = (frames, grid, text_len, radius, queries, str(device))
    if key in _BLOCK_MASKS:
        return _BLOCK_MASKS[key]
    hp, wp = grid
    n = hp * wp
    total = text_len + frames * n
    newest_start = text_len + (frames - 1) * n

    def mask_mod(b, h, q_idx, kv_idx):
        q_vid, kv_vid = q_idx - text_len, kv_idx - text_len
        fq, fk = q_vid // n, kv_vid // n
        pq, pk = q_vid % n, kv_vid % n
        near = (abs(pq // wp - pk // wp) <= radius) & (abs(pq % wp - pk % wp) <= radius)
        local = (kv_idx < text_len) | (fq == fk) | near
        if queries == "newest":
            local = local | (q_idx < newest_start)
        return (q_idx < text_len) | local

    block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=total, KV_LEN=total, device=device)
    _BLOCK_MASKS[key] = block_mask
    return block_mask


def flex_local_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, block_mask) -> torch.Tensor:
    return _flex()(query, key, value, block_mask=block_mask)


# ---------------------------------------------------------------------------------------------------------------
# Faster same-position local attention from dense kernels (flash / mem-efficient) + exact log-sum-exp merge.
#
#   A: per frame, queries vs [text | own frame]                       (flash, frames as batch)
#   B: per 8x8 query tile, queries vs the halo-padded tiles of every frame; a static bias keeps exactly the
#      (2r+1)^2 same-position window of the *other* frames and masks grid borders        (mem-efficient + bias)
#   text queries attend to everything (226 queries).
# Same pattern as ``local_block_mask(queries="all")``; outputs are merged with the two LSEs so softmax is joint.
# ---------------------------------------------------------------------------------------------------------------
_TILED_PLANS: dict = {}


def _tiled_plan(frames: int, grid: tuple[int, int], radius: int, tile: int, device, dtype):
    key = (frames, grid, radius, tile, str(device), dtype)
    if key in _TILED_PLANS:
        return _TILED_PLANS[key]
    hp, wp = grid
    if hp % tile or wp % tile:
        raise ValueError(f"token grid {grid} must be divisible by the tile size {tile}")
    ty, tx = hp // tile, wp // tile
    halo = tile + 2 * radius
    # query tile position -> absolute (row, col) of its tile*tile queries and halo*halo keys (key coords may be off-grid)
    qy = torch.arange(tile, device=device)
    ky = torch.arange(halo, device=device) - radius
    base_y = torch.arange(ty, device=device) * tile
    base_x = torch.arange(tx, device=device) * tile
    q_rows = (base_y[:, None] + qy[None])[:, None, :, None].expand(ty, tx, tile, tile)  # [ty,tx,t,t]
    q_cols = (base_x[:, None] + qy[None])[None, :, None, :].expand(ty, tx, tile, tile)
    k_rows = (base_y[:, None] + ky[None])[:, None, :, None].expand(ty, tx, halo, halo)  # [ty,tx,h,h]
    k_cols = (base_x[:, None] + ky[None])[None, :, None, :].expand(ty, tx, halo, halo)
    q_rows, q_cols = q_rows.reshape(ty * tx, tile * tile), q_cols.reshape(ty * tx, tile * tile)
    k_rows, k_cols = k_rows.reshape(ty * tx, halo * halo), k_cols.reshape(ty * tx, halo * halo)
    inside = (k_rows >= 0) & (k_rows < hp) & (k_cols >= 0) & (k_cols < wp)
    near = ((q_rows[:, :, None] - k_rows[:, None, :]).abs() <= radius) & (
        (q_cols[:, :, None] - k_cols[:, None, :]).abs() <= radius
    )
    ok = near & inside[:, None, :]  # [tiles, tile*tile, halo*halo]
    # bias for query frame f: keys are the halos of all frames; own frame's halo is handled by part A
    neg = torch.finfo(dtype).min
    biases = []
    for f in range(frames):
        allow = ok[:, :, None, :].expand(-1, -1, frames, -1).clone()
        allow[:, :, f] = False
        biases.append(torch.where(allow.reshape(ty * tx, tile * tile, frames * halo * halo), 0.0, neg))
    bias = torch.stack(biases).to(dtype)[:, :, None]  # [F, tiles, 1, tile*tile, F*halo*halo]
    keys = bias.shape[-1]
    padded = torch.full((*bias.shape[:-1], -(-keys // 8) * 8), neg, dtype=dtype, device=device)
    padded[..., :keys] = bias
    bias = padded[..., :keys]  # row stride is a multiple of 8, as the mem-efficient kernel requires
    plan = dict(ty=ty, tx=tx, halo=halo, tile=tile, bias=bias)
    _TILED_PLANS[key] = plan
    return plan


def _flash_lse(q, k, v):
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)[:2]
    return out, lse  # lse [B,H,Lq] fp32


def _efficient_lse(q, k, v, bias):
    out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, bias, True, 0.0, False)[:2]
    return out, lse[..., : q.shape[2]]


def local_tiled_attention_v1(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    frames: int, grid: tuple[int, int], text_len: int, radius: int, tile: int = 8,
) -> torch.Tensor:
    """Same result as ``local_block_mask(..., queries="all")`` attention, from dense kernels. ``[1,H,L,D]`` in/out."""
    if query.shape[0] != 1:
        raise ValueError("local_tiled_attention supports batch 1")
    _, heads, length, dim = query.shape
    hp, wp = grid
    n = hp * wp
    plan = _tiled_plan(frames, grid, radius, tile, query.device, query.dtype)
    ty, tx, halo = plan["ty"], plan["tx"], plan["halo"]
    tiles = ty * tx

    text_out = F.scaled_dot_product_attention(query[:, :, :text_len], key, value, dropout_p=0.0, is_causal=False)

    def frame_major(x):  # [1,H,F*N,D] -> [F,H,N,D]
        return x[0, :, text_len:].view(heads, frames, n, dim).permute(1, 0, 2, 3)

    q_f, k_f, v_f = frame_major(query), frame_major(key), frame_major(value)
    # A: [text | own frame]
    k_text = key[:, :, :text_len].expand(frames, -1, -1, -1)
    v_text = value[:, :, :text_len].expand(frames, -1, -1, -1)
    out_a, lse_a = _flash_lse(q_f, torch.cat([k_text, k_f], 2), torch.cat([v_text, v_f], 2))

    # B: halo tiles of every frame, gathered once and shared by all query frames
    def halo_tiles(x):  # [F,H,N,D] -> [tiles,H,F*halo*halo,D]: one pad + strided view + one copy
        x = F.pad(x.view(frames, heads, hp, wp, dim), (0, 0, radius, radius, radius, radius))
        x = x.unfold(2, halo, tile).unfold(3, halo, tile)  # [F,H,ty,tx,D,halo,halo]
        return x.permute(2, 3, 1, 0, 5, 6, 4).reshape(tiles, heads, frames * halo * halo, dim)

    k_h, v_h = halo_tiles(k_f), halo_tiles(v_f)

    def q_tiles(x):  # [H,N,D] -> [tiles,H,tile*tile,D]
        x = x.reshape(heads, ty, tile, tx, tile, dim).permute(1, 3, 0, 2, 4, 5)
        return x.reshape(tiles, heads, tile * tile, dim)

    merged = []
    for f in range(frames):
        out_b, lse_b = _efficient_lse(q_tiles(q_f[f]), k_h, v_h, plan["bias"][f].expand(-1, heads, -1, -1))
        out_b = out_b.view(ty, tx, heads, tile, tile, dim).permute(2, 0, 3, 1, 4, 5).reshape(heads, n, dim)
        lse_b = lse_b.reshape(ty, tx, heads, tile, tile).permute(2, 0, 3, 1, 4).reshape(heads, n)
        m = torch.maximum(lse_a[f], lse_b)
        wa, wb = torch.exp(lse_a[f] - m), torch.exp(lse_b - m)
        merged.append((out_a[f].float() * wa[..., None] + out_b.float() * wb[..., None]) / (wa + wb)[..., None])
    video = torch.stack(merged).to(query.dtype)  # [F,H,N,D]
    video = video.permute(1, 0, 2, 3).reshape(1, heads, frames * n, dim)
    return torch.cat([text_out, video], dim=2)


# ---------------------------------------------------------------------------------------------------------------
# v2: one tile call for all query frames (text keys included), tile size as a knob, fused compiled merge.
#   A: per frame, queries vs the frame itself                         (flash on strided views, no concat)
#   B: per tile, queries of ALL frames vs [text | halos of ALL frames] with a static bias keeping text, and the
#      (2r+1)^2 same-position window of the *other* frames          (mem-efficient, one launch per layer)
# ---------------------------------------------------------------------------------------------------------------
_PLANS2: dict = {}


def _plan2(frames: int, grid: tuple[int, int], radius: int, tile: int, text_len: int, device, dtype, causal: bool = False):
    key = (frames, grid, radius, tile, text_len, str(device), dtype, causal)
    if key in _PLANS2:
        return _PLANS2[key]
    hp, wp = grid
    if hp % tile or wp % tile:
        raise ValueError(f"token grid {grid} must be divisible by the tile size {tile}")
    ty, tx = hp // tile, wp // tile
    halo = tile + 2 * radius
    qy = torch.arange(tile, device=device)
    ky = torch.arange(halo, device=device) - radius
    base_y, base_x = torch.arange(ty, device=device) * tile, torch.arange(tx, device=device) * tile
    q_rows = (base_y[:, None] + qy[None])[:, None, :, None].expand(ty, tx, tile, tile).reshape(ty * tx, tile * tile)
    q_cols = (base_x[:, None] + qy[None])[None, :, None, :].expand(ty, tx, tile, tile).reshape(ty * tx, tile * tile)
    k_rows = (base_y[:, None] + ky[None])[:, None, :, None].expand(ty, tx, halo, halo).reshape(ty * tx, halo * halo)
    k_cols = (base_x[:, None] + ky[None])[None, :, None, :].expand(ty, tx, halo, halo).reshape(ty * tx, halo * halo)
    inside = (k_rows >= 0) & (k_rows < hp) & (k_cols >= 0) & (k_cols < wp)
    near = ((q_rows[:, :, None] - k_rows[:, None, :]).abs() <= radius) & (
        (q_cols[:, :, None] - k_cols[:, None, :]).abs() <= radius
    )
    ok = near & inside[:, None, :]  # [tiles, tile^2, halo^2]
    tiles, t2, h2 = ty * tx, tile * tile, halo * halo
    # rows: (query frame f, query in tile); columns: [text | key frame g, halo position]
    allow = torch.zeros(tiles, frames, t2, text_len + frames * h2, dtype=torch.bool, device=device)
    allow[..., :text_len] = True
    for f in range(frames):
        for g in range(frames):
            if (g < f) if causal else (g != f):  # causal: only earlier frames (own frame is part A)
                allow[:, f, :, text_len + g * h2: text_len + (g + 1) * h2] = ok
    keys = text_len + frames * h2
    neg = torch.finfo(dtype).min
    padded = torch.full((tiles, 1, frames * t2, -(-keys // 8) * 8), neg, dtype=dtype, device=device)
    padded[:, 0, :, :keys] = torch.where(allow.reshape(tiles, frames * t2, keys), 0.0, neg).to(dtype)
    plan = dict(ty=ty, tx=tx, halo=halo, tile=tile, keys=keys, bias=padded[..., :keys])
    _PLANS2[key] = plan
    return plan


def _merge_impl(out_a, lse_a, out_b, lse_b, frames: int, heads: int, ty: int, tx: int, tile: int, n: int):
    """Exact LSE merge of A ([F,H,N,D], [F,H,N]) and B (tile layout) -> [H, F*N, D] in the input dtype."""
    dim = out_a.shape[-1]
    ob = out_b.view(ty, tx, heads, frames, tile, tile, dim).permute(2, 3, 0, 4, 1, 5, 6).reshape(heads, frames, n, dim)
    lb = lse_b[..., : frames * tile * tile].reshape(ty, tx, heads, frames, tile, tile).permute(2, 3, 0, 4, 1, 5).reshape(heads, frames, n)
    oa = out_a.permute(1, 0, 2, 3)  # [H,F,N,D]
    la = lse_a.permute(1, 0, 2)
    m = torch.maximum(la, lb)
    wa, wb = torch.exp(la - m), torch.exp(lb - m)
    out = (oa.float() * wa[..., None] + ob.float() * wb[..., None]) / (wa + wb)[..., None]
    return out.to(out_a.dtype).reshape(heads, frames * n, dim)


_merge_compiled = None


def local_tiled_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    frames: int, grid: tuple[int, int], text_len: int, radius: int, tile: int = 4, causal: bool = False,
) -> torch.Tensor:
    """Same result as ``local_block_mask(..., queries="all")`` attention. ``[1,H,L,D]`` in/out, batch 1.

    ``causal``: frame f sees text, its own frame and the window of frames < f only, and text queries see text only
    (the frame-causal pattern the causal fine-tune was trained with, with local windows)."""
    global _merge_compiled
    if query.shape[0] != 1:
        raise ValueError("local_tiled_attention supports batch 1")
    _, heads, length, dim = query.shape
    hp, wp = grid
    n = hp * wp
    plan = _plan2(frames, grid, radius, tile, text_len, query.device, query.dtype, causal)
    ty, tx, halo, keys = plan["ty"], plan["tx"], plan["halo"], plan["keys"]
    tiles, t2 = ty * tx, tile * tile

    kt, vt = (key[:, :, :text_len], value[:, :, :text_len]) if causal else (key, value)
    text_out = F.scaled_dot_product_attention(query[:, :, :text_len], kt, vt, dropout_p=0.0, is_causal=False)

    def frame_major(x):  # [1,H,L,D] -> strided view [F,H,N,D]
        return x[0, :, text_len:].view(heads, frames, n, dim).permute(1, 0, 2, 3)

    q_f, k_f, v_f = frame_major(query), frame_major(key), frame_major(value)
    out_a, lse_a = _flash_lse(q_f, k_f, v_f)

    def kv_tiles(x, text):  # -> [tiles,H,text+F*halo^2,D]: text keys, then halos of every frame
        buf = torch.empty(tiles, heads, keys, dim, dtype=x.dtype, device=x.device)
        buf[:, :, :text_len] = text[0][None]
        padded = F.pad(x.view(frames, heads, hp, wp, dim), (0, 0, radius, radius, radius, radius))
        halo_view = padded.unfold(2, halo, tile).unfold(3, halo, tile)  # [F,H,ty,tx,D,halo,halo]
        buf[:, :, text_len:] = halo_view.permute(2, 3, 1, 0, 5, 6, 4).reshape(tiles, heads, frames * halo * halo, dim)
        return buf

    k_t = kv_tiles(k_f, key[:, :, :text_len])
    v_t = kv_tiles(v_f, value[:, :, :text_len])
    q_t = q_f.reshape(frames, heads, ty, tile, tx, tile, dim).permute(2, 4, 1, 0, 3, 5, 6).reshape(tiles, heads, frames * t2, dim)
    out_b, lse_b = _efficient_lse(q_t, k_t, v_t, plan["bias"].expand(-1, heads, -1, -1))

    if _merge_compiled is None:
        _merge_compiled = torch.compile(_merge_impl, dynamic=False)
    video = _merge_compiled(out_a, lse_a, out_b, lse_b, frames, heads, ty, tx, tile, n)
    return torch.cat([text_out, video[None]], dim=2)
