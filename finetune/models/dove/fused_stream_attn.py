"""Fused Triton kernel for the frame-stream attention (replaces gather + mem-efficient tiles + LSE merge).

Per layer ``stream_frame_attention`` (``frame_stream.py``) used to: gather halo tiles of K and V from the ring cache with
``index_select`` (about 0.8 GB of traffic each), run mem-efficient attention with a static bias, permute the tile layout back
and merge with the own-frame flash output through the two log-sum-exps. Here one kernel does the whole second part:

  grid = (query tiles, heads); each program owns TILE x TILE queries of the new frame.
  online-softmax state is *initialised from the own-frame flash result* (m = lse_A, l = 1, acc = out_A), so no merge is needed;
  it then streams over [text keys] and, for every cached frame, the (TILE + 2R)^2 halo keys read straight from the ring
  (pointer gather, no copy), masked to the (2R+1)^2 same-position window and to the token grid.

Numerically identical (up to bf16 rounding) to the gather/bias/merge path; see ``tools/check_fused_stream_attn.py``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_stream_kernel(
    Q, KR, VR, KT, VT, OA, LA, O,
    s_qh, s_qn, s_oah, s_oan, s_lah,
    s_kn, s_kh, s_vn, s_vh, s_tkh, s_tkn, s_tvh, s_tvn, s_oh, s_on,
    sm_scale, FC, N, HP, WP, T, TX,
    R: tl.constexpr, TILE: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, NBLK_TEXT: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    ty = pid_t // TX
    tx = pid_t % TX
    NQ: tl.constexpr = TILE * TILE
    HALO: tl.constexpr = TILE + 2 * R
    NK: tl.constexpr = HALO * HALO
    NBLK: tl.constexpr = (NK + BLOCK - 1) // BLOCK

    offs_q = tl.arange(0, NQ)
    qy = ty * TILE + offs_q // TILE
    qx = tx * TILE + offs_q % TILE
    q_ok = (qy < HP) & (qx < WP)
    q_row = tl.where(q_ok, qy * WP + qx, 0)
    offs_d = tl.arange(0, D)

    q = tl.load(Q + h * s_qh + q_row[:, None] * s_qn + offs_d[None, :], mask=q_ok[:, None], other=0.0)
    m_i = tl.load(LA + h * s_lah + q_row, mask=q_ok, other=0.0)
    l_i = tl.full([NQ], 1.0, dtype=tl.float32)
    acc = tl.load(OA + h * s_oah + q_row[:, None] * s_oan + offs_d[None, :], mask=q_ok[:, None], other=0.0).to(tl.float32)

    # text keys (visible to every query)
    for b in range(NBLK_TEXT):
        offs_k = b * BLOCK + tl.arange(0, BLOCK)
        k_ok = offs_k < T
        kt = tl.load(KT + h * s_tkh + offs_k[None, :] * s_tkn + offs_d[:, None], mask=k_ok[None, :], other=0.0)
        s = tl.dot(q, kt) * sm_scale
        s = tl.where(k_ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        vt = tl.load(VT + h * s_tvh + offs_k[:, None] * s_tvn + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    # same-position window of every cached frame
    for f in range(FC):
        for b in range(NBLK):
            j = b * BLOCK + tl.arange(0, BLOCK)
            j_ok = j < NK
            ky = ty * TILE - R + j // HALO
            kx = tx * TILE - R + j % HALO
            inside = j_ok & (ky >= 0) & (ky < HP) & (kx >= 0) & (kx < WP)
            row = f * N + tl.where(inside, ky * WP + kx, 0)
            near = (tl.abs(qy[:, None] - ky[None, :]) <= R) & (tl.abs(qx[:, None] - kx[None, :]) <= R) & inside[None, :]
            k = tl.load(KR + row[None, :] * s_kn + h * s_kh + offs_d[:, None], mask=inside[None, :], other=0.0)
            s = tl.dot(q, k) * sm_scale
            s = tl.where(near, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            v = tl.load(VR + row[:, None] * s_vn + h * s_vh + offs_d[None, :], mask=inside[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_new

    out = acc / l_i[:, None]
    tl.store(O + h * s_oh + q_row[:, None] * s_on + offs_d[None, :], out.to(O.dtype.element_ty), mask=q_ok[:, None])


def fused_stream_attention(q_v, out_a, lse_a, k_ring, v_ring, k_text, v_text, out, grid, radius: int, tile: int, fc: int):
    """Write the merged video attention into ``out`` (``[1,H,N,D]`` view, may be a slice of a larger buffer).

    q_v, out_a: ``[1,H,N,D]`` (any strides, last stride 1); lse_a ``[1,H,N]`` fp32; k_ring / v_ring ``[F*N,H,D]`` (K already
    rotated); k_text / v_text ``[1,H,T,D]``; fc = number of filled ring slots (0..fc-1 are read).
    """
    _, heads, n, dim = q_v.shape
    hp, wp = grid
    t = k_text.shape[2]
    ty, tx = triton.cdiv(hp, tile), triton.cdiv(wp, tile)
    block = 64
    assert q_v.stride(-1) == 1 and out_a.stride(-1) == 1 and k_ring.stride(-1) == 1 and v_ring.stride(-1) == 1
    assert k_text.stride(-1) == 1 and v_text.stride(-1) == 1 and out.stride(-1) == 1
    _fused_stream_kernel[(ty * tx, heads)](
        q_v, k_ring, v_ring, k_text, v_text, out_a, lse_a, out,
        q_v.stride(1), q_v.stride(2), out_a.stride(1), out_a.stride(2), lse_a.stride(1),
        k_ring.stride(0), k_ring.stride(1), v_ring.stride(0), v_ring.stride(1),
        k_text.stride(1), k_text.stride(2), v_text.stride(1), v_text.stride(2), out.stride(1), out.stride(2),
        dim ** -0.5, fc, n, hp, wp, t, tx,
        R=radius, TILE=tile, D=dim, BLOCK=block, NBLK_TEXT=triton.cdiv(t, block),
        num_warps=4, num_stages=2,
    )
    return out
