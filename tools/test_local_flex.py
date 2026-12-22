"""Correctness + micro-benchmark of the FlexAttention local pattern vs dense-mask SDPA / full SDPA."""
import sys, time, torch, torch.nn.functional as F
from finetune.models.dove.sparse_ctx import local_block_mask, flex_local_attention, local_tiled_attention
dev = 'cuda'

def dense_mask(frames, grid, text_len, r, queries, causal=False):
    hp, wp = grid; n = hp * wp; L = text_len + frames * n
    qi = torch.arange(L, device=dev)[:, None]; ki = torch.arange(L, device=dev)[None]
    qv, kv = qi - text_len, ki - text_len
    fq, fk, pq, pk = qv // n, kv // n, qv % n, kv % n
    near = ((pq // wp - pk // wp).abs() <= r) & ((pq % wp - pk % wp).abs() <= r)
    if causal:  # frame f: text, own frame, window of earlier frames; text queries see text only
        return torch.where(qi < text_len, ki < text_len, (ki < text_len) | (fq == fk) | ((fk < fq) & near))
    loc = (ki < text_len) | (fq == fk) | near
    if queries == 'newest': loc = loc | (qi < text_len + (frames - 1) * n)
    return (qi < text_len) | loc

def check(frames, grid, text_len, r, queries, H=4, D=64):
    L = text_len + frames * grid[0] * grid[1]
    q, k, v = (torch.randn(1, H, L, D, device=dev, dtype=torch.bfloat16) for _ in range(3))
    bm = local_block_mask(frames, grid, text_len, r, queries, dev)
    out = flex_local_attention(q, k, v, bm)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask(frames, grid, text_len, r, queries))
    err = (out.float() - ref.float()).abs().max().item()
    print(f'check frames={frames} grid={grid} r={r} {queries:6s} L={L}: max abs err {err:.4f}  sparsity {bm.sparsity():.1f}%')
    assert err < 0.05, err

def check_tiled(frames, grid, text_len, r, H=4, D=64, tile=4, causal=False):
    L = text_len + frames * grid[0] * grid[1]
    q, k, v = (torch.randn(1, H, L, D, device=dev, dtype=torch.bfloat16) for _ in range(3))
    out = local_tiled_attention(q, k, v, frames, grid, text_len, r, tile, causal)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask(frames, grid, text_len, r, 'all', causal))
    err = (out.float() - ref.float()).abs().max().item()
    print(f'tiled check frames={frames} grid={grid} r={r} causal={causal}: max abs err {err:.4f}')
    assert err < 0.05, err

if sys.argv[1] == 'checktiled':
    check_tiled(3, (16, 24), 226, 2); check_tiled(9, (16, 16), 226, 1); check_tiled(4, (24, 32), 226, 3)
    check_tiled(9, (16, 24), 226, 4, tile=4); check_tiled(3, (16, 24), 226, 2, tile=8)
    check_tiled(3, (16, 24), 226, 2, causal=True); check_tiled(9, (16, 16), 226, 1, causal=True); check_tiled(9, (16, 24), 226, 4, tile=8, causal=True)
elif sys.argv[1] == 'benchtiled':
    frames, r = int(sys.argv[2]), int(sys.argv[3]); tl = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    grid, text_len, H, D = (64, 112), 226, 48, 64
    L = text_len + frames * grid[0] * grid[1]
    q, k, v = (torch.randn(1, H, L, D, device=dev, dtype=torch.bfloat16) for _ in range(3))
    def t(fn, it=5):
        fn(); torch.cuda.synchronize(); s = time.time()
        for _ in range(it): fn()
        torch.cuda.synchronize(); return (time.time() - s) / it * 1000
    full = t(lambda: F.scaled_dot_product_attention(q, k, v))
    loc = t(lambda: local_tiled_attention(q, k, v, frames, grid, text_len, r, tl))
    print(f'TILED tile={tl} frames={frames} r={r}: L={L} full SDPA {full:.1f} ms | tiled local {loc:.1f} ms | speedup {full/loc:.2f}x | peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB')
elif sys.argv[1] == 'check':
    for q in ('newest', 'all'):
        check(3, (16, 28), 226, 2, q); check(9, (12, 20), 226, 1, q)
else:
    frames, r, queries = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    grid, text_len, H, D = (64, 112), 226, 48, 64
    L = text_len + frames * grid[0] * grid[1]
    q, k, v = (torch.randn(1, H, L, D, device=dev, dtype=torch.bfloat16) for _ in range(3))
    bm = local_block_mask(frames, grid, text_len, r, queries, dev)
    def t(fn, it=5):
        fn(); torch.cuda.synchronize(); s = time.time()
        for _ in range(it): fn()
        torch.cuda.synchronize(); return (time.time() - s) / it * 1000
    full = t(lambda: F.scaled_dot_product_attention(q, k, v))
    loc = t(lambda: flex_local_attention(q, k, v, bm))
    print(f'frames={frames} r={r} {queries}: L={L} full SDPA {full:.1f} ms | flex local {loc:.1f} ms | speedup {full/loc:.2f}x | block sparsity {bm.sparsity():.1f}%')
