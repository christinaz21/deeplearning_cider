"""Check the fused Triton stream attention against (a) the gather/bias/merge path and (b) brute-force masked SDPA."""
import sys, math, torch, torch.nn.functional as F
sys.path.insert(0, "."); 
import finetune.models.dove.frame_stream as fs

def make(hp, wp, H=24, D=64, T=226, F_=8, radius=4, tile=8, fc=8, dt=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed); dev = "cuda"
    n = hp * wp
    rope = (torch.ones((F_ + 1) * n, 1, D, device=dev), torch.zeros((F_ + 1) * n, 1, D, device=dev))  # identity RoPE
    cache = fs.FrameKVCache(1, F_, H, (hp, wp), D, T, dev, dt, rope, radius, tile)
    cache.k.normal_(generator=g); cache.v.normal_(generator=g); cache.count = fc
    r = lambda *s: torch.randn(*s, device=dev, dtype=dt, generator=g)
    q, k, v = r(1, H, T + n, D), r(1, H, T + n, D), r(1, H, T + n, D)
    return cache, q, k, v

def brute(cache, q, k, v, fc):
    H, n, D, T = cache.heads, cache.n, cache.dim, cache.text_len
    hp, wp, R = cache.grid[0], cache.grid[1], cache.radius
    kr = cache.rotated_k(0).view(cache.max_frames, n, H, D)[:fc]; vr = cache.v[0][:fc]
    qy = torch.arange(hp, device=q.device).repeat_interleave(wp); qx = torch.arange(wp, device=q.device).repeat(hp)
    near = ((qy[:, None] - qy[None]).abs() <= R) & ((qx[:, None] - qx[None]).abs() <= R)  # [n,n] same-position window
    keys = torch.cat([k[:, :, :T], kr.permute(2, 0, 1, 3).reshape(1, H, fc * n, D), k[:, :, T:]], 2)
    vals = torch.cat([v[:, :, :T], vr.permute(2, 0, 1, 3).reshape(1, H, fc * n, D), v[:, :, T:]], 2)
    mask = torch.cat([torch.ones(n, T, dtype=torch.bool, device=q.device), near.repeat(1, fc), torch.ones(n, n, dtype=torch.bool, device=q.device)], 1)
    vid = F.scaled_dot_product_attention(q[:, :, T:], keys, vals, attn_mask=mask)
    txt = F.scaled_dot_product_attention(q[:, :, :T], k[:, :, :T], v[:, :, :T])
    return torch.cat([txt, vid], 2)

@torch.inference_mode()
def run(hp, wp, fc, tile=8, ref="both"):
    cache, q, k, v = make(hp, wp, fc=fc, tile=tile)
    fs._FUSED = True; fused = fs.stream_frame_attention(q, k, v, cache.text_len, cache, 0)
    out = {}
    bf = brute(cache, q, k, v, fc); out["brute"] = (fused.float() - bf.float()).abs().max().item()
    if hp % tile == 0 and wp % tile == 0:
        fs._FUSED = False; old = fs.stream_frame_attention(q, k, v, cache.text_len, cache, 0)
        out["old"] = (fused.float() - old.float()).abs().max().item(); out["old_vs_brute"] = (old.float() - bf.float()).abs().max().item()
    print(f"grid {hp}x{wp} fc={fc} tile={tile}:", {a: round(b, 4) for a, b in out.items()})

if __name__ == "__main__":
    for hp, wp, fc in [(16, 24, 3), (32, 40, 8), (20, 30, 8), (60, 106, 8)]:
        run(hp, wp, fc)
