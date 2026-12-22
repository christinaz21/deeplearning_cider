# Public release: replaced machine-specific paths with portable defaults.
"""Token-level check of the motion buffer against an appearance-matching oracle (LR RGB).

For each 2x2-LR-pixel token of frame t, an oracle finds the displacement (LR px) minimising SSD of the 8x8 patch
around it against frame t-k (exhaustive search). We compare it with (a) zero motion and (b) the buffer, composed
through the intermediate frames. Tokens are limited to textured ones (oracle is meaningless on flat regions) and
binned by oracle displacement. A prediction 'hits' a window radius r (tokens) if the error is within r tokens.
"""
import os, sys, av, numpy as np, torch, torch.nn.functional as F
D = './data/dove_conditioned_960p_grid_x8/'
name = os.environ.get('VIDEO', 'xess_2026-08-11-17-23-50_2560x1440_rgb')
dev = 'cuda'
T0, T1, STEP = int(os.environ.get('T0', 20)), int(os.environ.get('T1', 120)), int(os.environ.get('STEP', 5))
c = av.open(D + f'videos/LQ-grid-x8/{name}.mkv')
fr = torch.tensor(np.stack([f.to_ndarray(format='rgb24') for _, f in zip(range(T1 + 1), c.decode(video=0))])).float().permute(0, 3, 1, 2).to(dev)
mot = torch.tensor(np.load(D + f'conditions/motion_nn/{name}.npy')[:T1 + 1].astype(np.float32)).to(dev)  # [T,2,H,W] frac of W,H
H, W = fr.shape[-2:]
mot_px = torch.stack([mot[:, 0] * W, mot[:, 1] * H], 1)  # (dx, dy) in LR px, current->previous
print(name, 'frames', len(fr), 'LR', (H, W), 'mean |v| px %.2f' % mot_px.norm(dim=1).mean())

def oracle(cur, prev, R):
    """Per token (60x106) best (dx, dy) in LR px within +-R, cost at best, cost at zero; 8x8 patch, stride 2."""
    costs, offs = [], []
    pad = F.pad(prev[None], (R, R, R, R), mode='replicate')[0]
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            sh = pad[:, R + dy:R + dy + H, R + dx:R + dx + W]
            d = ((cur - sh) ** 2).mean(0, keepdim=True)[None]
            costs.append(F.avg_pool2d(F.pad(d, (3, 3, 3, 3)), 8, stride=2)[0, 0])  # patch centred on token, [H/2,W/2]
            offs.append((dx, dy))
    costs = torch.stack(costs)
    best = costs.argmin(0)
    o = torch.tensor(offs, device=dev, dtype=torch.float32)
    return o[best], costs.min(0).values, costs[offs.index((0, 0))]

def sample(field, pos):  # field [2,h,w] px, pos [N,2] (x,y) in LR px
    g = torch.stack([2 * pos[:, 0] / (W - 1) - 1, 2 * pos[:, 1] / (H - 1) - 1], -1).view(1, -1, 1, 2)
    return F.grid_sample(field[None], g, mode='bilinear', padding_mode='border', align_corners=True)[0, :, :, 0].t()

res = {k: {'oracle': [], 'buf': [], 'tex': []} for k in (1, 2)}
gy, gx = torch.meshgrid(torch.arange(H // 2, device=dev), torch.arange(W // 2, device=dev), indexing='ij')
base = torch.stack([gx.reshape(-1) * 2 + 1.0, gy.reshape(-1) * 2 + 1.0], -1)  # token centres (x, y)
for t in range(T0, T1, STEP):
    for k, R in ((1, 12), (2, 24)):
        o, best, zero = oracle(fr[t], fr[t - k], R)
        pos, pred = base.clone(), torch.zeros_like(base)
        for j in range(k):
            v = sample(mot_px[t - j], pos); pos = pos + v; pred = pred + v
        var = F.avg_pool2d(F.pad(fr[t].mean(0, keepdim=True)[None], (3, 3, 3, 3)), 8, 2)[0, 0]
        var = F.avg_pool2d(F.pad((fr[t].mean(0, keepdim=True)[None] ** 2), (3, 3, 3, 3)), 8, 2)[0, 0] - var ** 2
        r = res[k]
        r['oracle'].append(o.reshape(-1, 2)); r['buf'].append(pred); r['tex'].append(((var > var.median()).reshape(-1)))
for k in (1, 2):
    r = {a: torch.cat(b) for a, b in res[k].items()}
    o, p, tex = r['oracle'], r['buf'], r['tex']
    mag = o.norm(dim=1)
    print(f'\n=== t -> t-{k}  ({int(tex.sum())} textured tokens)')
    print('oracle |d| bin (LR px)      n   | median err px: zero  buffer | hit r=1tok(<=2px): zero buffer | hit r=2tok(<=4px): zero buffer')
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 99)):
        s = tex & (mag >= lo) & (mag < hi)
        if s.sum() < 50: continue
        ez, eb = o[s].abs().amax(1), (o[s] - p[s]).abs().amax(1)  # Chebyshev, like the square window
        print(f'  [{lo:>2},{hi:>2})  {int(s.sum()):>8d} |  {ez.median():6.2f} {eb.median():7.2f}      | {(ez<=2).float().mean():.3f} {(eb<=2).float().mean():.3f}         | {(ez<=4).float().mean():.3f} {(eb<=4).float().mean():.3f}')
    s = tex
    ez, eb = o[s].abs().amax(1), (o[s] - p[s]).abs().amax(1)
    print(f'  all textured: median err zero {ez.median():.2f} buffer {eb.median():.2f}; r2 hit zero {(ez<=4).float().mean():.3f} buffer {(eb<=4).float().mean():.3f}; r1 hit zero {(ez<=2).float().mean():.3f} buffer {(eb<=2).float().mean():.3f}')
    # buffer sign/scale sanity: regress oracle on buffer prediction for large-motion tokens
    big = s & (p.norm(dim=1) > 3)
    if big.sum() > 100:
        a = (o[big] * p[big]).sum() / (p[big] ** 2).sum()
        cos = F.cosine_similarity(o[big], p[big], dim=1).median()
        print(f'  large-buffer tokens ({int(big.sum())}): best scale oracle~a*buffer a={a:.2f}, median cosine {cos:.2f}')
