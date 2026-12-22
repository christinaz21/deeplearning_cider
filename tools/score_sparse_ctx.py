# Public release: replaced machine-specific paths with portable defaults.
"""PSNR of sparse-ctx variants vs HQ over the frames each run wrote; also PSNR on moving pixels (motion > 2 LR px)."""
import sys, av, numpy as np, torch, torch.nn.functional as F
import os
D = os.environ.get('DATA_ROOT', './data/dove_conditioned_960p_grid_x8').rstrip('/') + '/'
name = os.environ.get('VIDEO', 'xess_2026-07-31-16-03-30_2560x1440_rgb')
def frames(path, n):
    c = av.open(path); out = []
    for i, f in zip(range(n), c.decode(video=0)): out.append(f.to_ndarray(format='rgb24'))
    return np.stack(out)
runs = dict(a.split('=') for a in sys.argv[1:])
preds = {k: frames(f'{v}/{name}.mkv', 120) for k, v in runs.items()}
n = min(min(len(p) for p in preds.values()), int(os.environ.get('END', 10**9)))
gt = frames(D + f'videos/HQ/{name}.mkv', n)
mot = np.load(D + f'conditions/motion_nn/{name}.npy')[:n].astype(np.float32)
mag = np.sqrt((mot[:, 0] * 212) ** 2 + (mot[:, 1] * 120) ** 2)  # LR px
m = F.interpolate((torch.tensor(mag)[:, None] > 2).float(), size=gt.shape[1:3], mode='nearest')[:, 0].numpy() > 0.5
def psnr(a, b, w=None):
    e = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(-1)
    e = (e[w].mean() if w.any() else np.nan) if w is not None else e.mean()
    return 10 * np.log10(255 ** 2 / e)
START = int(os.environ.get('START', 0))
print(f'{n} frames (scoring from {START}), moving frac {m.mean():.3f}')
for k, p in preds.items():
    allp = np.mean([psnr(p[i], gt[i]) for i in range(START, n)])
    mv = [i for i in range(START, n) if m[i].sum() > 0]
    movp = np.nanmean([psnr(p[i], gt[i], m[i]) for i in mv])
    stat = np.nanmean([psnr(p[i], gt[i], ~m[i]) for i in mv])
    print(f'{k:10s} PSNR all {allp:.3f}  moving {movp:.3f}  static {stat:.3f}')
