# Public release: replaced machine-specific paths with portable defaults.
"""PSNR / LPIPS / DISTS (frames 8-71) per val video for: original dense bidirectional, causal window + local r4, cached stream.
Video xess_2026-08-11-17-23-50 uses the earlier runs; the other six use results/sparse-ctx/mv-*."""
import os, sys, cv2, numpy as np, torch, pyiqa
from PIL import Image
from torchvision.transforms.functional import to_tensor
R = 'results/sparse-ctx/'; GT = './data/dove_conditioned_960p_grid_x8/videos/HQ/'
V1 = 'xess_2026-08-11-17-23-50_2560x1440_rgb'
others = open('queue_multi_val.sh').read().split('VIDEO_NAMES="')[1].split('"')[0].split()
cfgs = {'dense-bidir': ('c8-dense', 'mv-dense-dense'), 'causal+local(win)': ('causalloc-local-r4', 'mv-causloc-local-r4'), 'STREAM': ('stream-r4-dense', 'mv-stream-dense'),
        'STREAM-band': ('band300-stream-dense', 'mvb-stream-dense'),
        'STREAM-band600': ('band2_600-stream-dense', 'mvb2-stream-dense'),
        'STREAM-band1000': ('band3_1000-stream-dense', 'mvb3-stream-dense')}
START, END = 8, 72; dev = 'cuda'
models = {m: pyiqa.create_metric(m).to(dev).eval() for m in ('lpips', 'dists')}
def frames(p):
    cap = cv2.VideoCapture(p); i = 0
    while i < END:
        ok, f = cap.read()
        if not ok: break
        if i >= START: yield cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
res = {}
with torch.no_grad():
    for v in [V1] + others:
        for label, (old, new) in cfgs.items():
            path = f'{R}{old if v == V1 else new}/ctx8/val/{v}.mkv'
            if not os.path.isfile(path) or os.path.getsize(path) == 0: continue
            ps, lp, di = [], [], []
            for p, g in zip(frames(path), frames(GT + v + '.mkv')):
                ps.append(10 * np.log10(255 ** 2 / ((p.astype(np.float32) - g.astype(np.float32)) ** 2).mean()))
                pt, gt = to_tensor(Image.fromarray(p))[None].to(dev), to_tensor(Image.fromarray(g))[None].to(dev)
                lp.append(models['lpips'](pt, gt).item()); di.append(models['dists'](pt, gt).item())
            res[(v, label)] = (np.mean(ps), np.mean(lp), np.mean(di), len(ps))
labels = list(cfgs)
print(f'frames {START}-{END - 1}; PSNR (higher better) / LPIPS / DISTS (lower better)')
labels_all = labels
print(f"{'video':26s} " + ' | '.join(f'{l:^26s}' for l in labels) + ' | stream-win PSNR  LPIPS')
for v in [V1] + others:
    row = [res.get((v, l)) for l in labels]
    cells = ' | '.join(f'{r[0]:7.3f} {r[1]:.4f} {r[2]:.4f}' if r else f"{'-':^26s}" for r in row)
    gap = f'   {row[2][0] - row[1][0]:+.3f}  {row[2][1] - row[1][1]:+.4f}' if row[1] and row[2] else ''
    print(f'{v[6:-12]:26s} {cells} |{gap}')
labels = [l for l in labels if l not in ('dense-bidir', 'STREAM-band600', 'STREAM-band1000') or all((v, l) in res for v in [V1] + others)]  # drop dense until it is complete
done = [v for v in [V1] + others if all((v, l) in res for l in labels)]
if done:
    print(f'\nmean over {len(done)} videos with all three configs:')
    for i, name in enumerate(('PSNR', 'LPIPS', 'DISTS')):
        print(f'  {name:6s} ' + '  '.join(f'{l}={np.mean([res[(v, l)][i] for v in done]):.4f}' for l in labels))
    g = lambda i, a, b: np.mean([res[(v, a)][i] - res[(v, b)][i] for v in done])
    print(f'  stream - causal+local(win): PSNR {g(0, "STREAM", "causal+local(win)"):+.3f}  LPIPS {g(1, "STREAM", "causal+local(win)"):+.4f}')
    if 'STREAM-band' in labels:
        print(f'  band-stream - causal+local(win): PSNR {g(0, "STREAM-band", "causal+local(win)"):+.3f}  LPIPS {g(1, "STREAM-band", "causal+local(win)"):+.4f}')
        print(f'  band-stream - old stream       : PSNR {g(0, "STREAM-band", "STREAM"):+.3f}  LPIPS {g(1, "STREAM-band", "STREAM"):+.4f}')
    if 'STREAM-band600' in labels:
        print(f'  band600-stream - causal+local(win): PSNR {g(0, "STREAM-band600", "causal+local(win)"):+.3f}  LPIPS {g(1, "STREAM-band600", "causal+local(win)"):+.4f}')
        print(f'  band600-stream - band300-stream  : PSNR {g(0, "STREAM-band600", "STREAM-band"):+.3f}  LPIPS {g(1, "STREAM-band600", "STREAM-band"):+.4f}')
    if 'STREAM-band1000' in labels:
        for ref in ('STREAM-band600', 'causal+local(win)', 'dense-bidir'):
            if ref in labels: print(f'  band1000-stream - {ref}: PSNR {g(0, "STREAM-band1000", ref):+.3f}  LPIPS {g(1, "STREAM-band1000", ref):+.4f}  DISTS {g(2, "STREAM-band1000", ref):+.4f}')
    if 'dense-bidir' in labels:
        print(f'  stream - dense-bidir     : PSNR {g(0, "STREAM", "dense-bidir"):+.3f}  LPIPS {g(1, "STREAM", "dense-bidir"):+.4f}')
