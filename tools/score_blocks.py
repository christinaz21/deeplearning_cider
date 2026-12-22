# Public release: replaced machine-specific paths with portable defaults.
"""Per-block PSNR over a long video for several configs (frame-by-frame decode, low RAM), plus pairwise differences.
Usage: VIDEO=<stem> BLOCK=40 python tools/score_blocks.py name=<dir> ...   (first config is the 'A' of the A-B column)"""
import os, sys, cv2, numpy as np
D = './data/dove_conditioned_960p_grid_x8/videos/HQ/'
name = os.environ.get('VIDEO', 'xess_2026-08-11-17-23-50_2560x1440_rgb'); BLOCK = int(os.environ.get('BLOCK', 40))
def reader(p):
    cap = cv2.VideoCapture(p)
    while True:
        ok, f = cap.read()
        if not ok: return
        yield f
cfgs = [a.split('=', 1) for a in sys.argv[1:]]
psnr = {}
for label, path in cfgs:
    vals = []
    for p, g in zip(reader(f'{path}/{name}.mkv'), reader(D + name + '.mkv')):
        e = ((p.astype(np.float32) - g.astype(np.float32)) ** 2).mean()
        vals.append(10 * np.log10(255 ** 2 / e))
    psnr[label] = np.array(vals)
n = min(len(v) for v in psnr.values())
labels = [c[0] for c in cfgs]
print(f'{n} frames, blocks of {BLOCK}; PSNR dB per block')
print(f"{'frames':>10s} " + ' '.join(f'{l:>14s}' for l in labels) + ('   A-B' if len(labels) == 2 else ''))
for lo in range(0, n, BLOCK):
    hi = min(lo + BLOCK, n)
    row = [psnr[l][lo:hi].mean() for l in labels]
    print(f'{lo:4d}-{hi - 1:4d}  ' + ' '.join(f'{r:14.3f}' for r in row) + (f'   {row[0] - row[1]:+.3f}' if len(row) == 2 else ''))
print('overall   ' + ' '.join(f'{psnr[l][:n].mean():14.3f}' for l in labels))
