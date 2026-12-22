# Public release: replaced machine-specific paths with portable defaults.
"""PSNR / LPIPS / DISTS (frames 8-71) per val video for stock-VAE vs fine-tuned-TAE stream outputs.
Usage: python tools/score_tae_multi.py results/tae-stream-local-ck1000   (expects <root>/{stock,taeft}/ctx8/val/<stem>.mkv)"""
import os, sys, cv2, numpy as np, torch, pyiqa
from PIL import Image
from torchvision.transforms.functional import to_tensor

root = sys.argv[1]
GT = os.environ.get('DATA_ROOT', './data/dove_conditioned_960p_grid_x8').rstrip('/') + '/videos/HQ/'
variants = ['stock', 'taeft']
START, END, dev = 8, 72, 'cuda'
models = {m: pyiqa.create_metric(m).to(dev).eval() for m in ('lpips', 'dists')}


def frames(p):
    cap = cv2.VideoCapture(p); i = 0
    while i < END:
        ok, f = cap.read()
        if not ok: break
        if i >= START: yield cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


stems = sorted(f[:-4] for f in os.listdir(f'{root}/stock/ctx8/val') if f.endswith('.mkv'))
res = {}
with torch.no_grad():
    for v in stems:
        for var in variants:
            path = f'{root}/{var}/ctx8/val/{v}.mkv'
            if not os.path.isfile(path) or os.path.getsize(path) == 0: continue
            ps, lp, di = [], [], []
            for p, g in zip(frames(path), frames(GT + v + '.mkv')):
                ps.append(10 * np.log10(255 ** 2 / ((p.astype(np.float32) - g.astype(np.float32)) ** 2).mean()))
                pt, gt = to_tensor(Image.fromarray(p))[None].to(dev), to_tensor(Image.fromarray(g))[None].to(dev)
                lp.append(models['lpips'](pt, gt).item()); di.append(models['dists'](pt, gt).item())
            res[(v, var)] = (np.mean(ps), np.mean(lp), np.mean(di), len(ps))
print(f'frames {START}-{END - 1}; PSNR (higher better) / LPIPS / DISTS (lower better); {root}')
print(f"{'video':26s} {'stock PSNR LPIPS DISTS':^26s} | {'taeft PSNR LPIPS DISTS':^26s} | {'taeft - stock':^26s}")
done = [v for v in stems if all((v, k) in res for k in variants)]
for v in done:
    a, b = res[(v, 'stock')], res[(v, 'taeft')]
    print(f'{v[6:-12]:26s} {a[0]:7.3f} {a[1]:.4f} {a[2]:.4f} | {b[0]:7.3f} {b[1]:.4f} {b[2]:.4f} | {b[0]-a[0]:+7.3f} {b[1]-a[1]:+.4f} {b[2]-a[2]:+.4f}')
if done:
    m = lambda var, i: np.mean([res[(v, var)][i] for v in done])
    print(f"{'MEAN (%d videos)' % len(done):26s} {m('stock',0):7.3f} {m('stock',1):.4f} {m('stock',2):.4f} | {m('taeft',0):7.3f} {m('taeft',1):.4f} {m('taeft',2):.4f} | "
          f"{m('taeft',0)-m('stock',0):+7.3f} {m('taeft',1)-m('stock',1):+.4f} {m('taeft',2)-m('stock',2):+.4f}")
    worst = min(done, key=lambda v: res[(v, 'taeft')][0] - res[(v, 'stock')][0])
    print(f"worst PSNR delta: {worst[6:-12]} {res[(worst, 'taeft')][0] - res[(worst, 'stock')][0]:+.3f} dB")
