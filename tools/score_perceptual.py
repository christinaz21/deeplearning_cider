# Public release: replaced machine-specific paths with portable defaults.
"""LPIPS / DISTS (pyiqa, same implementation as eval_metrics.py) on frames START..END-1 of one video, per config.
Usage: VIDEO=<stem> START=8 END=72 python tools/score_perceptual.py name=<dir with <stem>.mkv> ...  (METRICS=lpips,dists)"""
import os, sys, cv2, numpy as np, torch, pyiqa
from PIL import Image
from torchvision.transforms.functional import to_tensor
D = os.environ.get('DATA_ROOT', './data/dove_conditioned_960p_grid_x8').rstrip('/') + '/videos/HQ/'
name = os.environ.get('VIDEO', 'xess_2026-08-11-17-23-50_2560x1440_rgb')
START, END = int(os.environ.get('START', 0)), int(os.environ.get('END', 10**9))
metrics = os.environ.get('METRICS', 'lpips,dists').split(',')
dev = 'cuda'
models = {m: pyiqa.create_metric(m).to(dev).eval() for m in metrics}
def frames(path):
    cap = cv2.VideoCapture(path); i = 0
    while i < END:
        ok, f = cap.read()
        if not ok: break
        if i >= START: yield to_tensor(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        i += 1
    cap.release()
print(f'{name}, frames {START}-{END - 1} (lower is better)')
print(f"{'config':30s} " + ' '.join(f'{m:>8s}' for m in metrics) + '   n')
with torch.no_grad():
    for arg in sys.argv[1:]:
        label, path = arg.split('=', 1)
        vals = {m: [] for m in metrics}
        for p, g in zip(frames(f'{path}/{name}.mkv'), frames(D + name + '.mkv')):
            p, g = p[None].to(dev), g[None].to(dev)
            for m, model in models.items(): vals[m].append(model(p, g).item())
        n = len(vals[metrics[0]])
        print(f'{label:30s} ' + ' '.join(f'{np.mean(vals[m]):8.4f}' for m in metrics) + f'  {n}', flush=True)
