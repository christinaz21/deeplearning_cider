# Public release: replaced machine-specific paths with portable defaults.
"""PSNR/LPIPS/DISTS on frames 8-71 for the older tokpf-proj val runs (480-frame outputs, ctx2/ctx4) on all 7 val videos."""
import os, cv2, numpy as np, torch, pyiqa
from PIL import Image
from torchvision.transforms.functional import to_tensor
R='results/'; GT='./data/dove_conditioned_960p_grid_x8/videos/HQ/'
vids=sorted(f[:-4] for f in os.listdir(R+'ctxkv4-ref-tokpfproj/ctx4/val') if f.endswith('.mkv'))
cfg={'tokpf-vae-ctx2':R+'s2-lora-x8-depth-motion-nn-tokpf-pfl/ctx2/val','tokpf-vae-ctx4':R+'s2-lora-x8-depth-motion-nn-tokpf-pfl/ctx4/val','tokpfproj-ctx2':R+'ctxkv4-ref-tokpfproj/ctx2/val','tokpfproj-ctx4':R+'ctxkv4-ref-tokpfproj/ctx4/val'}
S,E=8,72; m={k:pyiqa.create_metric(k).to('cuda').eval() for k in('lpips','dists')}
def fr(p):
    c=cv2.VideoCapture(p); i=0
    while i<E:
        ok,f=c.read()
        if not ok: break
        if i>=S: yield cv2.cvtColor(f,cv2.COLOR_BGR2RGB)
        i+=1
out={}
with torch.no_grad():
    for v in vids:
        for k,d in cfg.items():
            ps,lp,di=[],[],[]
            for p,g in zip(fr(f'{d}/{v}.mkv'),fr(GT+v+'.mkv')):
                ps.append(10*np.log10(255**2/((p.astype(np.float32)-g.astype(np.float32))**2).mean()))
                a,b=[to_tensor(Image.fromarray(x))[None].cuda() for x in (p,g)]
                lp.append(m['lpips'](a,b).item()); di.append(m['dists'](a,b).item())
            out[(v,k)]=(np.mean(ps),np.mean(lp),np.mean(di))
    print('video', *cfg)
    for v in vids: print(v[6:-12], *[f'{out[(v,k)][0]:.3f}/{out[(v,k)][1]:.4f}/{out[(v,k)][2]:.4f}' for k in cfg])
    for k in cfg: print('MEAN',k,*[f'{np.mean([out[(v,k)][i] for v in vids]):.4f}' for i in range(3)])
