# Public release: replaced machine-specific paths with portable defaults.
"""Per-frame-index PSNR gap (stream - causal window) averaged over the 7 val videos."""
import cv2, numpy as np
R='results/sparse-ctx/'; D='./data/dove_conditioned_960p_grid_x8/videos/HQ/'
vids=[('xess_2026-08-11-17-23-50_2560x1440_rgb','stream-r4-dense','causalloc-local-r4')]+[(v,'mv-stream-dense','mv-causloc-local-r4') for v in
 ['xess_2026-07-31-%s_2560x1440_rgb'%s for s in ['17-39-11','14-21-20','15-12-56','16-03-30','18-41-28','15-36-09']]]
def rd(p):
    c=cv2.VideoCapture(p)
    while True:
        ok,f=c.read()
        if not ok: return
        yield f.astype(np.float32)
gaps=[]
for v,s,w in vids:
    g=[]
    for a,b,t in zip(rd(f'{R}{s}/ctx8/val/{v}.mkv'),rd(f'{R}{w}/ctx8/val/{v}.mkv'),rd(D+v+'.mkv')):
        p=lambda x:10*np.log10(255**2/((x-t)**2).mean())
        g.append(p(a)-p(b))
    gaps.append(g)
n=min(map(len,gaps)); G=np.array([g[:n] for g in gaps])
print(n,'frames; mean gap (stream-window) dB by frame index, over',len(G),'videos')
for lo in list(range(0,16,1))+list(range(16,n,8)):
    hi=lo+1 if lo<16 else min(lo+8,n)
    print(f'{lo:3d}-{hi-1:3d}  {G[:,lo:hi].mean():+.3f}   per-video min/max {G[:,lo:hi].mean(1).min():+.3f}/{G[:,lo:hi].mean(1).max():+.3f}')
