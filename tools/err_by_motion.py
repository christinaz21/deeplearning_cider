# Public release: replaced machine-specific paths with portable defaults.
"""Where does the model's error sit relative to motion? Buckets pixel MSE by motion magnitude (LR tokens/frame)."""
import sys, glob, numpy as np, av, torch, torch.nn.functional as F
D = "./data/dove_conditioned_960p_grid_x8"
run = sys.argv[1]; S, N = 8, 64
edges = [0, 0.25, 1, 2, 4, 1e9]; names = ["<.25", ".25-1", "1-2", "2-4", ">4"]
def rd(p, s, n):
    c = av.open(p); o = []
    for i, f in enumerate(c.decode(video=0)):
        if i < s: continue
        o.append(f.to_ndarray(format="rgb24"))
        if len(o) >= n: break
    c.close(); return np.stack(o)
tot = np.zeros(5); cnt = np.zeros(5); allv = []
for p in sorted(glob.glob(f"{run}/ctx8/val/*.mkv")):
    v = p.split("/")[-1][:-4]
    out = rd(p, S, N); hq = rd(f"{D}/videos/HQ/{v}.mkv", S, N)
    m = np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[S:S + N].astype(np.float32)
    mag = torch.from_numpy(np.maximum(np.abs(m[:, 0]) * 212, np.abs(m[:, 1]) * 120) / 2)  # tokens/frame
    mag = F.interpolate(mag[:, None], size=out.shape[1:3], mode="nearest")[:, 0].numpy()
    h = min(out.shape[1], hq.shape[1]); w = min(out.shape[2], hq.shape[2])
    e = ((out[:, :h, :w].astype(np.float32) - hq[:, :h, :w].astype(np.float32)) ** 2).mean(-1); mg = mag[:, :h, :w]
    row = []
    for i in range(5):
        k = (mg >= edges[i]) & (mg < edges[i + 1]); tot[i] += e[k].sum(); cnt[i] += k.sum(); row.append(f"{100*k.mean():4.0f}%")
    print(v[-30:-13], "pixel share by bucket:", row)
print("bucket      pixel%   mean MSE   error share")
for i in range(5): print(f"{names[i]:8s} {100*cnt[i]/cnt.sum():7.1f}% {tot[i]/max(cnt[i],1):10.1f} {100*tot[i]/tot.sum():9.1f}%")
