# Public release: replaced machine-specific paths with portable defaults.
"""Where does ctx2->ctx4 gain in static regions come from? On static pixels (motion buffer 0 over t-4..t) compare
 e(ctx2), e(ctx4), e(mean of ctx2 over t-2..t [oracle temporal smoothing of outputs]), flicker |y_t-y_{t-1}| of GT/ctx2/ctx4,
 and error of ctx2 vs ctx4 split into low-/high-freq (gaussian) components."""
import numpy as np, cv2, sys
D = "./data/dove_conditioned_960p_grid_x8/"; R = "./results/ctxkv4-ref-tokpfproj/"
names = [l.strip().split("/")[-1][:-4] for l in open(D + "splits/val_lq.txt") if l.strip()][:int(sys.argv[1]) if len(sys.argv) > 1 else 3]
def rd(p, a, b):
    c = cv2.VideoCapture(p); o = []; i = 0
    while i < b:
        ok, f = c.read()
        if not ok: break
        if i >= a: o.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
        i += 1
    return np.stack(o)
acc = {}
def add(k, v): acc.setdefault(k, []).append(v)
for n in names:
    a, b = 40, 72
    gt = rd(D + f"videos/HQ/{n}.mkv", a, b); y2 = rd(R + f"ctx2/val/{n}.mkv", a, b); y4 = rd(R + f"ctx4/val/{n}.mkv", a, b)
    mot = np.load(D + f"conditions/motion_nn/{n}.npy", mmap_mode="r")
    for j in range(4, len(gt)):
        t = a + j
        st = np.max([np.abs(np.asarray(mot[s]).astype(np.float32)).max(0) for s in range(t - 4, t + 1)], 0) * 212 < 0.02
        st = cv2.resize(st.astype(np.uint8), (gt.shape[2], gt.shape[1]), interpolation=cv2.INTER_NEAREST).astype(bool)
        if st.sum() < 5000: continue
        m = lambda e: float(e[st].mean())
        sm = (y2[j] + y2[j - 1] + y2[j - 2]) / 3
        add("static frac", st.mean())
        add("mse ctx2", m((y2[j] - gt[j]) ** 2)); add("mse ctx4", m((y4[j] - gt[j]) ** 2)); add("mse mean(ctx2 t-2..t)", m((sm - gt[j]) ** 2))
        add("flicker GT", m((gt[j] - gt[j - 1]) ** 2)); add("flicker ctx2", m((y2[j] - y2[j - 1]) ** 2)); add("flicker ctx4", m((y4[j] - y4[j - 1]) ** 2))
        g = lambda x: cv2.GaussianBlur(x, (0, 0), 4)
        add("mse LF ctx2", m((g(y2[j]) - g(gt[j])) ** 2)); add("mse LF ctx4", m((g(y4[j]) - g(gt[j])) ** 2))
        add("mse HF ctx2", m(((y2[j] - g(y2[j])) - (gt[j] - g(gt[j]))) ** 2)); add("mse HF ctx4", m(((y4[j] - g(y4[j])) - (gt[j] - g(gt[j]))) ** 2))
    print(n, flush=True)
for k, v in acc.items(): print("%-26s %.6f" % (k, np.mean(v)))
