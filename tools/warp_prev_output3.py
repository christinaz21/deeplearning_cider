# Public release: replaced machine-specific paths with portable defaults.
import sys, numpy as np, torch, torch.nn.functional as F, cv2
sys.path.insert(0, "tools"); sys.path.insert(0, ".")
import detail_memory as dm
from finetune.models.dove.warp_input import warp_to_current
R = "./results"
ROOT = "./data/dove_conditioned_960p_grid_x8"
names = [l.strip().split("/")[-1] for l in open(f"{ROOT}/splits/val_lq.txt") if l.strip()]
src = {"ctx0": f"{R}/ctxkv4-control/ctx0/val", "ctx4": f"{R}/ctxkv4-ref-tokpfproj/ctx4/val", "gt": f"{ROOT}/videos/HQ"}
def fr(path, ts):
    cap = cv2.VideoCapture(path); out = {}; i = 0; want = set(ts)
    while i <= max(ts):
        ok, f = cap.read()
        if not ok: break
        if i in want: out[i] = torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None].cuda() / 255
        i += 1
    return out
rows = {}
for name in names:
    base = name.rsplit(".", 1)[0]
    mot = np.load(f"{ROOT}/conditions/motion_nn/{base}.npy", mmap_mode="r")
    ts = list(range(8, 480, 24)); need = sorted(set(ts + [t - 1 for t in ts]))
    fs = {k: fr(f"{p}/{name}", need) for k, p in src.items()}
    for t in ts:
        gt = fs["gt"][t]
        m = torch.from_numpy(np.asarray(mot[t], dtype=np.float32))[None].cuda()
        m = F.interpolate(m, size=gt.shape[-2:], mode="bilinear", align_corners=False)
        h = dm.hf_energy(gt); hf = (h >= torch.quantile(h.flatten(), 0.8)).float()
        def score(k, p):
            se = ((p - gt) ** 2).mean(1, keepdim=True)
            d = rows.setdefault(k, dict(full=[], hf=[]))
            d["full"].append(se.mean().item()); d["hf"].append((se * hf).sum().item() / hf.sum().item())
        for tag in ():
            cur, prev = fs[tag][t], warp_to_current(fs[tag][t - 1], m, gt.shape[-2:])
            score(f"{tag}: current", cur)
            score(f"{tag}: warped previous output only", prev)
            score(f"{tag}: average(current, warped previous)", 0.5 * (cur + prev))
        score("oracle: previous GT, NOT warped", fs["gt"][t - 1])
        score("oracle: warped previous GT frame", warp_to_current(fs["gt"][t - 1], m, gt.shape[-2:]))
    print(name, flush=True)
print(f"\n{'':46s} {'PSNR':>7s} {'HF PSNR':>8s}")
for k, d in rows.items():
    print(f"{k:46s} {dm.psnr(np.mean(d['full'])):7.2f} {dm.psnr(np.mean(d['hf'])):8.2f}")
