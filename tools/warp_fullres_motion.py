# Public release: replaced machine-specific paths with portable defaults.
import sys, zipfile, subprocess, shutil, os, numpy as np, torch, torch.nn.functional as F, cv2
sys.path.insert(0, "tools"); sys.path.insert(0, ".")
import detail_memory as dm
from finetune.models.dove.warp_input import warp_to_current
S = "./data/vel"
R = "./results"; ROOT = "./data/dove_conditioned_960p_grid_x8"
name = "xess_2026-07-31-14-21-20_2560x1440_rgb"; base = name
ts = list(range(8, 480, 24))
need = sorted(set(ts + [t - 1 for t in ts]) | set(ts))
ex = f"{S}/exr"; shutil.rmtree(ex, ignore_errors=True); os.makedirs(ex)
with zipfile.ZipFile(f"{S}/velocity.zip") as z:
    names = {int(os.path.splitext(os.path.basename(n))[0].rsplit("_", 1)[1]): n for n in z.namelist() if os.path.basename(n).startswith("velocity_")}
    print("zip frames", len(names))
    for t in need: z.extract(names[t], ex)
def full_motion(t, scale):  # raw fraction, R,G channels, native -> nearest 1696x960 (optionally 8x8 centers)
    p = os.path.join(ex, names[t])
    vf = "scale=1696:960:flags=neighbor" + (",scale=212:120:flags=neighbor" if scale == "lr" else "")
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", p, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gbrapf32le", "-"])
    h, w = (120, 212) if scale == "lr" else (960, 1696)
    a = np.frombuffer(raw, dtype="<f4").reshape(4, h, w)  # planar g,b,r,a
    return torch.from_numpy(np.stack([a[2], a[0]]).copy())[None].cuda()  # (R,G) = (x,y)
def fr(path, tss):
    cap = cv2.VideoCapture(path); out = {}; i = 0; want = set(tss)
    while i <= max(tss):
        ok, f = cap.read()
        if not ok: break
        if i in want: out[i] = torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None].cuda() / 255
        i += 1
    return out
src = {"ctx0": f"{R}/ctxkv4-control/ctx0/val/{name}.mkv", "ctx4": f"{R}/ctxkv4-ref-tokpfproj/ctx4/val/{name}.mkv", "gt": f"{ROOT}/videos/HQ/{name}.mkv"}
fs = {k: fr(p, need) for k, p in src.items()}
rows = {}
def score(k, p, gt, hf):
    se = ((p - gt) ** 2).mean(1, keepdim=True); d = rows.setdefault(k, dict(full=[], hf=[]))
    d["full"].append(se.mean().item()); d["hf"].append((se * hf).sum().item() / hf.sum().item())
for t in ts:
    gt = fs["gt"][t]; h = dm.hf_energy(gt); hf = (h >= torch.quantile(h.flatten(), 0.8)).float()
    mots = {"8x8-block motion": F.interpolate(full_motion(t, "lr"), size=gt.shape[-2:], mode="nearest"), "full-res motion": full_motion(t, "hr")}
    score("ctx0: current", fs["ctx0"][t], gt, hf); score("ctx4: current", fs["ctx4"][t], gt, hf)
    score("oracle: previous GT, not warped", fs["gt"][t - 1], gt, hf)
    for mk, m in mots.items():
        score(f"oracle: previous GT warped, {mk}", warp_to_current(fs["gt"][t - 1], m, gt.shape[-2:]), gt, hf)
        score(f"ctx0: warped previous output, {mk}", warp_to_current(fs["ctx0"][t - 1], m, gt.shape[-2:]), gt, hf)
print(f"{'':56s} {'PSNR':>7s} {'HF PSNR':>8s}")
for k, d in rows.items(): print(f"{k:56s} {dm.psnr(np.mean(d['full'])):7.2f} {dm.psnr(np.mean(d['hf'])):8.2f}")
