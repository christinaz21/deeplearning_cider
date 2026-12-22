# Public release: replaced machine-specific paths with portable defaults.
"""Paired analysis of the depth/motion ablation outputs (same student, branches dropped at inference).
Per video: mean PSNR delta (full - variant), % frames improved; bootstrap 95% CI over frames pooled across videos; where the MSE gain sits
(moving vs static px, depth-edge vs flat px)."""
import sys, numpy as np, torch, torch.nn.functional as F, av
sys.path.insert(0, "./tools"); sys.path.insert(0, ".")
import train_decoder_student as T
R = "./results"; D = T.DATA
V = {"full": f"{R}/tae-cont5000/ctx8/val", "nodepth": f"{R}/abl-cond/nodepth/ctx8/val", "nomotion": f"{R}/abl-cond/nomotion/ctx8/val", "none": f"{R}/abl-cond/none/ctx8/val"}
vids = sorted(p.stem for p in __import__("pathlib").Path(V["full"]).glob("*.mkv"))
def rd(p, a, b):
    c = av.open(p); o = []
    for i, f in enumerate(c.decode(video=0)):
        if i >= b: break
        if i >= a: o.append(f.to_ndarray(format="rgb24"))
    return torch.from_numpy(np.stack(o)).cuda().float().permute(0, 3, 1, 2) / 255
psnr = lambda a, b: (10 * torch.log10(1 / ((a - b) ** 2).mean((1, 2, 3)))).cpu().numpy()
per = {k: {} for k in ["nodepth", "nomotion", "none"]}; frames = {k: [] for k in per}; region = {k: {} for k in per}
for v in vids:
    gt = rd(f"{D}/videos/HQ/{v}.mkv", 8, 72); out = {k: rd(f"{p}/{v}.mkv", 8, 72) for k, p in V.items()}
    n = min(len(gt), *[len(o) for o in out.values()]); gt = gt[:n]
    mo = torch.from_numpy(np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mask := None) if False else np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[8:8 + n].astype(np.float32)).cuda()
    dp = torch.from_numpy(np.load(f"{D}/conditions/depth/{v}.npy", mmap_mode="r")[8:8 + n].astype(np.float32)).cuda()
    mo = F.interpolate(mo, size=gt.shape[-2:], mode="nearest").abs().amax(1, keepdim=True); dp = F.interpolate(dp, size=gt.shape[-2:], mode="bilinear", align_corners=False)
    gx = (dp[..., :, 1:] - dp[..., :, :-1]).abs() / dp[..., :, 1:].clamp_min(1e-6); gy = (dp[..., 1:, :] - dp[..., :-1, :]).abs() / dp[..., 1:, :].clamp_min(1e-6)
    ge = torch.zeros_like(dp); ge[..., :, 1:] += gx; ge[..., 1:, :] += gy; edge = F.max_pool2d((ge > 0.02).float(), 9, 1, 4) > 0
    moving = mo > 2e-3
    pf = psnr(out["full"][:n], gt)
    e_full = ((out["full"][:n] - gt) ** 2).mean(1, keepdim=True)
    for k in per:
        d = pf - psnr(out[k][:n], gt); per[k][v] = d; frames[k].append(d)
        e_k = ((out[k][:n] - gt) ** 2).mean(1, keepdim=True); gain = (e_k - e_full)  # >0: full better
        for name, m in [("moving", moving), ("static", ~moving), ("near depth edge", edge), ("flat depth", ~edge)]:
            region[k].setdefault(name, []).append((gain[m].sum() / e_k.sum()).item() * 100 if m.any() else 0.0)
rng = np.random.default_rng(0)
print("PSNR delta = full - variant (positive: depth/motion help). 7 val videos, frames 8-71")
print(f"{'variant':10s} " + " ".join(f"{v[5:15]:>10s}" for v in vids) + "   mean  frames-improved   95% CI (bootstrap over frames)")
for k in per:
    allf = np.concatenate(frames[k]); bs = [rng.choice(allf, len(allf)).mean() for _ in range(2000)]
    print(f"{k:10s} " + " ".join(f"{per[k][v].mean():+10.3f}" for v in vids) + f"  {allf.mean():+.3f}  {100*(allf>0).mean():5.1f}%  [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
print("\nwhere the gain sits (MSE reduction as % of the variant's total MSE, by region; mean over videos)")
for k in per: print(f"{k:10s} " + "  ".join(f"{n}: {np.mean(a):+.2f}%" for n, a in region[k].items()))
