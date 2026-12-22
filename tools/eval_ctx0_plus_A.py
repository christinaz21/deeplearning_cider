import sys, json, numpy as np, torch
sys.path.insert(0, "tools"); sys.path.insert(0, ".")
import detail_memory as dm
from eval_metrics import init_models
D, CK = sys.argv[1], sys.argv[2]
dev = "cuda"
V = dm.Data(D, "val", mmap=False)
A = dm.Detail(mem=False).to(dev).eval()
A.load_state_dict(torch.load(CK, map_location=dev)["A"])
models = init_models(["psnr", "ssim", "lpips", "dists"], dev)
names = ["ctx0", "ctx0 + A", "ctx4", "ctx4 + A (A not refit)"]
acc = {n: {k: [] for k in list(models) + ["mse_hf"]} for n in names}
with torch.no_grad():
    for vi, t, r in V.items:
        gt = dm.tt(V.gt[r:r+1], dev); y0 = dm.tt(V.y0[r:r+1], dev); y4 = dm.tt(V.y4[r:r+1], dev)
        lr, mo = dm.batch_hist(V, [(vi, t, r)], 4, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a0 = A(y0, lr, mo, zero=True).float().clamp(0, 1); a4 = A(y4, lr, mo, zero=True).float().clamp(0, 1)
        h = dm.hf_energy(gt); hf = (h >= torch.quantile(h.flatten(), 0.8)).float()
        for n, p in zip(names, [y0, a0, y4, a4]):
            for k, m in models.items():
                acc[n][k].append(m(p, gt).item())
            acc[n]["mse_hf"].append((((p - gt) ** 2).mean(1, keepdim=True) * hf).sum().item() / hf.sum().item())
print(f"{'':26s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} {'DISTS':>7s} {'HF PSNR':>8s}")
out = {}
for n in names:
    v = {k: float(np.mean(x)) for k, x in acc[n].items()}; v["psnr_hf"] = dm.psnr(v.pop("mse_hf")); out[n] = v
    print(f"{n:26s} {v['psnr']:7.3f} {v['ssim']:7.4f} {v['lpips']:7.4f} {v['dists']:7.4f} {v['psnr_hf']:8.3f}")
json.dump(out, open("results/history_gain/ctx0_plus_A.json", "w"), indent=1)
