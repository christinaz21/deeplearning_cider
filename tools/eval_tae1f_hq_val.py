"""Score TAE1F decoders on the cached HQ-latent val crops of P1b (cache-dir/val/*.pt: lat fp16 [P,2,16,h,w], hq uint8). Per scene + overall.
  python tools/eval_tae1f_hq_val.py --val-dir D/cache/tae1f_hq/val --tae-dir TAE name=path [name=path ...]   (path: TAE1F state dict, 'init' = stock taecvx, 'ft:<taecvx-style pth>')"""
import argparse, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove.tae1f import TAE1F
ap = argparse.ArgumentParser(); ap.add_argument("--val-dir", type=Path, required=True); ap.add_argument("--tae-dir", required=True); ap.add_argument("models", nargs="+")
a = ap.parse_args()
import pyiqa
lp = pyiqa.create_metric("lpips", device="cuda"); ds = pyiqa.create_metric("dists", device="cuda")
shards = sorted(a.val_dir.glob("*.pt")); scene = lambda s: "streetkid" if s.stem.startswith("xess_") else s.stem.split("_")[0]
for spec in a.models:
    name, path = spec.split("=", 1)
    if path == "init": m = TAE1F.from_taehv(a.tae_dir, None)
    elif path.startswith("ft:"): m = TAE1F.from_taehv(a.tae_dir, path[3:])
    else: m = TAE1F(); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m = m.cuda().eval(); res = {}
    with torch.no_grad():
        for s in shards:
            d = torch.load(s, map_location="cpu"); z = d["lat"].cuda().float().flatten(0, 1); gt = d["hq"].cuda().float().flatten(0, 1) / 255
            out = torch.cat([m(z[i:i + 8]).float().clamp(0, 1) for i in range(0, len(z), 8)])
            ps = (-10 * torch.log10(((out - gt) ** 2).flatten(1).mean(1).clamp_min(1e-10))).mean().item()
            res.setdefault(scene(s), []).append((ps, lp(out, gt).mean().item(), ds(out, gt).mean().item()))
    allv = [x for v in res.values() for x in v]; f = lambda v: [sum(c) / len(c) for c in zip(*v)]
    print(f"{name:28s} ALL  PSNR {f(allv)[0]:.2f} LPIPS {f(allv)[1]:.4f} DISTS {f(allv)[2]:.4f} | " + " | ".join(f"{k} {f(v)[0]:.1f}/{f(v)[1]:.4f}/{f(v)[2]:.4f}" for k, v in sorted(res.items())), flush=True)
