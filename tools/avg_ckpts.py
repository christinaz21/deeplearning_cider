"""Average the trainable weights of several P2 checkpoints (poor-man's EMA).
python tools/avg_ckpts.py --out <dir> ck1 ck2 ... ; files: pytorch_lora_weights.safetensors, depth_cross_attn.pt, motion_cross_attn.pt, patch_io.pt"""
import argparse, os, torch
from safetensors.torch import load_file, save_file
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("cks", nargs="+"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
def avg(ds):
    out = {}
    for k in ds[0]:
        v = ds[0][k]
        out[k] = (sum(d[k].float() for d in ds) / len(ds)).to(v.dtype) if torch.is_tensor(v) and v.is_floating_point() else v
    return out
f = "pytorch_lora_weights.safetensors"
save_file({k: v.contiguous() for k, v in avg([load_file(os.path.join(c, f)) for c in a.cks]).items()}, os.path.join(a.out, f), metadata={"format": "pt"})
for f in ["depth_cross_attn.pt", "motion_cross_attn.pt", "patch_io.pt"]:
    ds = [torch.load(os.path.join(c, f), map_location="cpu") for c in a.cks]
    torch.save(avg(ds), os.path.join(a.out, f))
print("averaged", len(a.cks), "->", a.out)
