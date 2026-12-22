"""Drop student blocks: prune_layers.py <src ckpt dir> <dst dir> <comma list of block indices to DROP>.
Remaps transformer_blocks.N, conditioner scale_raw; writes student_config.json (layers, teacher_layers) next to dst."""
import json, re, shutil, sys, torch
from pathlib import Path
src, dst, drop = Path(sys.argv[1]), Path(sys.argv[2]), {int(x) for x in sys.argv[3].split(",") if x}
dst.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(src / "student_config.json")) if (src / "student_config.json").exists() else json.load(open(src.parent / "student_config.json"))
L = cfg["layers"]; keep = [i for i in range(L) if i not in drop]; m = {o: n for n, o in enumerate(keep)}
sd = torch.load(src / "transformer_sft.pt", map_location="cpu"); out = {}
for k, v in sd.items():
    r = re.match(r"transformer_blocks\.(\d+)\.(.*)", k)
    if r:
        if int(r[1]) in m: out[f"transformer_blocks.{m[int(r[1])]}.{r[2]}"] = v
    else: out[k] = v
torch.save(out, dst / "transformer_sft.pt")
for f in ["depth_cross_attn.pt", "motion_cross_attn.pt"]:
    if not (src / f).exists(): continue   # no-depth (Wukong) checkpoints have no depth_cross_attn.pt
    s = torch.load(src / f, map_location="cpu"); s["scale_raw"] = s["scale_raw"][keep]
    if "global_scale_raw" in s: s["global_scale_raw"] = s["global_scale_raw"][keep]
    torch.save(s, dst / f)
shutil.copy(src / "patch_io.pt", dst / "patch_io.pt")
for f in ["tae1f_dec.pt"]:
    if (src / f).exists(): shutil.copy(src / f, dst / f)
cfg["layers"] = len(keep)
if "teacher_layers" in cfg: cfg["teacher_layers"] = [cfg["teacher_layers"][i] for i in keep]
json.dump(cfg, open(dst / "student_config.json", "w"), indent=2)
print("kept", keep)
