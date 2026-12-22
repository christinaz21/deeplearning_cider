"""Write the splits of the derived B/C/D roots from the 960p x8 (A) root's splits (host python3). Only clips with a derived record are kept.
usage: derived_splits.py A_ROOT DERIVED_BASE"""
import json, re, sys
from pathlib import Path
A, B = Path(sys.argv[1]), Path(sys.argv[2])
rec = {p.stem for p in (B / "records").glob("*.json")}
for name, d in (("x8_60p_480p", "LQ-grid-x8"), ("x16_60p_960p", "LQ-grid-x16"), ("x4_120p_480p", "LQ-grid-x4")):
    R = B / name; sp = R / "splits"; sp.mkdir(parents=True, exist_ok=True); n = {}
    for f in sorted((A / "splits").glob("*.txt")):
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        if f.name.startswith(("train_", "val_", "test_")):
            lines = [l for l in lines if Path(l).stem in rec]
            if "_lq" in f.name: lines = [l.replace("LQ-grid-x8", d) for l in lines]
            n[f.name] = len(lines)
        (sp / f.name).write_text("\n".join(lines) + ("\n" if lines else ""))
    scene = {k: v for k, v in json.loads((A / "scene_of_clip.json").read_text()).items() if k in rec}
    (R / "scene_of_clip.json").write_text(json.dumps(scene, indent=1))
    print(name, {k: v for k, v in n.items() if k.endswith(("_hq.txt", "_lq.txt"))})
