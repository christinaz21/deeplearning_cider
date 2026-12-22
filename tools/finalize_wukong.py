"""Wukong-only splits (no legacy, no depth): val/test = interleaved evenly spaced picks over the time-ordered sessions (val at (k+.25)/n, test at (k+.75)/n).
usage: finalize_wukong.py OUT_ROOT [--val 10 --test 10]"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("--val", type=int, default=10); ap.add_argument("--test", type=int, default=10); a = ap.parse_args()
R = a.root; sp = R / "splits"; sp.mkdir(exist_ok=True)
ok = sorted(p.stem for p in (R / "records").glob("*.json") if json.loads(p.read_text()).get("status") == "ok"
            and (R / f"videos/HQ/{p.stem}.mkv").exists() and (R / f"videos/LQ-grid-x8/{p.stem}.mkv").exists() and (R / f"conditions/motion_nn/{p.stem}.npy").exists())
n = len(ok); pv = {ok[int(n * (k + .25) / a.val)] for k in range(a.val)}; pt = {ok[int(n * (k + .75) / a.test)] for k in range(a.test)}
assert not pv & pt and len(pv) == a.val and len(pt) == a.test, "val/test collide"
split = {"val": sorted(pv), "test": sorted(pt), "train": [x for x in ok if x not in pv | pt]}
for s, st in split.items():
    for name, fmt in (("hq", "videos/HQ/{}.mkv"), ("hq_motion", "videos/HQ/{}.mkv"), ("lq", "videos/LQ-grid-x8/{}.mkv"), ("lq_motion", "videos/LQ-grid-x8/{}.mkv"), ("motion_nn", "conditions/motion_nn/{}.npy")):
        (sp / f"{s}_{name}.txt").write_text("\n".join(fmt.format(x) for x in st) + "\n")
(R / "scene_of_clip.json").write_text(json.dumps({x: "wukong" for v in split.values() for x in v}, indent=1))
print({k: len(v) for k, v in split.items()}, "ok sessions", n)
