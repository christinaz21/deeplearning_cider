# Public release: replaced machine-specific paths with portable defaults.
"""Assemble the multi-scene 960p x8 dataset after prepare_session_hpc.py has run (host python3, no numpy needed).

* symlinks the legacy 208 streetkid clips (videos/HQ, videos/LQ-grid-x8, conditions/depth, conditions/motion_nn) from the legacy dataset
* per scene: --per-scene N sessions (0 = all) chosen evenly over time; the legacy val (7) / test (8) clips are always kept
* val / test = --val-frac / --test-frac (default 0.1 each) of N: the legacy clips count first, the rest are evenly spaced, interleaved picks
  over the time-ordered sessions (val at (k+.25)/n, test at (k+.75)/n); no gap sessions
* writes splits in the legacy file formats + scene_of_clip.json + dataset_summary.json + conditioning_stats.json
usage: finalize_multiscene_dataset.py --out-root R [--legacy-root L] [--per-scene 100 --val-frac 0.1 --test-frac 0.1]
"""
import argparse, json, os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out-root", type=Path, required=True)
ap.add_argument("--legacy-root", type=Path, default=Path("./data/960/dove_conditioned_960p_grid_x8"))
ap.add_argument("--block", type=int, default=3)
ap.add_argument("--gap", type=int, default=0)
ap.add_argument("--per-scene", type=int, default=0)
ap.add_argument("--val-frac", type=float, default=0.1)
ap.add_argument("--test-frac", type=float, default=0.1)
a = ap.parse_args()
R, L = a.out_root, a.legacy_root
sp = R / "splits"; sp.mkdir(parents=True, exist_ok=True)

def lines(p): return [l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]
stem_of = lambda line: Path(line).stem
scene_of = lambda stem: "streetkid" if stem.startswith("xess_") else stem.split("_")[0]

# --- legacy: symlink and take splits
legacy_split = {s: [stem_of(l) for l in lines(L / "splits" / f"{s}_hq_motion.txt")] for s in ("train", "val", "test")}
legacy_all = {stem_of(l) for s in ("train", "val", "test") for l in lines(L / "splits" / f"{s}_hq.txt")}
links = 0
for stem in legacy_all:
    for rel in (f"videos/HQ/{stem}.mkv", f"videos/LQ-grid-x8/{stem}.mkv", f"conditions/depth/{stem}.npy", f"conditions/motion_nn/{stem}.npy"):
        src, dst = L / rel, R / rel
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_symlink() and not dst.exists():
            os.symlink(src, dst); links += 1

# --- new sessions (records are the done markers)
recs = {p.stem: json.loads(p.read_text()) for p in (R / "records").glob("*.json")}
skipped = {k: v.get("reason", "") for k, v in recs.items() if v.get("status") == "skipped"}
recs = {k: v for k, v in recs.items() if v.get("status") == "ok" and not k.endswith("_LEGACYCHECK")}
def complete(stem):
    return all((R / rel).exists() for rel in (f"videos/HQ/{stem}.mkv", f"videos/LQ-grid-x8/{stem}.mkv", f"conditions/depth/{stem}.npy", f"conditions/motion_nn/{stem}.npy"))
new = sorted(s for s in recs if complete(s))
bad = sorted(set(recs) - set(new))
by_scene = {}
for s in new:
    by_scene.setdefault(scene_of(s), []).append(s)

# --- splits. --per-scene N: keep N sessions per scene (0 = all), chosen evenly over time (the legacy val/test clips are always kept);
#     val/test = --val-frac / --test-frac of N, evenly spaced and interleaved (val at (k+.25)/n, test at (k+.75)/n of the time-ordered sessions).
split = {"train": [], "val": [], "test": []}
gap, dropped = [], {}
legacy_val, legacy_test = set(legacy_split["val"]), set(legacy_split["test"])
pool_by_scene = {}
for st in set(new) | {stem for sp in legacy_split.values() for stem in sp}:
    pool_by_scene.setdefault(scene_of(st), []).append(st)
spaced = lambda lst, n: [lst[min(len(lst) - 1, int(len(lst) * (k + 0.5) / n))] for k in range(n)] if n > 0 else []   # n evenly spaced items
for scene, pool in sorted(pool_by_scene.items()):
    pool = sorted(pool); N = a.per_scene or len(pool); N = min(N, len(pool))
    forced = [x for x in pool if x in legacy_val or x in legacy_test]
    rest = [x for x in pool if x not in forced]
    chosen = sorted(forced + spaced(rest, max(0, N - len(forced))))
    dropped[scene] = len(pool) - len(chosen)
    nv, nt = round(N * a.val_frac), round(N * a.test_frac)
    free = [x for x in chosen if x not in forced]                    # sessions that may still become val/test
    ev, et = max(0, nv - sum(x in legacy_val for x in chosen)), max(0, nt - sum(x in legacy_test for x in chosen))
    pv = [free[min(len(free) - 1, int(len(free) * (k + 0.25) / ev))] for k in range(ev)] if ev else []
    pt = [free[min(len(free) - 1, int(len(free) * (k + 0.75) / et))] for k in range(et)] if et else []
    if set(pv) & set(pt) or len(set(pv)) < len(pv) or len(set(pt)) < len(pt):
        raise SystemExit(f"{scene}: val/test picks collide; adjust fractions")
    val = [x for x in chosen if x in legacy_val] + pv; test = [x for x in chosen if x in legacy_test] + pt
    print(scene, "pool", len(pool), "kept", len(chosen), "val", len(val), "test", len(test), "train", len(chosen) - len(val) - len(test), "(val/test new picks:", pv, pt, ")")
    split["val"] += val; split["test"] += test
    split["train"] += [x for x in chosen if x not in val and x not in test]

def write(name, items): (sp / name).write_text("\n".join(items) + ("\n" if items else ""))
for s, stems in split.items():
    stems = sorted(set(stems))
    write(f"{s}_hq.txt", [f"videos/HQ/{x}.mkv" for x in stems]); write(f"{s}_hq_motion.txt", [f"videos/HQ/{x}.mkv" for x in stems])
    write(f"{s}_lq.txt", [f"videos/LQ-grid-x8/{x}.mkv" for x in stems]); write(f"{s}_lq_motion.txt", [f"videos/LQ-grid-x8/{x}.mkv" for x in stems])
    write(f"{s}_depth_with_motion.txt", [f"conditions/depth/{x}.npy" for x in stems]); write(f"{s}_motion_nn.txt", [f"conditions/motion_nn/{x}.npy" for x in stems])
write("gap_excluded.txt", sorted(gap)); write("failed_or_incomplete.txt", bad)
write("skipped_sessions.txt", [f"{k}\t{v}" for k, v in sorted(skipped.items())])
scene_map = {x: scene_of(x) for s in split.values() for x in s}
(R / "scene_of_clip.json").write_text(json.dumps(scene_map, indent=1))
summary = {"legacy_symlinked_files": links, "new_sessions_ok": len(new), "new_sessions_bad": len(bad),
           "splits": {s: {"total": len(set(v)), **{sc: sum(1 for x in set(v) if scene_of(x) == sc) for sc in sorted({scene_of(x) for x in set(v)})}} for s, v in split.items()},
           "gap_excluded": len(gap), "not_selected_per_scene": dropped, "per_scene": a.per_scene, "val_frac": a.val_frac, "test_frac": a.test_frac, "skipped_sessions": len(skipped), "skipped_by_scene": {sc: sum(1 for k in skipped if scene_of(k) == sc) for sc in sorted({scene_of(k) for k in skipped})}}
(R / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
# conditioning stats: keep the trained normalisation constants; record the new-data percentiles for information
stats = json.loads((L / "conditioning_stats.json").read_text())
dp = sorted(v["depth_p99_5"] for v in recs.values() if "depth_p99_5" in v); mp = sorted(v["motion_abs_p99_5"] for v in recs.values() if "motion_abs_p99_5" in v)
if dp:
    stats.update({"note": "depth_scale_p99_5 / motion_nn_scale_abs_p99_5 are the LEGACY constants kept for the trained model; new_* are per-session p99.5 statistics of the new sessions",
                  "new_depth_p99_5_session_median": dp[len(dp) // 2], "new_depth_p99_5_session_max": dp[-1], "new_motion_abs_p99_5_session_median": mp[len(mp) // 2], "new_motion_abs_p99_5_session_max": mp[-1],
                  "new_sessions": len(dp), "clips_ready": len({x for v in split.values() for x in v})})
(R / "conditioning_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
print(json.dumps(summary, indent=1))
