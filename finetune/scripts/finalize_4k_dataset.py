"""Write splits / manifests / stats for the 4K dataset built by prepare_session_hpc_4k.py (plain python3, no numpy).

usage: finalize_4k_dataset.py --root /scratch/.../dove_4k_x16 [--val-per-scene 2 --test-per-scene 2]

Per scene, the OK clips are time-ordered and (val+test) clips are picked evenly spaced over the scene, alternating val/test
(interleaved, no gap clips: same policy as the 960p set, data_plan.md section 7). Everything else is train.
Writes splits/{train,val,test}_{hq,lq,depth_with_motion,motion_nn,hq_motion,lq_motion}.txt (same names/format as the 960p roots),
scene_of_clip.json, conditioning_stats.json (dims + per-clip p99.5 stats), dataset_summary.json, FINALIZED.txt.
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--val-per-scene", type=int, default=2)
    ap.add_argument("--test-per-scene", type=int, default=2)
    a = ap.parse_args()
    R = a.root
    recs = [json.loads(p.read_text()) for p in sorted((R / "records").glob("*.json"))]
    ok = [r for r in recs if r.get("status") == "ok"]
    skipped = {r["stem"]: r.get("reason") for r in recs if r.get("status") != "ok"}
    scale = ok[0]["scale"]
    lq_dir = f"LQ-grid-x{scale}"
    for r in ok:                                                      # every listed file must exist
        s = r["stem"]
        for p in (f"videos/HQ/{s}.mkv", f"videos/{lq_dir}/{s}.mkv", f"conditions/depth/{s}.npy", f"conditions/motion_nn/{s}.npy"):
            if not (R / p).is_file():
                raise FileNotFoundError(R / p)
    by_scene = defaultdict(list)
    for r in ok:
        by_scene[r["scene"]].append(r)
    split_of = {}
    nv, nt = a.val_per_scene, a.test_per_scene
    for scene, rs in by_scene.items():
        rs.sort(key=lambda r: r["session"])
        k = nv + nt
        if len(rs) < 2 * k:
            raise ValueError(f"{scene}: only {len(rs)} clips")
        picks = sorted({int((i + 0.5) * len(rs) / k) for i in range(k)})
        assert len(picks) == k, (scene, picks)
        roles = (["val", "test"] * k)[:k] if nv == nt else ["val"] * nv + ["test"] * nt
        for idx, role in zip(picks, roles):
            split_of[rs[idx]["stem"]] = role
    S = R / "splits"
    S.mkdir(exist_ok=True)
    names = {"hq": lambda s: f"videos/HQ/{s}.mkv", "lq": lambda s: f"videos/{lq_dir}/{s}.mkv",
             "depth_with_motion": lambda s: f"conditions/depth/{s}.npy", "motion_nn": lambda s: f"conditions/motion_nn/{s}.npy",
             "hq_motion": lambda s: f"videos/HQ/{s}.mkv", "lq_motion": lambda s: f"videos/{lq_dir}/{s}.mkv"}
    counts = {}
    for split in ("train", "val", "test"):
        stems = sorted(r["stem"] for r in ok if split_of.get(r["stem"], "train") == split)
        counts[split] = len(stems)
        for n, f in names.items():
            (S / f"{split}_{n}.txt").write_text("\n".join(f(s) for s in stems) + "\n")
    (S / "skipped_sessions.txt").write_text("".join(f"{k}\t{v}\n" for k, v in sorted(skipped.items())))
    (R / "scene_of_clip.json").write_text(json.dumps({r["stem"]: r["scene"] for r in ok}, indent=1))
    hq_w, hq_h = ok[0]["hq_res"]
    lq_w, lq_h = ok[0]["lq_res"]
    dp, mp = [r["depth_p99_5"] for r in ok], [r["motion_abs_p99_5"] for r in ok]
    (R / "conditioning_stats.json").write_text(json.dumps({
        "sr_scale": scale, "hr_width": hq_w, "hr_height": hq_h, "lq_width": lq_w, "lq_height": lq_h,
        "native_width": ok[0]["src_res"][0], "native_height": ok[0]["src_res"][1],
        "hq": "native 4K EXR, Reinhard e1.0 g2.2 (unclamped), no H.264 step, ffv1 rgb24; width centre-cropped to a multiple of the scale",
        "lq": f"centre pixel of each {scale}x{scale} HQ block (point sample)",
        "note": "depth/motion scales are the LEGACY constants (DEPTH_SCALE 0.0528, MOTION_SCALE 0.036); values below are per-clip p99.5 stats for information",
        "new_depth_p99_5_median": st.median(dp), "new_depth_p99_5_max": max(dp),
        "new_motion_abs_p99_5_median": st.median(mp), "new_motion_abs_p99_5_max": max(mp)}, indent=2))
    summary = {"scale": scale, "clips_ok": len(ok), "skipped": skipped, "splits": counts,
               "per_scene": {s: len(v) for s, v in by_scene.items()},
               "val": sorted(k for k, v in split_of.items() if v == "val"), "test": sorted(k for k, v in split_of.items() if v == "test")}
    (R / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
    (R / "FINALIZED.txt").write_text("done\n")
    print(json.dumps({k: summary[k] for k in ("scale", "clips_ok", "splits", "per_scene")}), "skipped:", list(skipped))


if __name__ == "__main__":
    main()
