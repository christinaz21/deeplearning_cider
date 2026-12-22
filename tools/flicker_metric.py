"""Temporal flicker of generated 4K videos vs the HQ ground truth (see flicker_lib.py for the statistics).
python tools/flicker_metric.py --gt <videos/HQ> --set name=<dir with <clip>.mkv> [--set ...] [--lr name=<LQ dir>] [--frames N] --out flicker.json
--lr: LQ videos bilinearly upsampled to the GT size (flicker already present in the model input)."""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flicker_lib import FlickerAcc, KEYS  # noqa: E402


def frames(path, n, chunk=8):
    vr = VideoReader(path, ctx=cpu(0), num_threads=4)
    total = min(len(vr), n) if n > 0 else len(vr)
    for i in range(0, total, chunk):
        b = vr.get_batch(list(range(i, min(i + chunk, total)))).asnumpy()
        for f in b:
            yield torch.from_numpy(f).cuda().permute(2, 0, 1).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True); ap.add_argument("--set", action="append", default=[]); ap.add_argument("--lr", action="append", default=[])
    ap.add_argument("--frames", type=int, default=0); ap.add_argument("--clips", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sets = [(s.split("=", 1)[0], s.split("=", 1)[1], False) for s in a.set] + [(s.split("=", 1)[0], s.split("=", 1)[1], True) for s in a.lr]
    test = set()
    for n, d, u in sets:
        if not u and os.path.isdir(d): test |= {os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith((".mkv", ".mp4"))}
    stems = sorted(test)
    if a.clips: stems = [s for s in stems if s in a.clips.split(",")]
    res = {n: {} for n, _, _ in sets}
    for stem in stems:
        gtp = os.path.join(a.gt, stem + ".mkv")
        for n, d, upl in sets:
            c = [os.path.join(d, f) for f in os.listdir(d) if os.path.splitext(f)[0] == stem and f.endswith((".mkv", ".mp4"))] if os.path.isdir(d) else []
            if not c: continue
            t0 = time.time(); ac = FlickerAcc(); g = frames(c[0], a.frames)
            for G in frames(gtp, a.frames):   # one set at a time: only two decoders alive (host RAM)
                try: P = next(g)
                except StopIteration: break
                if upl or P.shape != G.shape: P = F.interpolate(P[None], size=G.shape[-2:], mode="bilinear", align_corners=False)[0]
                ac.update(P, G)
            res[n][stem] = ac.result()
            print(f"[{stem}] {time.time()-t0:.0f}s {n}: dE={res[n][stem]['dE']} sf={res[n][stem]['sflick']}", flush=True)
    summ = {}
    for n, r in res.items():
        if r: summ[n] = {k: round(float(np.mean([v[k] for v in r.values()])), 4) for k in next(iter(r.values())) if k != "pairs"}
    json.dump({"per_clip": res, "mean": summ}, open(a.out, "w"), indent=1)
    cols = ["dE", "dE_lp", "ratio", "sflick", "gstat", "accP", "accG", "accratio"]
    print("\n%-34s" % "set" + "".join("%9s" % c for c in cols))
    for n, v in summ.items(): print("%-34s" % n + "".join("%9.3f" % v[c] for c in cols))


if __name__ == "__main__":
    main()
