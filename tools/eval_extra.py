# Public release: replaced machine-specific paths with portable defaults.
"""MILO (per-frame image FR metric) + CGVQM (Intel video FR metric) for video pairs, memory-safe.

CGVQM is re-implemented chunk-wise on top of the repo's own model code (third_party/CGVQM): the original run_cgvqm loads
both full videos as float tensors (~20 GB for 480 frames at 1696x960). Chunking by clip_size=min(fps,30) frames is exactly the
original loop (patches are independent), so scores match run_cgvqm(patch_pool=...) while only holding 30 frames at a time.
MILO: score = mean(mask*|ref-dist|) (lower = better, 'MILO'); also the 0-5 MOS head (higher = better), averaged over frames.
CGVQM: q = 100 - pooled patch error (higher = better); both 'mean' and 'max' pooling recorded.

usage: python eval_extra.py --gt DIR --pred DIR --out RESULT.json [--clips FILE] [--cgvqm 5,2] [--frames N]
"""
import sys, os, json, argparse, time
import numpy as np, torch, cv2

TP = os.environ.get("THIRD_PARTY", "./third_party")


def load_milo():
    cwd = os.getcwd(); os.chdir(f"{TP}/MILO")          # MILO() loads weights from a path relative to the repo root
    sys.path.insert(0, f"{TP}/MILO")
    from MILO_runner import MILO
    m = MILO().cuda().eval(); os.chdir(cwd)
    return m


def load_cgvqm(kind):
    sys.path.insert(0, f"{TP}/CGVQM")
    import cgvqm as C
    from utils import resnet18
    model = resnet18.r3d_18(weights=resnet18.R3D_18_Weights.DEFAULT).cuda()
    model.__class__ = C.CGVQM
    f, n = {5: ("cgvqm-5.pickle", 6), 2: ("cgvqm-2.pickle", 3)}[kind]
    model.init_weights(f"{TP}/CGVQM/weights/{f}", num_layers=n); model.eval()
    return model


def frames(path, limit):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); out = []
    def gen():
        i = 0
        while i < limit:
            ok, f = cap.read()
            if not ok: break
            yield cv2.cvtColor(f, cv2.COLOR_BGR2RGB); i += 1
        cap.release()
    return gen(), fps


@torch.no_grad()
def score_clip(gt_path, pred_path, milo, cg_models, nframes, patch_scale=4):
    if cg_models:
        sys.path.insert(0, f"{TP}/CGVQM")
        from utils.utils import preprocess
    gen_g, fps = frames(gt_path, nframes); gen_p, _ = frames(pred_path, nframes)
    clip = int(min(fps if fps > 0 else 30, 30))
    milo_raw, milo_mos = [], []
    patch_err = {k: [] for k in cg_models}
    buf_g, buf_p = [], []

    def flush():
        if not buf_g: return
        if not cg_models: buf_g.clear(); buf_p.clear(); return   # MILO-only run
        G = torch.from_numpy(np.stack(buf_g)).permute(0, 3, 1, 2); P = torch.from_numpy(np.stack(buf_p)).permute(0, 3, 1, 2)
        if G.shape[0] < clip:  # replicate-pad in time like the original
            pad = clip - G.shape[0]
            G = torch.cat([G, G[-1:].repeat(pad, 1, 1, 1)]); P = torch.cat([P, P[-1:].repeat(pad, 1, 1, 1)])
        Dg = preprocess(G).unsqueeze(0).cuda(); Dp = preprocess(P).unsqueeze(0).cuda()   # [1,C,T,H,W]
        H, W = Dg.shape[3], Dg.shape[4]; ph, pw = H // patch_scale, W // patch_scale
        assert H % patch_scale == 0 and W % patch_scale == 0, "resolution not divisible by patch_scale"
        for k, m in cg_models.items():
            for h in range(0, H, ph):
                for w in range(0, W, pw):
                    q, _ = m.feature_diff(Dp[:, :, :, h:h + ph, w:w + pw], Dg[:, :, :, h:h + ph, w:w + pw])
                    patch_err[k].append(q.item())
        buf_g.clear(); buf_p.clear()

    n = 0
    for g, p in zip(gen_g, gen_p):
        if g.shape != p.shape: raise ValueError(f"shape mismatch {g.shape} vs {p.shape}")
        if milo is not None:
            tg = torch.from_numpy(g).permute(2, 0, 1)[None].float().cuda() / 255
            tp = torch.from_numpy(p).permute(2, 0, 1)[None].float().cuda() / 255
            milo_raw.append(milo(tp, tg).item()); milo_mos.append(milo.MOS_score(tp, tg).item())   # forward(dist, ref)
        buf_g.append(g); buf_p.append(p); n += 1
        if len(buf_g) == clip: flush()
    flush()
    res = {"frames": n}
    if milo is not None: res.update(milo=float(np.mean(milo_raw)), milo_mos=float(np.mean(milo_mos)))
    for k, e in patch_err.items():
        res[f"cgvqm{k}_mean"] = 100 - float(np.mean(e)); res[f"cgvqm{k}_max"] = 100 - float(np.max(e))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--clips", default=None); ap.add_argument("--cgvqm", default="5,2"); ap.add_argument("--no_milo", action="store_true")
    ap.add_argument("--frames", type=int, default=10 ** 9)
    a = ap.parse_args()
    names = [os.path.splitext(f)[0] for f in sorted(os.listdir(a.pred)) if f.endswith(".mkv")]
    if a.clips: keep = {l.strip() for l in open(a.clips) if l.strip()}; names = [n for n in names if n in keep]
    done = json.load(open(a.out)) if os.path.exists(a.out) else {}     # resumable
    milo = None if a.no_milo else load_milo()
    cg = {int(k): load_cgvqm(int(k)) for k in a.cgvqm.split(",") if k}
    for n in names:
        if n in done: continue
        t = time.time()
        done[n] = score_clip(f"{a.gt}/{n}.mkv", f"{a.pred}/{n}.mkv", milo, cg, a.frames)
        json.dump(done, open(a.out, "w"), indent=1); print(n, {k: round(v, 4) for k, v in done[n].items()}, f"{time.time()-t:.0f}s", flush=True)
    keys = [k for k in next(iter(done.values())) if k != "frames"]
    print("AVERAGE", {k: round(float(np.mean([done[n][k] for n in done])), 4) for k in keys}, f"({len(done)} clips)")
