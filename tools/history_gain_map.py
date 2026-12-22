# Public release: replaced machine-specific paths with portable defaults.
"""Where does history help? Per-pixel g = (ctx0-GT)^2 - (ctxN-GT)^2 (positive = history helps).

Streams the val videos, accumulates where the gain lives (by GT edge strength, GT high-frequency energy, motion
magnitude, depth, and ctx0 error) and writes heatmaps for a few frames.

python tools/history_gain_map.py --out results/history_gain
"""
import argparse, json, os
import cv2, numpy as np, torch
import torch.nn.functional as F

ROOT = "./data/dove_conditioned_960p_grid_x8"
RES = "./results"


def frames(path, idx):
    cap = cv2.VideoCapture(path)
    want = set(idx)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            yield i, torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        i += 1
    cap.release()


def feats(gt):
    """GT-derived per-pixel features, [H,W]."""
    y = (0.299 * gt[0] + 0.587 * gt[1] + 0.114 * gt[2])[None, None]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 8
    gx, gy = F.conv2d(y, kx, padding=1), F.conv2d(y, kx.transpose(2, 3), padding=1)
    edge = (gx ** 2 + gy ** 2).sqrt()[0, 0]
    blur = F.avg_pool2d(F.pad(y, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    hf = F.avg_pool2d(F.pad((y - blur).abs(), (3, 3, 3, 3), mode="reflect"), 7, stride=1)[0, 0]  # local HF energy
    return edge, hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=f"{RES}/ctxkv4-control/ctx0/val", help="no-history predictions")
    ap.add_argument("--b", default=f"{RES}/ctxkv4-ref-tokpfproj/ctx4/val", help="history predictions")
    ap.add_argument("--out", default=f"{RES}/history_gain")
    ap.add_argument("--stride", type=int, default=12)
    ap.add_argument("--start", type=int, default=8)
    ap.add_argument("--nbins", type=int, default=5)
    ap.add_argument("--vis_frames", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = [l.strip().split("/")[-1] for l in open(f"{ROOT}/splits/val_lq.txt") if l.strip()]
    nb = a.nbins
    keys = ["edge", "hf", "motion", "depth", "err0"]
    gain_sum = {k: np.zeros(nb) for k in keys}
    cnt = {k: np.zeros(nb) for k in keys}
    pos_frac = {k: np.zeros(nb) for k in keys}
    tot = dict(g=0.0, e0=0.0, eb=0.0, pos=0.0, n=0)
    per_video = {}
    for name in names:
        base = name.rsplit(".", 1)[0]
        mot = np.load(f"{ROOT}/conditions/motion_nn/{base}.npy", mmap_mode="r")
        dep = np.load(f"{ROOT}/conditions/depth/{base}.npy", mmap_mode="r")
        n_f = min(mot.shape[0], 480)
        idx = list(range(a.start, n_f, a.stride))
        gts = dict(frames(f"{ROOT}/videos/HQ/{name}", idx))
        pa = dict(frames(f"{a.a}/{name}", idx))
        pb = dict(frames(f"{a.b}/{name}", idx))
        vid = dict(g=0.0, e0=0.0, eb=0.0, n=0)
        shown = 0
        for t in idx:
            gt, y0, yb = gts[t], pa[t], pb[t]
            e0, eb = ((y0 - gt) ** 2).mean(0), ((yb - gt) ** 2).mean(0)
            g = e0 - eb
            edge, hf = feats(gt)
            m = torch.from_numpy(np.asarray(mot[t], dtype=np.float32))[None]
            mm = F.interpolate((m ** 2).sum(1, keepdim=True).sqrt(), size=g.shape, mode="bilinear")[0, 0]
            d = torch.from_numpy(np.asarray(dep[t], dtype=np.float32)).reshape(1, 1, *dep.shape[-2:])
            dd = F.interpolate(d, size=g.shape, mode="bilinear")[0, 0]
            for k, v in zip(keys, [edge, hf, mm, dd, e0]):
                qs = torch.quantile(v.flatten()[:: 97], torch.linspace(0, 1, nb + 1)[1:-1])
                b = torch.bucketize(v, qs)
                for i in range(nb):
                    sel = b == i
                    gain_sum[k][i] += g[sel].sum().item()
                    cnt[k][i] += sel.sum().item()
                    pos_frac[k][i] += (g[sel] > 0).sum().item()
            tot["g"] += g.sum().item(); tot["e0"] += e0.sum().item(); tot["eb"] += eb.sum().item()
            tot["pos"] += (g > 0).sum().item(); tot["n"] += g.numel()
            vid["g"] += g.mean().item(); vid["e0"] += e0.mean().item(); vid["eb"] += eb.mean().item(); vid["n"] += 1
            if shown < a.vis_frames and t in idx[:: max(len(idx) // a.vis_frames, 1)]:
                shown += 1
                lim = float(g.abs().quantile(0.995)) + 1e-8
                gm = (g / lim).clamp(-1, 1).numpy()  # red = history helps, blue = history hurts
                heat = np.zeros((*gm.shape, 3), np.float32)
                heat[..., 0] = np.clip(gm, 0, 1); heat[..., 2] = np.clip(-gm, 0, 1)
                heat[..., 1] = 0.0
                rgb = lambda x: (x.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                gt_u = rgb(gt)
                ov = (0.45 * gt_u + 0.55 * (heat * 255)).astype(np.uint8)
                row1 = np.concatenate([gt_u, rgb(y0)], 1)
                row2 = np.concatenate([rgb(yb), ov], 1)
                img = np.concatenate([row1, row2], 0)
                img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                cv2.imwrite(f"{a.out}/{base}_f{t:03d}.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        per_video[base] = {k: v / max(vid["n"], 1) for k, v in vid.items() if k != "n"}
        print(base, per_video[base], flush=True)
    res = dict(
        total_mse_a=tot["e0"] / tot["n"], total_mse_b=tot["eb"] / tot["n"], mean_gain=tot["g"] / tot["n"],
        frac_pixels_history_helps=tot["pos"] / tot["n"], per_video=per_video, bins={},
    )
    for k in keys:
        # share of the total gain landing in each quantile bin (bin 0 = lowest feature values)
        res["bins"][k] = dict(
            share_of_total_gain=(gain_sum[k] / tot["g"]).round(4).tolist(),
            mean_gain_per_pixel=(gain_sum[k] / cnt[k]).tolist(),
            frac_helped=(pos_frac[k] / cnt[k]).round(4).tolist(),
        )
    json.dump(res, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_video"}, indent=1))


if __name__ == "__main__":
    main()
