# Public release: replaced machine-specific paths with portable defaults.
"""Predict the benefit of history: small ConvGRU memory trained to reproduce Delta = ctx4 - ctx0 (same weights), not GT - ctx0.

  y_hat = y0 + Delta_hat(y0, LR_t, memory(previous K LR frames)).     Teacher Delta is a training target only.
  A: same network, memory input always zero (current-only predictor of the same correction).   B: with memory.
Loss, stage 1:  L1(Delta_hat, sg(Delta)) weighted up where ctx4 actually reduces the GT error.
Loss, stage 2:  + lam_gt * L1(y_hat, GT) + lam_p * LPIPS(y_hat, GT).
Eval: PSNR / SSIM / LPIPS / DISTS vs GT for ctx0, ctx4, A, B (correct / zeroed / shuffled-time history), and how well Delta
is reproduced (R^2, L1).

  python tools/detail_memory2.py prep  --out DIR
  python tools/detail_memory2.py train --data DIR --out DIR --ram
"""
import argparse, glob, json, os, sys, time
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import detail_memory as dm  # noqa: E402
from detail_memory import Data, Detail, tt, batch_hist, hf_energy, psnr, LR_HW, read_frames  # noqa: E402


# ------------------------------------------------------------------------------------------------ prep
def prep(a):
    os.makedirs(a.out, exist_ok=True)
    R = a.root
    for split in ("train", "val"):
        jobs = []
        if split == "train":
            for k in range(4):
                for p in sorted(glob.glob(f"{a.train_ctx0}/shard{k}/val/*.mkv")):
                    q = f"{a.train_ctx4}/shard{k}/val/{os.path.basename(p)}"
                    if os.path.exists(q):
                        jobs.append((os.path.basename(p), p, q))
        else:
            for p in sorted(glob.glob(f"{a.val_ctx0}/*.mkv")):
                jobs.append((os.path.basename(p), p, f"{a.val_ctx4}/{os.path.basename(p)}"))
        plan = []
        for name, p0, p4 in jobs:
            n = min(int(cv2.VideoCapture(p0).get(7)), int(cv2.VideoCapture(p4).get(7)), a.max_frames if split == "train" else 480)
            idx = list(range(a.first, n, a.stride if split == "train" else a.val_stride))
            if idx:
                plan.append((name, p0, p4, n, idx))
        tot = sum(len(x[4]) for x in plan)
        print(split, len(plan), "videos", tot, "frames", flush=True)
        shp = (tot, 960, 1696, 3)
        arrs = {k: np.lib.format.open_memmap(f"{a.out}/{split}_{k}.npy", mode="w+", dtype=np.uint8, shape=shp) for k in ("gt", "y0", "y4")}
        lr, mot, meta, row = {}, {}, [], 0
        for name, p0, p4, n, idx in plan:
            base = name.rsplit(".", 1)[0]
            lr_v = read_frames(f"{R}/videos/LQ-grid-x8/{name}")[:n]
            m = np.load(f"{R}/conditions/motion_nn/{base}.npy")[:n].astype(np.float16)
            g, y0, y4 = read_frames(f"{R}/videos/HQ/{name}", idx), read_frames(p0, idx), read_frames(p4, idx)
            assert lr_v.shape[0] == n and len(g) == len(y0) == len(y4) == len(idx), (name, lr_v.shape, g.shape, y0.shape, y4.shape)
            arrs["gt"][row:row + len(idx)] = g; arrs["y0"][row:row + len(idx)] = y0; arrs["y4"][row:row + len(idx)] = y4
            row += len(idx)
            lr[base + "_lr"] = lr_v; mot[base + "_mot"] = m
            meta.append(dict(name=base, idx=idx, n=n))
            print(split, base, len(idx), flush=True)
        for v in arrs.values():
            v.flush()
        np.savez(f"{a.out}/{split}_lr.npz", **lr, **mot)
        json.dump(meta, open(f"{a.out}/{split}_meta.json", "w"))


# ------------------------------------------------------------------------------------------------ train / eval
def build_metrics(dev):
    import pyiqa
    return {n: pyiqa.create_metric(n).to(dev).eval() for n in ("psnr", "ssim", "lpips", "dists")}


@torch.no_grad()
def evaluate(models, V, K, dev, metrics=None, seed=0):
    rng = np.random.RandomState(seed)
    A, B = models["A"].eval(), models["B"].eval()
    acc, dacc = {}, {}

    def add(name, pred, gt):
        d = acc.setdefault(name, {})
        if metrics is None:
            d.setdefault("psnr", []).append(psnr(((pred - gt) ** 2).mean().item()))
        else:
            for k, m in metrics.items():
                d.setdefault(k, []).append(m(pred, gt).item())

    def dadd(name, dh, d, hfmask):
        e = (dh - d)
        s = dacc.setdefault(name, dict(se=0.0, var=0.0, l1=0.0, n=0, se_hf=0.0, var_hf=0.0))
        s["se"] += (e ** 2).sum().item(); s["var"] += (d ** 2).sum().item(); s["l1"] += e.abs().sum().item(); s["n"] += d.numel()
        hm = hfmask.expand_as(d)
        s["se_hf"] += ((e ** 2) * hm).sum().item(); s["var_hf"] += ((d ** 2) * hm).sum().item()

    for vi, t, r in V.items:
        gt, y0, y4 = tt(V.gt[r:r + 1], dev), tt(V.y0[r:r + 1], dev), tt(V.y4[r:r + 1], dev)
        lr, mo = batch_hist(V, [(vi, t, r)], K, dev)
        h = hf_energy(gt); hfm = (h >= torch.quantile(h.flatten(), 0.8)).float()
        d = y4 - y0
        add("ctx0", y0, gt); add("ctx4 (teacher)", y4, gt)
        n = V.meta[vi]["n"]
        tk = int(rng.choice([u for u in range(K, n) if abs(u - t) >= 40]))
        lr3, mo3 = batch_hist(V, [(vi, tk, 0)], K, dev)
        lr3 = torch.cat([lr3[:, :-1], lr[:, -1:]], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = {
                "A current-only": A(y0, lr, mo, zero=True),
                "B correct history": B(y0, lr, mo),
                "B zeroed history": B(y0, lr, mo, zero=True),
                "B shuffled history (same video, other time)": B(y0, lr3, mo3),
            }
        for k, o in outs.items():
            o = o.float().clamp(0, 1)
            add(k, o, gt); dadd(k, o - y0, d, hfm)
    res = {}
    for k, v in acc.items():
        res[k] = {m: float(np.mean(x)) for m, x in v.items()}
        if k in dacc:
            s = dacc[k]
            res[k].update(delta_r2=1 - s["se"] / s["var"], delta_r2_hf=1 - s["se_hf"] / s["var_hf"], delta_l1=s["l1"] / s["n"])
    return res


def show(res):
    base = res["ctx0"]
    cols = [c for c in ("psnr", "ssim", "lpips", "dists") if c in base]
    print(f"{'':46s} " + " ".join(f"{c:>7s}" for c in cols) + "   dR2   dR2_HF")
    for k, v in res.items():
        print(f"{k:46s} " + " ".join(f"{v[c]:7.4f}" if c != "psnr" else f"{v[c]:7.3f}" for c in cols)
              + (f"  {v['delta_r2']:5.3f}  {v['delta_r2_hf']:5.3f}" if "delta_r2" in v else ""))


def train(a):
    dev = "cuda"
    torch.manual_seed(0); np.random.seed(0)
    Tr = Data(a.data, "train", mmap=not a.ram)
    V = Data(a.data, "val", mmap=False)
    K = a.k
    metrics = build_metrics(dev)
    import pyiqa
    lpips_loss = pyiqa.create_metric("lpips", as_loss=True).to(dev)
    for p in lpips_loss.parameters():
        p.requires_grad_(False)
    models = {"A": Detail(mem=False).to(dev), "B": Detail(mem=True).to(dev)}
    opts = {n: torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4) for n, m in models.items()}
    scheds = {n: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=a.lr, total_steps=a.steps, pct_start=0.03) for n, o in opts.items()}
    items, cs = Tr.items, a.crop
    s2 = int(a.steps * a.stage2_frac)
    ema = {n: {"d": None, "gt": None, "p": None} for n in models}
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    for step in range(1, a.steps + 1):
        sel = [items[i] for i in np.random.randint(0, len(items), a.batch)]
        lr, mo = batch_hist(Tr, sel, K, dev)
        ys, xs = np.random.randint(0, LR_HW[0] - cs + 1, a.batch), np.random.randint(0, LR_HW[1] - cs + 1, a.batch)
        c0, c4, cg = [], [], []
        for (vi, t, r), y_, x_ in zip(sel, ys, xs):
            sl = (slice(y_ * 8, (y_ + cs) * 8), slice(x_ * 8, (x_ + cs) * 8))
            c0.append(Tr.y0[r][sl]); c4.append(Tr.y4[r][sl]); cg.append(Tr.gt[r][sl])
        y0, y4, gt = tt(np.stack(c0), dev), tt(np.stack(c4), dev), tt(np.stack(cg), dev)
        delta = y4 - y0
        helps = (((y0 - gt) ** 2).mean(1, keepdim=True) > ((y4 - gt) ** 2).mean(1, keepdim=True)).float()
        w = 1 + a.beta * helps
        for n in ("A", "B"):
            m = models[n].train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mem = m.memory(lr, mo, zero=(n == "A"))
                mem = torch.stack([mem[b, :, y_:y_ + cs, x_:x_ + cs] for b, (y_, x_) in enumerate(zip(ys, xs))])
                lrc = torch.stack([lr[b, -1, :, y_:y_ + cs, x_:x_ + cs] for b, (y_, x_) in enumerate(zip(ys, xs))])
                pred = m.decode(y0, lrc, mem)
            pred = pred.float()
            ld = (w * (pred - y0 - delta).abs()).mean()
            loss = a.lam_d * ld
            lg = lp = torch.zeros((), device=dev)
            if step > s2:
                lg = (pred - gt).abs().mean()
                lp = lpips_loss(pred.clamp(0, 1), gt).mean()
                loss = loss + a.lam_gt * lg + a.lam_p * lp
            opts[n].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opts[n].step(); scheds[n].step()
            for k, v in (("d", ld), ("gt", lg), ("p", lp)):
                ema[n][k] = v.item() if ema[n][k] is None else 0.98 * ema[n][k] + 0.02 * v.item()
        if step % 100 == 0:
            zero = (w * delta.abs()).mean().item()
            print(f"step {step} {'S2' if step > s2 else 'S1'} dL1 A {ema['A']['d']:.5f} B {ema['B']['d']:.5f} (predict-0: {zero:.5f}) "
                  f"gtL1 A {ema['A']['gt']:.4f} B {ema['B']['gt']:.4f} lpips A {ema['A']['p']:.4f} B {ema['B']['p']:.4f} {time.time()-t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            full = step == a.steps
            res = evaluate(models, V, K, dev, metrics if full else None)
            print(f"=== eval @ {step}" + (" (all metrics)" if full else " (PSNR only)")); show(res)
            json.dump(res, open(f"{a.out}/eval_step{step}.json", "w"), indent=1)
            torch.save({n: m.state_dict() for n, m in models.items()}, f"{a.out}/models.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default="./data/960/dove_conditioned_960p_grid_x8")
    p.add_argument("--train_ctx0", default="./results/tp_ctx0_train")
    p.add_argument("--train_ctx4", default="./results/tp_ctx4_train")
    p.add_argument("--val_ctx0", default="./results/tp_ctx0_valfull/val")
    p.add_argument("--val_ctx4", default="./results/ctxkv4-ref-tokpfproj/ctx4/val")
    p.add_argument("--max_frames", type=int, default=96)
    p.add_argument("--first", type=int, default=4)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--val_stride", type=int, default=8)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--k", type=int, default=4)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--stage2_frac", type=float, default=0.6, help="fraction of steps with the Delta loss only")
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--crop", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--beta", type=float, default=2.0, help="extra weight where ctx4 reduces the GT error")
    t.add_argument("--lam_d", type=float, default=1.0)
    t.add_argument("--lam_gt", type=float, default=0.5)
    t.add_argument("--lam_p", type=float, default=0.2)
    t.add_argument("--eval_every", type=int, default=5000)
    t.add_argument("--ram", action="store_true")
    args = ap.parse_args()
    {"prep": prep, "train": train}[args.cmd](args)
