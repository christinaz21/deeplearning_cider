# Public release: replaced machine-specific paths with portable defaults.
"""Step 2: can a small recurrent memory over previous LR frames recover detail that frozen ctx0 DOVE misses?

Frozen ctx0 predictions y0 (generated beforehand) + current LR + memory(previous K LR frames) -> residual R, y = y0 + R.
Two models are trained on the *same* batches:
  A  current-only control (same network, memory input is always zero)
  B  memory model (ConvGRU over the previous K LR frames, state warped with the motion buffer)
Eval on held-out val videos with B given correct / zeroed / shuffled (other video, other time) history, on the whole
image and on the high-frequency (HF) pixels where ctx4 helped most.

  python tools/detail_memory.py prep  --out DIR            # decode train/val into npy caches
  python tools/detail_memory.py train --data DIR --out DIR
"""
import argparse, glob, json, os, time
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from finetune.models.dove.warp_input import warp_to_current  # noqa: E402

K_DEFAULT = 4
LR_HW = (120, 212)


def read_frames(path, idx=None, size=None):
    cap = cv2.VideoCapture(path)
    want = None if idx is None else set(idx)
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if want is None or i in want:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
        if idx is not None and i > max(idx):
            break
    cap.release()
    return np.stack(out)


# ------------------------------------------------------------------------------------------------ data prep
def prep(a):
    os.makedirs(a.out, exist_ok=True)
    root = a.root
    jobs = []  # (split, name, y0 path, extra paths)
    for k in range(4):
        for p in sorted(glob.glob(f"{a.train_ctx0}/shard{k}/val/*.mkv")):
            jobs.append(("train", os.path.basename(p), p))
    for p in sorted(glob.glob(f"{a.val_ctx0}/*.mkv")):
        jobs.append(("val", os.path.basename(p), p))
    for split in ("train", "val"):
        sel = [j for j in jobs if j[0] == split]
        gt, y0, y4, lr, mot, meta = [], [], [], [], [], []
        for _, name, p in sel:
            base = name.rsplit(".", 1)[0]
            y0_all = None
            n_frames = int(cv2.VideoCapture(p).get(7))
            n = min(n_frames, a.max_frames if split == "train" else 480)
            idx = list(range(a.first, n, a.stride if split == "train" else a.val_stride))
            lr_v = read_frames(f"{root}/videos/LQ-grid-x8/{name}")[:n]
            if lr_v.shape[0] < n:
                print("skip (short LR)", name); continue
            m = np.load(f"{root}/conditions/motion_nn/{base}.npy")[:n].astype(np.float16)
            g = read_frames(f"{root}/videos/HQ/{name}", idx)
            y = read_frames(p, idx)
            if g.shape[0] != len(idx) or y.shape[0] != len(idx):
                print("skip (short HQ/y0)", name, g.shape, y.shape); continue
            if split == "val":
                y4.append(read_frames(f"{a.val_ctx4}/{name}", idx))
            gt.append(g); y0.append(y); lr.append(lr_v); mot.append(m)
            meta.append(dict(name=base, idx=idx, n=n))
            print(split, base, len(idx), flush=True)
        if not meta:
            continue
        np.save(f"{a.out}/{split}_gt.npy", np.concatenate(gt)); np.save(f"{a.out}/{split}_y0.npy", np.concatenate(y0))
        if y4:
            np.save(f"{a.out}/{split}_y4.npy", np.concatenate(y4))
        np.savez(f"{a.out}/{split}_lr.npz", **{m_["name"] + "_lr": l for m_, l in zip(meta, lr)},
                 **{m_["name"] + "_mot": mo for m_, mo in zip(meta, mot)})
        json.dump(meta, open(f"{a.out}/{split}_meta.json", "w"))


class Data:
    def __init__(self, d, split, mmap=True):
        self.meta = json.load(open(f"{d}/{split}_meta.json"))
        mm = "r" if mmap else None
        self.gt = np.load(f"{d}/{split}_gt.npy", mmap_mode=mm)
        self.y0 = np.load(f"{d}/{split}_y0.npy", mmap_mode=mm)
        self.y4 = np.load(f"{d}/{split}_y4.npy", mmap_mode=mm) if os.path.exists(f"{d}/{split}_y4.npy") else None
        z = np.load(f"{d}/{split}_lr.npz")
        self.lr = {m["name"]: z[m["name"] + "_lr"] for m in self.meta}
        self.mot = {m["name"]: z[m["name"] + "_mot"] for m in self.meta}
        self.items = []  # (video index, frame t, row in gt/y0)
        r = 0
        for vi, m in enumerate(self.meta):
            for t in m["idx"]:
                self.items.append((vi, t, r)); r += 1

    def history(self, vi, t, K):
        """LR frames t-K..t (K+1) and motion t-K+1..t (K) of video vi."""
        n = self.meta[vi]["name"]
        lr = self.lr[n][t - K: t + 1]
        mo = self.mot[n][t - K + 1: t + 1]
        return lr, mo


# ------------------------------------------------------------------------------------------------ model
def conv(i, o, k=3):
    return nn.Conv2d(i, o, k, padding=k // 2)


class ConvGRU(nn.Module):
    def __init__(self, cin, c):
        super().__init__()
        self.zr = conv(cin + c, 2 * c)
        self.h = conv(cin + c, c)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.zr(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.h(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


class Memory(nn.Module):
    """Recurrent state over LR frames t-K..t-1, warped into frame t with the motion buffer."""

    def __init__(self, c=64):
        super().__init__()
        self.c = c
        self.enc = nn.Sequential(conv(3, c), nn.SiLU(), conv(c, c), nn.SiLU())
        self.gru = ConvGRU(c, c)

    def forward(self, lr, mo):
        # lr [B,K+1,3,h,w] in [0,1] (frames t-K..t), mo [B,K,2,h,w] raw fraction (motion[t-K+1..t])
        B, K1, _, h, w = lr.shape
        K = K1 - 1
        state = lr.new_zeros(B, self.c, h, w)
        for j in range(K):  # frame t-K+j
            if j > 0:
                state = warp_to_current(state, mo[:, j - 1], LR_HW)  # advance state to frame t-K+j
            state = self.gru(self.enc(lr[:, j] * 2 - 1), state)
        return warp_to_current(state, mo[:, K - 1], LR_HW)  # into frame t


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = conv(c, c), conv(c, c)

    def forward(self, x):
        return x + self.b(F.silu(self.a(F.silu(x))))


class Detail(nn.Module):
    def __init__(self, mem_c=64, c=160, blocks=6, mem=True):
        super().__init__()
        self.mem = Memory(mem_c) if mem else None
        self.mem_c = mem_c
        self.inp = conv(192 + 3 + mem_c, c)
        self.body = nn.Sequential(*[Res(c) for _ in range(blocks)])
        self.out = conv(c, 192)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def memory(self, lr, mo, zero=False):
        if self.mem is None or zero:
            return lr.new_zeros(lr.shape[0], self.mem_c, lr.shape[-2], lr.shape[-1])
        return self.mem(lr, mo)

    def decode(self, y0, lr_cur, m):
        # y0 [B,3,8h,8w] in [0,1]; lr_cur [B,3,h,w]; m [B,C,h,w]
        x = torch.cat([F.pixel_unshuffle(y0 * 2 - 1, 8), lr_cur * 2 - 1, m], 1)
        r = self.out(self.body(self.inp(x)))
        return y0 + 0.25 * F.pixel_shuffle(r, 8)

    def forward(self, y0, lr, mo, zero=False):
        return self.decode(y0, lr[:, -1], self.memory(lr, mo, zero))


# ------------------------------------------------------------------------------------------------ loss / metrics
def hf_energy(gt):
    """Local high-frequency energy of GT luminance [B,1,H,W] (same as tools/history_gain_map.py)."""
    y = (0.299 * gt[:, 0] + 0.587 * gt[:, 1] + 0.114 * gt[:, 2])[:, None]
    blur = F.avg_pool2d(F.pad(y, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    return F.avg_pool2d(F.pad((y - blur).abs(), (3, 3, 3, 3), mode="reflect"), 7, stride=1)


def weights(gt, lam):
    h = hf_energy(gt)
    return 1 + lam * (h / (h.mean((1, 2, 3), keepdim=True) + 1e-6)).clamp(max=5.0)


def wmse(pred, gt, lam):
    w = weights(gt, lam)
    return (w * (pred - gt) ** 2).mean(1, keepdim=True).sum() / w.sum()


def psnr(mse):
    return float(-10 * np.log10(max(mse, 1e-12)))


def tt(x, dev):  # uint8 [B,H,W,3] -> float [B,3,H,W]
    return torch.from_numpy(np.ascontiguousarray(x)).to(dev).permute(0, 3, 1, 2).float() / 255


def batch_hist(D, items, K, dev):
    lr, mo = zip(*[D.history(vi, t, K) for vi, t, _ in items])
    lr = tt(np.concatenate(lr), dev).view(len(items), K + 1, 3, *LR_HW)
    mo = torch.from_numpy(np.stack(mo)).to(dev).float()
    return lr, mo


# ------------------------------------------------------------------------------------------------ eval
@torch.no_grad()
def evaluate(models, V, K, dev, hf_q=0.8, seed=0):
    rng = np.random.RandomState(seed)
    A, B = models["A"].eval(), models["B"].eval()
    acc = {}

    def add(name, pred, gt, y0=None):
        h = hf_energy(gt)
        thr = torch.quantile(h.flatten(1), hf_q, dim=1)[:, None, None, None]
        hf = (h >= thr).float()
        se = ((pred - gt) ** 2).mean(1, keepdim=True)
        a = acc.setdefault(name, dict(psnr=[], hf=[], flat=[], full=[]))
        for b in range(pred.shape[0]):
            m = se[b].mean().item()
            a["full"].append(m); a["psnr"].append(psnr(m))
            a["hf"].append((se[b] * hf[b]).sum().item() / hf[b].sum().item())
            a["flat"].append((se[b] * (1 - hf[b])).sum().item() / (1 - hf[b]).sum().item())

    n_vid = len(V.meta)
    for k0 in range(0, len(V.items), 1):
        vi, t, r = V.items[k0]
        items = [(vi, t, r)]
        gt, y0 = tt(V.gt[r:r + 1], dev), tt(V.y0[r:r + 1], dev)
        lr, mo = batch_hist(V, items, K, dev)
        add("ctx0", y0, gt)
        if V.y4 is not None:
            add("ctx4(ref)", tt(V.y4[r:r + 1], dev), gt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            add("A current-only", A(y0, lr, mo, zero=True).float().clamp(0, 1), gt)
            add("B correct history", B(y0, lr, mo).float().clamp(0, 1), gt)
            add("B zeroed history", B(y0, lr, mo, zero=True).float().clamp(0, 1), gt)
            # shuffled: history from another video at the same frame index
            vj = (vi + 1) % n_vid
            tj = min(t, V.meta[vj]["n"] - 1)
            lr2, mo2 = batch_hist(V, [(vj, tj, 0)], K, dev)
            lr2 = torch.cat([lr2[:, :-1], lr[:, -1:]], 1)  # keep current LR frame, shuffle only the history
            add("B shuffled (other video)", B(y0, lr2, mo2).float().clamp(0, 1), gt)
            # shuffled in time: history from the same video, >=40 frames away
            n = V.meta[vi]["n"]
            cands = [u for u in range(K, n) if abs(u - t) >= 40]
            tk = int(rng.choice(cands))
            lr3, mo3 = batch_hist(V, [(vi, tk, 0)], K, dev)
            lr3 = torch.cat([lr3[:, :-1], lr[:, -1:]], 1)
            add("B shuffled (same video, other time)", B(y0, lr3, mo3).float().clamp(0, 1), gt)
    res = {}
    for k, a in acc.items():
        res[k] = dict(psnr=float(np.mean(a["psnr"])), mse_full=float(np.mean(a["full"])), mse_hf=float(np.mean(a["hf"])),
                      mse_flat=float(np.mean(a["flat"])), psnr_hf=psnr(np.mean(a["hf"])), psnr_flat=psnr(np.mean(a["flat"])))
    return res


def show(res):
    base = res["ctx0"]
    print(f"{'':38s} {'PSNR':>7s} {'dPSNR':>7s} {'HF psnr':>8s} {'dHF':>6s} {'flat psnr':>9s} {'dflat':>6s}")
    for k, v in res.items():
        print(f"{k:38s} {v['psnr']:7.3f} {v['psnr']-base['psnr']:+7.3f} {v['psnr_hf']:8.3f} {v['psnr_hf']-base['psnr_hf']:+6.3f} "
              f"{v['psnr_flat']:9.3f} {v['psnr_flat']-base['psnr_flat']:+6.3f}")


# ------------------------------------------------------------------------------------------------ train
def train(a):
    dev = "cuda"
    torch.manual_seed(0); np.random.seed(0)
    Tr = Data(a.data, "train", mmap=not a.ram)
    V = Data(a.data, "val", mmap=False)
    K = a.k
    models = {"A": Detail(mem=False).to(dev), "B": Detail(mem=True).to(dev)}
    for n, m in models.items():
        print(n, sum(p.numel() for p in m.parameters()) / 1e6, "M params")
    mem_p = sum(p.numel() for p in models["B"].mem.parameters()) / 1e6
    print("memory encoder params", mem_p, "M")
    opts = {n: torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4) for n, m in models.items()}
    scheds = {n: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=a.lr, total_steps=a.steps, pct_start=0.03) for n, o in opts.items()}
    items = Tr.items
    cs = a.crop  # LR crop
    t0 = time.time()
    ema = {"A": None, "B": None}
    os.makedirs(a.out, exist_ok=True)
    for step in range(1, a.steps + 1):
        sel = [items[i] for i in np.random.randint(0, len(items), a.batch)]
        lr, mo = batch_hist(Tr, sel, K, dev)
        ys0, gts = [], []
        ys, xs = np.random.randint(0, LR_HW[0] - cs + 1, a.batch), np.random.randint(0, LR_HW[1] - cs + 1, a.batch)
        for (vi, t, r), y_, x_ in zip(sel, ys, xs):
            sl = (slice(y_ * 8, (y_ + cs) * 8), slice(x_ * 8, (x_ + cs) * 8))
            ys0.append(Tr.y0[r][sl]); gts.append(Tr.gt[r][sl])
        y0 = tt(np.stack(ys0), dev); gt = tt(np.stack(gts), dev)
        if np.random.rand() < 0.5:  # flip augmentation would break warping/motion; none
            pass
        for n in ("A", "B"):
            m = models[n].train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if n == "B":
                    mem = m.memory(lr, mo)
                else:
                    mem = m.memory(lr, mo, zero=True)
                mem = torch.stack([mem[b, :, y_:y_ + cs, x_:x_ + cs] for b, (y_, x_) in enumerate(zip(ys, xs))])
                lrc = torch.stack([lr[b, -1, :, y_:y_ + cs, x_:x_ + cs] for b, (y_, x_) in enumerate(zip(ys, xs))])
                pred = m.decode(y0, lrc, mem)
            loss = wmse(pred.float(), gt, a.lam)
            opts[n].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opts[n].step(); scheds[n].step()
            ema[n] = loss.item() if ema[n] is None else 0.98 * ema[n] + 0.02 * loss.item()
        if step % 100 == 0:
            base = float(wmse(y0, gt, a.lam))
            print(f"step {step} lossA {ema['A']:.6f} lossB {ema['B']:.6f} (ctx0 on batch {base:.6f}) {time.time()-t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(models, V, K, dev)
            print(f"=== eval @ {step}"); show(res)
            json.dump(res, open(f"{a.out}/eval_step{step}.json", "w"), indent=1)
            torch.save({n: m.state_dict() for n, m in models.items()}, f"{a.out}/models.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default="./data/960/dove_conditioned_960p_grid_x8")
    p.add_argument("--train_ctx0", default="./results/ctx0_train")
    p.add_argument("--val_ctx0", default="./results/ctxkv4-control/ctx0/val")
    p.add_argument("--val_ctx4", default="./results/ctxkv4-ref-tokpfproj/ctx4/val")
    p.add_argument("--max_frames", type=int, default=96)
    p.add_argument("--first", type=int, default=4)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--val_stride", type=int, default=8)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--k", type=int, default=K_DEFAULT)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--crop", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--lam", type=float, default=1.0)
    t.add_argument("--eval_every", type=int, default=5000)
    t.add_argument("--ram", action="store_true", help="load train arrays fully into RAM instead of memmap")
    args = ap.parse_args()
    {"prep": prep, "train": train}[args.cmd](args)
