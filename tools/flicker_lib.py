"""Temporal-flicker statistics for a (pred, GT) video pair, accumulated frame by frame on the GPU (frames are float tensors [3,H,W] in 0..255).

Per pair of consecutive frames (dP = P_t - P_{t-1}, dG likewise):
  dE      mean |dP - dG|                       temporal-change error (0 = same frame-to-frame change as GT)
  dE_lp   same on 4x avg-pooled frames         low-frequency (blob / brightness) flicker only
  ratio   mean |dP| / mean |dG|                temporal energy relative to GT (> 1: the prediction moves more than the GT)
  sflick  mean |dP| where |dG| < 4 (all channels)  flicker in regions the GT keeps still (the most visible kind)
  gstat   mean |dG| over the same mask         GT's own change there (the floor)
  accP/G  mean |P_t - 2P_{t-1} + P_{t-2}|     second difference (jitter); accratio = accP / accG
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

KEYS = ("dE", "dE_lp", "pd", "gd", "sflick", "gstat", "accP", "accG")


class FlickerAcc:
    def __init__(self):
        self.s = {k: 0.0 for k in KEYS}
        self.n = self.nm = self.na = 0
        self.p1 = self.p2 = self.g1 = self.g2 = None

    @torch.no_grad()
    def update(self, P: torch.Tensor, G: torch.Tensor):
        if self.p1 is not None:
            dP, dG = P - self.p1, G - self.g1
            s = self.s
            s["dE"] += (dP - dG).abs().mean().item()
            s["dE_lp"] += (F.avg_pool2d(dP[None], 4) - F.avg_pool2d(dG[None], 4)).abs().mean().item()
            s["pd"] += dP.abs().mean().item(); s["gd"] += dG.abs().mean().item()
            m = dG.abs().amax(0) < 4.0
            if m.any():
                s["sflick"] += dP.abs().mean(0)[m].mean().item(); s["gstat"] += dG.abs().mean(0)[m].mean().item(); self.nm += 1
            self.n += 1
            if self.p2 is not None:
                s["accP"] += (P - 2 * self.p1 + self.p2).abs().mean().item(); s["accG"] += (G - 2 * self.g1 + self.g2).abs().mean().item(); self.na += 1
        self.p2, self.g2, self.p1, self.g1 = self.p1, self.g1, P, G

    def result(self) -> dict:
        s, n, nm, na = self.s, max(self.n, 1), max(self.nm, 1), max(self.na, 1)
        r = {"dE": s["dE"] / n, "dE_lp": s["dE_lp"] / n, "ratio": s["pd"] / max(s["gd"], 1e-9), "sflick": s["sflick"] / nm, "gstat": s["gstat"] / nm,
             "accP": s["accP"] / na, "accG": s["accG"] / na, "accratio": s["accP"] / max(s["accG"], 1e-9), "pairs": self.n}
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
