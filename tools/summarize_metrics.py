#!/usr/bin/env python3
"""Mean val metrics (and mean seconds/window from log.txt when present) for ablation result dirs.

Usage: summarize_metrics.py LABEL=DIR [LABEL=DIR ...]   (DIR holds metrics_*.json, e.g. <root>/ctx4/val)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

print(f"{'run':24s} {'psnr':>7s} {'ssim':>7s} {'lpips':>7s} {'dists':>7s} {'s/frame':>8s}")
for spec in sys.argv[1:]:
    label, _, folder = spec.partition("=")
    folder = Path(folder)
    files = sorted(folder.glob("metrics_*.json"))
    if not files:
        print(f"{label:24s} (no metrics in {folder})")
        continue
    per = json.loads(files[-1].read_text())["per_sample"]
    cols = [np.mean([v[m] for v in per.values()]) for m in ("psnr", "ssim", "lpips", "dists")]
    sec = "-"
    log = folder.parent / "log.txt"
    if log.is_file():
        times = [float(m.group(2)) for m in re.finditer(r"window (\d+) wrote .*?; ([\d.]+)s since last", log.read_text())
                 if int(m.group(1)) >= 10]
        if times:
            sec = f"{np.mean(times):.2f}"
    print(f"{label:24s} {cols[0]:7.3f} {cols[1]:7.4f} {cols[2]:7.4f} {cols[3]:7.4f} {sec:>8s}")
