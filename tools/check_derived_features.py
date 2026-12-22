# Public release: replaced machine-specific paths with portable defaults.
"""Train-style (dataset crop, unpadded, derive_clip) vs stream-style (prepare_window, padded, per-frame residuals) derived features."""
import sys, types, numpy as np, torch, av
sys.path.insert(0, "."); sys.path.insert(0, "slurm")
sys.argv = ["x", "--input-dir", "x", "--output-dir", "y", "--model-path", "pretrained_models/DOVE", "--upscale", "8", "--condition-frames", "8", "--depth-scale", "0.05279541015625",
            "--motion-scale", "0.035980224609375", "--per-frame-latents", "--lr-latent-proj", "x", "--tile-height", "0", "--tile-width", "0"]
import dove_sliding_window as sw
from finetune.models.dove.buffer_features import derive_clip, residuals
args = sw.parse_args()
D = "./data/dove_conditioned_960p_grid_x8"; v = "xess_2026-08-11-17-23-50_2560x1440_rgb"; S, N = 20, 10
c = av.open(f"{D}/videos/LQ-grid-x8/{v}.mkv"); fr = []
for i, f in enumerate(c.decode(video=0)):
    if i < S: continue
    fr.append(f.to_ndarray(format="rgb24"))
    if len(fr) >= N: break
dep = np.load(f"{D}/conditions/depth/{v}.npy", mmap_mode="r")[S:S + N].astype(np.float32); mot = np.load(f"{D}/conditions/motion_nn/{v}.npy", mmap_mode="r")[S:S + N].astype(np.float32)
# train style
lr = torch.from_numpy(np.stack(fr)).permute(3, 0, 1, 2)[None].float() / 255 * 2 - 1       # [1,3,F,h,w]
dn = (torch.from_numpy(dep) / args.depth_scale).clamp(0, 1).permute(1, 0, 2, 3)[None]      # [1,1,F,h,w]
mn = (torch.from_numpy(mot) / args.motion_scale).clamp(-1, 1).permute(1, 0, 2, 3)[None]
ft = derive_clip(dn, mn, lr, args.motion_scale)                                            # [1,3,F,h,w]
# stream style (same code path as FrameStreamRunner.push)
prev = None; fs = []
for t in range(N):
    video, depth_t, motion_t, _, ph, pw = sw.prepare_window([fr[t]], None, [dep[t]], args, [mot[t]], align_temporal=False, video_tail=1, lr_only=True)
    gray = video[:, :, 0].float().mean(1, keepdim=True)
    d = torch.from_numpy(dep[t]).float()[None]; d = torch.nn.functional.pad(d, (0, motion_t.shape[-1] - d.shape[-1], 0, motion_t.shape[-2] - d.shape[-2]), mode="replicate")
    d = (d / args.depth_scale).clamp(0, 1); m = motion_t[:, :, 0].float()
    pd, pg = prev if prev else (None, None)
    fs.append(residuals(d if pd is not None else None, pd, gray, pg, m, args.motion_scale)); prev = (d, gray)
fs = torch.stack(fs, 2)[..., :ft.shape[-2], :ft.shape[-1]]
print("shapes", tuple(ft.shape), tuple(fs.shape))
for k, n in enumerate(["|motion|", "depth residual", "LR residual"]):
    e = (ft[:, k] - fs[:, k]).abs()
    print(f"{n:15s} train mean {ft[:, k].mean():.4f} stream mean {fs[:, k].mean():.4f}  max|diff| {e.max():.2e}  mean|diff| {e.mean():.2e}  (interior max {e[..., 1:-1, 1:-1].max():.2e})")
