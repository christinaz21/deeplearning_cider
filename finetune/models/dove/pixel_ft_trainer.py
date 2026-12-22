"""Pixel-space fine-tune of a distilled student + its single-frame decoder (``tae1f.TAE1F``), jointly.

The latent-MSE distillation only matches the teacher's latents; the decoder never sees what the student produces. Here the student
runs on banded-causal clips exactly as in distillation, the last ``PIXEL_FRAMES`` frames' x0 latents go through the (trainable)
decoder and the result is scored against the HQ crop:

    loss = L1 + lpips_w * LPIPS + dists_w * DISTS + temp_w * L1(temporal difference of decoded frames vs HQ)  [+ l2sp * ||theta - theta0||^2]

Optional P2-style ground-truth latent loss (PIXEL_LAT_W > 0): MSE(x0_student, scaling * E(HQ)) + PIXEL_LATDIFF_W * L1(temporal diff) on the same last-k frames, where E is the frozen stock VAE,
single-frame encode, posterior mode (exactly how P1b's latents and the per-frame path are built). It anchors the student in latent space while the pixel losses sharpen it; no teacher needed.

No teacher is loaded (cheap, ~1 GB host RAM instead of ~11 GB). The decoder is attached as ``student.pix_decoder`` so the stock
trainer optimises and saves it inside ``transformer_sft.pt`` (``sft_utils.load_sft`` ignores those keys;
``tools/export_pix_decoder.py`` extracts them for the stream).

Env: STUDENT_INIT_DIR (student checkpoint dir) [required], PIXEL_DECODER (TAE1F state dict) [required], STUDENT_CONFIG_FILE
(default <init dir>/../student_config.json), PIXEL_FRAMES (6), PIXEL_LPIPS_W (0.5), PIXEL_DISTS_W (0.5), PIXEL_TEMP_W (0.5), PIXEL_L2SP (0), PIXEL_LAT_W (0: weight of the P2-style latent loss, see below), PIXEL_LATDIFF_W (0.5, weight of the frame-diff L1 inside it), PIXEL_COND (on|off: off trains with the depth/motion branches disabled).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline, CogVideoXTransformer3DModel
from typing_extensions import override

from finetune.schemas import Components
from finetune.utils import unwrap_model

from ..utils import register
from .depth_cross_attn import load_depth_cross_attn
from .distill_s2_trainer import DOVES2DistillTrainer, VAE_SCALE
from .distill_student import STUDENT_CONFIG_FILE, StudentConfig, load_teacher, student_skeleton
from .motion_cross_attn import extend_motion_channels, load_motion_cross_attn
from .buffer_features import NUM_FEATURES, derive_clip
from .sft_utils import load_sft
from .temporal_patch import load_patch_io
from .tae1f import TAE1F


class DOVES2PixelTrainer(DOVES2DistillTrainer):
    UNLOAD_LIST: list = []

    @override
    def load_components(self) -> Components:
        a = self.args
        init_dir = os.environ.get("STUDENT_INIT_DIR")
        dec_path = os.environ.get("PIXEL_DECODER")
        if not init_dir or not dec_path:
            raise ValueError("Set STUDENT_INIT_DIR and PIXEL_DECODER.")
        init_dir = Path(init_dir)
        cfg_file = Path(os.environ.get("STUDENT_CONFIG_FILE", init_dir.parent / STUDENT_CONFIG_FILE))
        self.cfg = StudentConfig.from_file(cfg_file)
        teacher_config = dict(CogVideoXTransformer3DModel.load_config(a.model_path, subfolder="transformer"))
        student, depth, motion = student_skeleton(teacher_config, self.cfg)
        if not load_sft(student, init_dir):
            raise FileNotFoundError(f"no transformer_sft.pt in {init_dir}")
        load_patch_io(student, init_dir)
        if depth is not None:
            load_depth_cross_attn(depth, init_dir / "depth_cross_attn.pt")
        load_motion_cross_attn(motion, init_dir / "motion_cross_attn.pt")
        self.derived = os.environ.get("DERIVED_FEATS", "0") == "1" or motion.encoder.in_channels > 2
        if self.derived:  # derived temporal features (buffer_features.py) as extra, zero-initialised motion-branch inputs
            extend_motion_channels(motion, NUM_FEATURES)
        dec = TAE1F()
        dec.load_state_dict(torch.load(dec_path, map_location="cpu", weights_only=True))
        student.pix_decoder = dec  # trained and saved with the transformer
        self.scaling = float(json.load(open(Path(a.model_path) / "vae" / "config.json"))["scaling_factor"])
        self.k = int(os.environ.get("PIXEL_FRAMES", 6))
        self.w = {n: float(os.environ.get(f"PIXEL_{n.upper()}_W", d)) for n, d in (("lpips", 0.5), ("dists", 0.5), ("temp", 0.5))}
        self.l2sp = float(os.environ.get("PIXEL_L2SP", 0))
        self.grid_w = float(os.environ.get("PIXEL_GRID_W", 0))
        self._anchor = None
        self._metrics = None
        self.lat_w = float(os.environ.get("PIXEL_LAT_W", 0))
        self.latdiff_w = float(os.environ.get("PIXEL_LATDIFF_W", 0.5))
        self._vae = None
        # Optional teacher-in-the-loop targets (PIXEL_TEACH_W>0): frozen dense teacher (DISTILL_TEACHER_DIR) forward on the same inputs, its x0 decoded
        # with the frozen P1b TAE1F; the student's decoded frames are pulled to those frames (L1 + LPIPS + DISTS) and its x0 to the teacher x0 (MSE).
        self.teach_w = float(os.environ.get("PIXEL_TEACH_W", 0))
        self.teach_lat_w = float(os.environ.get("PIXEL_TEACH_LAT_W", 1.0))
        self._teacher_on_device = False
        if self.teach_w > 0:
            tdir = os.environ.get("DISTILL_TEACHER_DIR")
            if not tdir:
                raise ValueError("PIXEL_TEACH_W>0 needs DISTILL_TEACHER_DIR.")
            self.teacher, self.teacher_depth, self.teacher_motion = load_teacher(
                a.model_path, tdir, sr_scale=int(a.sr_scale), depth_cross_hidden=a.depth_cross_hidden,
                depth_cross_window=a.depth_cross_window, depth_cross_subpatch=a.depth_cross_subpatch,
                motion_at_hr=a.motion_at_hr, causal=True)
            self.teacher_dec = TAE1F()
            self.teacher_dec.load_state_dict(torch.load(os.environ.get("PIXEL_TEACH_DECODER", dec_path), map_location="cpu", weights_only=True))
            self.teacher_dec.eval().requires_grad_(False)

        components = Components()
        components.pipeline_cls = CogVideoXPipeline
        components.transformer = student
        components.depth_cross_attn = depth
        components.motion_cross_attn = motion
        components.scheduler = CogVideoXDPMScheduler.from_pretrained(str(a.model_path), subfolder="scheduler")
        return components

    @staticmethod
    def _grid_ratio(x):
        """[N,3,H,W] in [0,1] -> [N,4] spectral peak ratios (x4, x8, y4, y8): max power in the 5 bins around period 4/8 px over the mean of the
        neighbouring bins just below (ground truth ~1, periodic stipple >>1). Same definition as results/wukong_eval/grid_flicker.py, differentiable."""
        g = x.mean(1)
        g = g - g.mean((-2, -1), keepdim=True)
        H, W = g.shape[-2:]
        win = torch.hann_window(W, periodic=False, device=g.device)[None] * torch.hann_window(H, periodic=False, device=g.device)[:, None]
        P = torch.fft.fft2(g * win).abs() ** 2
        out = []
        for p, n in ((P.mean(-2), W), (P.mean(-1), H)):
            for d in (4, 8):
                c = n // d
                out.append(p[:, c - 2:c + 3].amax(-1) / p[:, c - 12:c - 3].mean(-1).clamp_min(1e-12))
        return torch.stack(out, -1)

    def _pixel_metrics(self, device):
        if self._metrics is None:
            import pyiqa

            lp = pyiqa.create_metric("lpips", device=device, as_loss=True)
            ds = pyiqa.create_metric("dists", device=device, as_loss=True)
            lp.requires_grad_(False)
            ds.requires_grad_(False)
            self._metrics = (lp, ds)
        return self._metrics

    def _hq_latents(self, hq01, device):
        """[B,k,3,H,W] in [0,1] -> frozen stock-VAE single-frame posterior-mode latents in DiT units [B,k,16,H/8,W/8]."""
        if self._vae is None:
            from diffusers import AutoencoderKLCogVideoX

            self._vae = AutoencoderKLCogVideoX.from_pretrained(
                str(self.args.model_path), subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
        b, k = hq01.shape[:2]
        with torch.no_grad():
            x = (hq01.flatten(0, 1) * 2 - 1).unsqueeze(2).to(device, torch.bfloat16)
            lat = torch.cat([self._vae.encode(x[i:i + 2]).latent_dist.mode().squeeze(2) for i in range(0, x.shape[0], 2)])
        return (lat.float() * self.scaling).view(b, k, *lat.shape[1:])

    @override
    def compute_loss(self, batch):
        args, device = self.args, self.accelerator.device
        with torch.no_grad():
            lq_latent = self._project_lr_latents(batch)  # [B,16,F,h,w]
        depths = batch.get("depths") if isinstance(batch.get("depths"), torch.Tensor) else None
        motions = batch.get("motions") if isinstance(batch.get("motions"), torch.Tensor) else None
        if os.environ.get("PIXEL_COND", "on") == "off":  # matched control: train without depth/motion (evaluate with DROP_*_COND=1)
            depths = motions = None
        motions_raw = motions
        if self.derived and motions is not None:
            lr_full = batch["lr_full"].to(device, dtype=torch.float32)
            lq_h, lq_w = motions.shape[-2:]
            crops = []
            for b in range(lr_full.shape[0]):
                top, left = batch["lr_box"][b]
                fr = lr_full[b]
                crops.append(fr[..., top:top + lq_h, left:left + lq_w])
            lr_crop = torch.stack(crops)
            with torch.no_grad():
                feats = derive_clip(depths, motions.to(device, torch.float32), lr_crop, float(args.motion_scale))
            motions = torch.cat([motions.to(device, torch.float32), feats], 1)
        prompt = batch["prompt_embeddings"]
        bsz, _, frames, height, width = lq_latent.shape
        prompt = prompt.view(bsz, prompt.shape[1], -1)
        lat = lq_latent.permute(0, 2, 1, 3, 4)  # [B,F,C,h,w]
        timesteps = torch.full((bsz,), args.sr_noise_step, dtype=torch.long, device=device)
        rotary = self.prepare_rotary_positional_embeddings(
            height=height * VAE_SCALE, width=width * VAE_SCALE, num_frames=frames,
            transformer_config=self.state.transformer_config, vae_scale_factor_spatial=VAE_SCALE, device=device,
        )
        kwargs = self._conditioning_attention_kwargs(depths, motions, lq_latent, training=True, dtype=lq_latent.dtype)
        student = unwrap_model(self.accelerator, self.components.transformer)
        pred = self.components.transformer(
            hidden_states=lat, encoder_hidden_states=prompt.to(lat.dtype), timestep=timesteps,
            image_rotary_emb=rotary, attention_kwargs=kwargs, return_dict=False,
        )[0]
        x0 = self.components.scheduler.get_velocity(pred.float(), lat.float(), timesteps)  # [B,F,C,h,w]
        k = min(self.k, frames)
        rgb_t = x0_t = None
        if self.teach_w > 0:
            self._ensure_teacher(device)
            self.teacher_dec.to(device)
            with torch.no_grad():
                t_pred = self.teacher(
                    hidden_states=lat.to(torch.bfloat16), encoder_hidden_states=prompt.to(torch.bfloat16), timestep=timesteps,
                    image_rotary_emb=rotary, attention_kwargs=self._teacher_kwargs(depths, motions_raw, lq_latent, torch.bfloat16),
                    return_dict=False)[0]
                x0_t = self.components.scheduler.get_velocity(t_pred.float(), lat.float(), timesteps)[:, -k:]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    rgb_t = self.teacher_dec((x0_t / self.scaling).flatten(0, 1))
                rgb_t = rgb_t.float().clamp(0, 1).view(bsz, k, 3, rgb_t.shape[-2], rgb_t.shape[-1])
        z = (x0[:, -k:] / self.scaling).flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rgb = student.pix_decoder(z)
        rgb = rgb.float().clamp(0, 1).view(bsz, k, 3, rgb.shape[-2], rgb.shape[-1])
        gt = ((batch["hq_videos"][:, :, -k:].to(device).float() + 1) / 2).permute(0, 2, 1, 3, 4)  # [B,k,3,H,W]
        l1 = F.l1_loss(rgb, gt)
        lp, ds = self._pixel_metrics(device)
        pf, gf = rgb.flatten(0, 1), gt.flatten(0, 1)
        lpv, dsv = lp(pf, gf).mean(), ds(pf, gf).mean()
        loss = l1 + self.w["lpips"] * lpv + self.w["dists"] * dsv
        logs = {"l1": l1.detach().item(), "lpips": lpv.detach().item(), "dists": dsv.detach().item()}
        if k > 1 and self.w["temp"] > 0:
            tmp = F.l1_loss(rgb[:, 1:] - rgb[:, :-1], gt[:, 1:] - gt[:, :-1])
            loss = loss + self.w["temp"] * tmp
            logs["temp"] = tmp.detach().item()
        if rgb_t is not None:
            tl1 = F.l1_loss(rgb, rgb_t)
            tlp, tds = lp(pf, rgb_t.flatten(0, 1)).mean(), ds(pf, rgb_t.flatten(0, 1)).mean()
            tlat = F.mse_loss(x0[:, -k:], x0_t)
            loss = loss + self.teach_w * (tl1 + self.w["lpips"] * tlp + self.w["dists"] * tds) + self.teach_lat_w * tlat
            logs.update({"t_l1": tl1.detach().item(), "t_lpips": tlp.detach().item(), "t_dists": tds.detach().item(), "t_lat": tlat.detach().item()})
        if self.grid_w > 0:  # penalise periodic 4/8 px stipple beyond what the same HQ crop has
            rp = self._grid_ratio(pf)
            with torch.no_grad():
                rg = self._grid_ratio(gf)
            grid = F.relu(torch.log(rp + 1e-6) - torch.log(rg + 1e-6)).mean()
            loss = loss + self.grid_w * grid
            logs["grid"] = grid.detach().item()
            logs["peak_x8"] = rp[:, 1].mean().detach().item()
        if self.lat_w > 0:
            tgt = self._hq_latents(gt, device)
            pred_x0 = x0[:, -k:]
            lat_mse = F.mse_loss(pred_x0, tgt)
            loss = loss + self.lat_w * lat_mse
            logs["lat_mse"] = lat_mse.detach().item()
            if k > 1 and self.latdiff_w > 0:
                lat_td = F.l1_loss(pred_x0[:, 1:] - pred_x0[:, :-1], tgt[:, 1:] - tgt[:, :-1])
                loss = loss + self.lat_w * self.latdiff_w * lat_td
                logs["lat_diff"] = lat_td.detach().item()
        if self.l2sp > 0:
            if self._anchor is None:
                self._anchor = {n: p.detach().clone() for n, p in student.named_parameters()}
            sp = sum(((p - self._anchor[n].to(p.device)) ** 2).sum() for n, p in student.named_parameters())
            loss = loss + self.l2sp * sp
            logs["l2sp"] = sp.detach().item()
        logs["loss"] = loss.detach().item()
        return loss, logs


register("dove-s2-pixel", "sft", DOVES2PixelTrainer)
