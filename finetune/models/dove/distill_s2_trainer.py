"""Distil the causal-band DOVE teacher into a ~10% pruned student (see ``distill_student.py``).

Runs inside the normal Trainer loop (training_type ``sft``: every student weight trains, saved as ``transformer_sft.pt``
plus ``depth_cross_attn.pt`` / ``motion_cross_attn.pt`` / ``patch_io.pt``; ``student_config.json`` is written to the
output dir). No VAE / text encoder: the loss is entirely in latent space, on the data the teacher was trained on
(per-frame LR latents from ``lr_latent_proj``, depth, motion, cached empty-prompt embedding).

loss = mse(x0_student, x0_teacher)                      one-step latent prediction (what the decoder sees)
     + frame_diff * L1(temporal diff of x0)             keeps frame-to-frame behaviour (what the teacher's frame_diff loss did)
     + feat * mean_l nmse(student block l, teacher block k_l[kept channels])   free, projection-less feature matching

Configuration is via environment variables (set by finetune/train_distill.sh):
  DISTILL_TEACHER_DIR  teacher checkpoint dir (LoRA + conditioners + patch_io)        [required]
  STUDENT_LAYERS / STUDENT_HEADS    student depth / heads (default 12 / 24)
  STUDENT_CONST_TEXT (1)  text-free student: learned constant text K/V, no text stream
  DISTILL_FEAT_WEIGHT (1.0)  DISTILL_FRAME_DIFF_WEIGHT (1.0)  DISTILL_LOSS_FRAMES (0 = all frames)
  STUDENT_INIT_DIR     warm start from an earlier student checkpoint (weights only; optimizer restarts)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline
from typing_extensions import override

from finetune.datasets import PairedRealSRDataset
from finetune.schemas import Components
from finetune.utils import unwrap_model

from ..utils import register
from .depth_cross_attn import latent_token_grid, load_depth_cross_attn
from .distill_student import (
    STUDENT_CONFIG_FILE,
    StudentConfig,
    build_student_bundle,
    count_params,
    load_teacher,
)
from .lora_one_s2_trainer import DOVES2Trainer
from .motion_cross_attn import load_motion_cross_attn
from .sft_utils import load_sft
from .temporal_patch import load_patch_io

VAE_SCALE = 8  # spatial compression of the CogVideoX VAE


class DOVES2DistillTrainer(DOVES2Trainer):
    UNLOAD_LIST: list = []

    @override
    def load_components(self) -> Components:
        a = self.args
        teacher_dir = os.environ.get("DISTILL_TEACHER_DIR")
        if not teacher_dir:
            raise ValueError("Set DISTILL_TEACHER_DIR to the teacher checkpoint directory.")
        if not (a.causal_attention and a.temporal_patch_one and a.lr_latent_proj):
            raise ValueError("Distillation needs --causal_attention, --temporal_patch_one and --lr_latent_proj.")
        if a.init_lora_from is not None or a.init_depth_cross_attn_from is not None or a.init_motion_cross_attn_from is not None:
            raise ValueError("Do not pass --init_*_from: the student is built from DISTILL_TEACHER_DIR.")
        self.cfg = StudentConfig(
            layers=int(os.environ.get("STUDENT_LAYERS", 12)), heads=int(os.environ.get("STUDENT_HEADS", 24)),
            sr_noise_step=a.sr_noise_step, depth_cross_hidden=a.depth_cross_hidden,
            depth_cross_window=a.depth_cross_window, depth_cross_subpatch=a.depth_cross_subpatch,
            sr_scale=int(a.sr_scale), motion_at_hr=a.motion_at_hr, use_depth=bool(a.use_depth_cross_attn),
        )
        self.feat_weight = float(os.environ.get("DISTILL_FEAT_WEIGHT", 1.0))
        self.diff_weight = float(os.environ.get("DISTILL_FRAME_DIFF_WEIGHT", 1.0))
        self.loss_frames = int(os.environ.get("DISTILL_LOSS_FRAMES", 0))

        self.teacher, self.teacher_depth, self.teacher_motion = load_teacher(
            a.model_path, teacher_dir, sr_scale=int(a.sr_scale), depth_cross_hidden=a.depth_cross_hidden,
            depth_cross_window=a.depth_cross_window, depth_cross_subpatch=a.depth_cross_subpatch,
            motion_at_hr=a.motion_at_hr, causal=True, use_depth=self.cfg.use_depth,
        )
        from safetensors.torch import load_file

        prompt_file = Path(a.data_root) / "cache" / a.prompt_cache / "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors"
        if not prompt_file.is_file():
            raise FileNotFoundError(f"empty-prompt embedding not found: {prompt_file}")
        self.cfg.const_text = os.environ.get("STUDENT_CONST_TEXT", "1") == "1"
        student, depth, motion, self.idx = build_student_bundle(
            self.teacher, self.teacher_depth, self.teacher_motion, self.cfg,
            prompt=load_file(str(prompt_file))["prompt_embedding"],
        )
        init_dir = os.environ.get("STUDENT_INIT_DIR")
        if init_dir:
            load_sft(student, init_dir)
            load_patch_io(student, init_dir)
            if depth is not None:
                load_depth_cross_attn(depth, Path(init_dir) / "depth_cross_attn.pt")
            load_motion_cross_attn(motion, Path(init_dir) / "motion_cross_attn.pt")
        teacher_total = count_params(self.teacher, self.teacher_depth, self.teacher_motion)
        student_total = count_params(student, depth, motion)
        print(f"[distill] student {count_params(student)/1e6:.0f}M DiT + {(student_total-count_params(student))/1e6:.0f}M "
              f"conditioners = {student_total/teacher_total:.1%} of the teacher; layers {self.cfg.teacher_layers}")

        components = Components()
        components.pipeline_cls = CogVideoXPipeline
        components.transformer = student
        components.depth_cross_attn = depth
        components.motion_cross_attn = motion
        components.scheduler = CogVideoXDPMScheduler.from_pretrained(str(a.model_path), subfolder="scheduler")
        self._teacher_on_device = False
        self._capture = False
        self._hooks_ready = False
        return components

    @override
    def prepare_models(self) -> None:
        super().prepare_models()
        out = Path(self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / STUDENT_CONFIG_FILE).write_text(self.cfg.to_json())

    @override
    def prepare_dataset(self) -> None:
        # No VAE / text encoder needed: latents come from lr_latent_proj, prompts from the cache.
        self.dataset = PairedRealSRDataset(
            **(self.args.model_dump()), device=self.accelerator.device, max_num_frames=self.state.train_frames,
            height=self.state.train_height, width=self.state.train_width, trainer=self,
        )
        self.data_loader = torch.utils.data.DataLoader(
            self.dataset, collate_fn=self.collate_fn, batch_size=self.args.batch_size,
            num_workers=self.args.num_workers, pin_memory=self.args.pin_memory, shuffle=True,
        )

    @override
    def encode_video(self, video):
        raise RuntimeError("distillation does not use the VAE")

    @override
    def encode_text(self, prompt):
        raise RuntimeError("Missing cached prompt embedding (prompt_embeddings/); distillation has no text encoder.")

    # -------------------------------------------------------------------------------------------------------------
    def _ensure_teacher(self, device) -> None:
        if not self._teacher_on_device:
            for m in (self.teacher, self.teacher_depth, self.teacher_motion):
                if m is not None:
                    m.to(device)
            self._teacher_on_device = True

    def _register_feature_hooks(self) -> None:
        student = unwrap_model(self.accelerator, self.components.transformer)
        self._feat_s, self._feat_t = {}, {}

        def make(store, key):
            def hook(_module, _inputs, output):
                if self._capture:
                    store[key] = output[0]
            return hook

        for i, k in enumerate(self.cfg.teacher_layers):
            student.transformer_blocks[i].register_forward_hook(make(self._feat_s, i))
            self.teacher.transformer_blocks[k].register_forward_hook(make(self._feat_t, i))
        self._hooks_ready = True

    def _teacher_kwargs(self, depths, motions, latent, dtype) -> dict:
        cfg = self.teacher.config
        packed = {"causal_token_grid": latent_token_grid(latent, cfg.patch_size, cfg.patch_size_t)}
        if self.args.causal_band > 0:
            packed["causal_band"] = int(self.args.causal_band)
        if depths is not None and self.teacher_depth is not None:
            packed.update(self.teacher_depth.attention_kwargs(
                depths.to(latent.device, dtype), latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype))
        if motions is not None:
            packed.update(self.teacher_motion.attention_kwargs(
                motions.to(latent.device, dtype), latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype))
        return packed

    @override
    def compute_loss(self, batch):
        args, device = self.args, self.accelerator.device
        self._ensure_teacher(device)
        if not self._hooks_ready:
            self._register_feature_hooks()
        prof = os.environ.get("DISTILL_PROFILE") == "1"
        if prof:
            import time
            def _tick():
                torch.cuda.synchronize()
                return time.time()
            t_enter = _tick()
            if getattr(self, "_prof_last", None) is not None:
                print(f"[prof] since_last_call(data+backward+opt)={t_enter - self._prof_last:.3f}s", flush=True)

        with torch.no_grad():
            lq_latent = self._project_lr_latents(batch)  # [B,16,F,h,w]
        depths = batch.get("depths") if isinstance(batch.get("depths"), torch.Tensor) else None
        motions = batch.get("motions") if isinstance(batch.get("motions"), torch.Tensor) else None
        prompt = batch["prompt_embeddings"]
        batch_size, _, frames, height, width = lq_latent.shape
        prompt = prompt.view(batch_size, prompt.shape[1], -1)
        lat = lq_latent.permute(0, 2, 1, 3, 4)  # [B,F,C,h,w]
        timesteps = torch.full((batch_size,), args.sr_noise_step, dtype=torch.long, device=device)
        rotary = self.prepare_rotary_positional_embeddings(
            height=height * VAE_SCALE, width=width * VAE_SCALE, num_frames=frames,
            transformer_config=self.state.transformer_config, vae_scale_factor_spatial=VAE_SCALE, device=device,
        )

        # Teacher: frozen, bf16, same inputs.
        with torch.no_grad():
            self._capture = True
            t_pred = self.teacher(
                hidden_states=lat.to(torch.bfloat16), encoder_hidden_states=prompt.to(torch.bfloat16),
                timestep=timesteps, image_rotary_emb=rotary,
                attention_kwargs=self._teacher_kwargs(
                    depths, motions, lq_latent, torch.bfloat16), return_dict=False,
            )[0]
            self._capture = False
            x0_t = self.components.scheduler.get_velocity(t_pred.float(), lat.float(), timesteps)

        if prof:
            t_teacher = _tick()
        # Student.
        kwargs = self._conditioning_attention_kwargs(depths, motions, lq_latent, training=True, dtype=lq_latent.dtype)
        self._capture = True
        s_pred = self.components.transformer(
            hidden_states=lat, encoder_hidden_states=prompt.to(lat.dtype), timestep=timesteps,
            image_rotary_emb=rotary, attention_kwargs=kwargs, return_dict=False,
        )[0]
        self._capture = False  # must be off before backward: checkpointing re-runs the blocks
        if prof:
            t_student = _tick()
        x0_s = self.components.scheduler.get_velocity(s_pred.float(), lat.float(), timesteps)

        if self.loss_frames > 0 and frames > self.loss_frames:
            x0_s, x0_t = x0_s[:, -self.loss_frames:], x0_t[:, -self.loss_frames:]
        mse = F.mse_loss(x0_s, x0_t)
        loss = mse
        logs = {"mse_x0": mse.detach().item()}
        if self.diff_weight > 0 and x0_s.shape[1] > 1:
            diff = F.l1_loss(x0_s[:, 1:] - x0_s[:, :-1], x0_t[:, 1:] - x0_t[:, :-1])
            loss = loss + self.diff_weight * diff
            logs["frame_diff"] = diff.detach().item()
        if self.feat_weight > 0:
            hid = self.idx["hidden"].to(device)
            feat = 0.0
            for i in range(self.cfg.layers):
                t_f = self._feat_t[i].float()[..., hid]
                s_f = self._feat_s[i].float()
                feat = feat + F.mse_loss(s_f, t_f) / t_f.pow(2).mean().clamp_min(1e-6)
            feat = feat / self.cfg.layers
            loss = loss + self.feat_weight * feat
            logs["feat"] = feat.detach().item()
        self._feat_s.clear()
        self._feat_t.clear()
        logs["loss"] = loss.detach().item()
        if prof:
            t_end = _tick()
            print(f"[prof] teacher_fwd={t_teacher - t_enter:.3f}s student_fwd={t_student - t_teacher:.3f}s "
                  f"loss_feat={t_end - t_student:.3f}s mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
            self._prof_last = _tick()
        return loss, logs


register("dove-s2-distill", "sft", DOVES2DistillTrainer)
