from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import numpy as np
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDPMScheduler,
    CogVideoXPipeline,
    CogVideoXTransformer3DModel,
)
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from PIL import Image
from transformers import AutoTokenizer, T5EncoderModel
from typing_extensions import override

from finetune.schemas import Components
from finetune.trainer import Trainer
from finetune.utils import unwrap_model
from finetune.utils.metric_utils import EdgeDetectionModel

from ..utils import register
from functools import partial
from torchvision import transforms
from diffusers.pipelines.cogvideo.pipeline_output import CogVideoXPipelineOutput
from .rgbd import add_depth_input_channel, append_depth, match_depth_resolution
from .depth_residual import DepthResidualEncoder
from .depth_cross_attn import DepthCrossAttnConditioner, install_depth_cross_attn_processors, latent_token_grid
from .motion_cross_attn import build_motion_cross_attn, load_lr_motion
from .temporal_patch import convert_to_patch_size_t_1
from .lr_latent_proj import load_lr_latent_proj
from .history_cross_attn import HistoryCrossAttnConditioner, current_frame_rotary
from .history_memory import HistoryMemoryKV
from .ctx_kv import CtxKVRecorder, CtxKVState, ctx_rotary
from .warp_input import warped_context, widen_patch_embed
from .mem_compress import build_mem_compress, memory_frames

import pyiqa
import random

class DOVES2Trainer(Trainer):
    UNLOAD_LIST = ["text_encoder", "vae"]

    @override
    def load_components(self) -> Components:
        components = Components()
        model_path = str(self.args.model_path)

        components.pipeline_cls = CogVideoXPipeline

        components.tokenizer = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer")

        components.text_encoder = T5EncoderModel.from_pretrained(
            model_path, subfolder="text_encoder"
        )

        components.transformer = CogVideoXTransformer3DModel.from_pretrained(
            model_path, subfolder="transformer"
        )
        if self.args.temporal_patch_one:
            if self.args.s2_windowed:
                raise ValueError("--temporal_patch_one needs per-frame latents (no --s2_windowed). "
                                 "--causal_attention is allowed: it then means frame-causal over the per-frame tokens.")
            convert_to_patch_size_t_1(components.transformer)
            if self.args.warp_frames > 0:
                widen_patch_embed(components.transformer, self.args.warp_frames * components.transformer.config.in_channels)
            if self.args.mem_compress_frames > 0:
                build_mem_compress(components.transformer, self.args.mem_compress_frames)

        components.vae = AutoencoderKLCogVideoX.from_pretrained(model_path, subfolder="vae")

        components.scheduler = CogVideoXDPMScheduler.from_pretrained(
            model_path, subfolder="scheduler"
        )
        depth_modes = sum(
            bool(x)
            for x in (
                self.args.use_depth_conditioning,
                self.args.use_depth_residual,
                self.args.use_depth_cross_attn,
            )
        )
        if depth_modes > 1:
            raise ValueError(
                "Use only one of --use_depth_conditioning, --use_depth_residual, or --use_depth_cross_attn."
            )
        if self.args.use_depth_conditioning:
            if self.args.is_latent:
                raise ValueError("RGBD depth conditioning requires --is_latent false.")
            add_depth_input_channel(components.vae)
        if self.args.use_depth_residual:
            if self.args.is_latent:
                raise ValueError("Depth residual conditioning requires --is_latent false.")
            if self.args.depth_video_column is None:
                raise ValueError("--depth_video_column is required for --use_depth_residual.")
            latent_channels = getattr(components.transformer.config, "in_channels", 16)
            components.depth_residual = DepthResidualEncoder(
                latent_channels=latent_channels,
                hidden_channels=self.args.depth_residual_hidden,
                fuse_init=self.args.depth_fuse_init,
            )
        if self.args.use_depth_cross_attn:
            if self.args.is_latent:
                raise ValueError("Depth cross-attn conditioning requires --is_latent false.")
            if self.args.depth_video_column is None:
                raise ValueError("--depth_video_column is required for --use_depth_cross_attn.")
            cfg = components.transformer.config
            inner_dim = cfg.num_attention_heads * cfg.attention_head_dim
            components.depth_cross_attn = DepthCrossAttnConditioner(
                inner_dim=inner_dim,
                num_layers=cfg.num_layers,
                num_tokens=self.args.depth_cross_tokens,
                hidden_channels=self.args.depth_cross_hidden,
                scale_init=self.args.depth_cross_scale_init,
                window_radius=self.args.depth_cross_window,
                subpatch=self.args.depth_cross_subpatch,
                raw_pixels=self.args.depth_cross_raw,
                causal=self.args.causal_attention,
            )
        if self.args.use_motion_conditioning:
            if self.args.use_depth_conditioning or self.args.use_depth_residual:
                raise ValueError(
                    "Motion conditioning is a cross-attention branch. "
                    "Use it with --use_depth_cross_attn or on its own, not with RGBD or the depth residual."
                )
            if self.args.is_latent:
                raise ValueError("Motion conditioning requires --is_latent false.")
            if self.args.motion_video_column is None:
                raise ValueError("--motion_video_column is required for --use_motion_conditioning.")
            components.motion_cross_attn = build_motion_cross_attn(
                components.transformer,
                subpatch=self.args.depth_cross_subpatch,
                scale_init=self.args.motion_cross_scale_init,
                window_radius=self.args.depth_cross_window,
                hidden_channels=self.args.depth_cross_hidden,
                sr_scale=self.args.sr_scale,
                motion_at_hr=self.args.motion_at_hr,
                causal=self.args.causal_attention,
            )
        if self.args.use_history_cross_attn:
            if not self.args.temporal_patch_one:
                raise ValueError("--use_history_cross_attn needs --temporal_patch_one (one token per frame).")
            if self.args.is_latent or self.args.causal_attention or self.args.s2_windowed:
                raise ValueError("--use_history_cross_attn needs pixel inputs and per-frame latents.")
            cfg = components.transformer.config
            if self.args.history_mode == "memory":
                components.history_cross_attn = HistoryMemoryKV(
                    inner_dim=cfg.num_attention_heads * cfg.attention_head_dim,
                    num_layers=cfg.num_layers,
                    head_dim=cfg.attention_head_dim,
                    history_frames=self.args.history_frames,
                    pool=self.args.history_pool,
                    patch_size=cfg.patch_size,
                    adapter_rank=self.args.history_adapter_rank,
                    bias_init=self.args.history_bias_init,
                    layer_start=self.args.history_layer_start,
                    layer_end=self.args.history_layer_end,
                )
                if self.args.history_modulation_init:
                    # Overwritten later if --init_history_cross_attn_from loads a trained module.
                    components.history_cross_attn.init_norms_from_modulation(components.transformer, self.args.sr_noise_step)
            else:
                components.history_cross_attn = HistoryCrossAttnConditioner(
                    inner_dim=cfg.num_attention_heads * cfg.attention_head_dim,
                    num_layers=cfg.num_layers,
                    head_dim=cfg.attention_head_dim,
                    in_channels=cfg.in_channels,
                    hidden_channels=self.args.history_hidden,
                    history_frames=self.args.history_frames,
                    pool=self.args.history_pool,
                    patch_size=cfg.patch_size,
                    scale_init=self.args.history_scale_init,
                )
        if (
            components.depth_cross_attn is not None
            or components.motion_cross_attn is not None
            or components.history_cross_attn is not None
            or self.args.causal_attention
        ):
            install_depth_cross_attn_processors(
                components.transformer,
                components.depth_cross_attn,
                components.motion_cross_attn,
                causal=self.args.causal_attention,
                history_conditioner=components.history_cross_attn,
            )

        return components

    @override
    def initialize_pipeline(self) -> CogVideoXPipeline:
        pipe = CogVideoXPipeline(
            tokenizer=self.components.tokenizer,
            text_encoder=self.components.text_encoder,
            vae=self.components.vae,
            transformer=unwrap_model(self.accelerator, self.components.transformer),
            scheduler=self.components.scheduler,
        )
        return pipe

    @override
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        vae = self.components.vae
        video = video.to(vae.device, dtype=vae.dtype)
        latent_dist = vae.encode(video).latent_dist
        latent = latent_dist.sample() * vae.config.scaling_factor
        return latent

    def _project_lr_latents(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Per-frame LR->latent projection on the whole LR frame (as at inference), then the crop's window.

        Returns ``[B, 16, F, lq_h, lq_w]``, the stand-in for the per-frame VAE latents of the upscaled crop.
        """
        if getattr(self, "_lr_proj", None) is None:
            self._lr_proj = load_lr_latent_proj(self.args.lr_latent_proj, self.accelerator.device).eval().requires_grad_(False)
        lr_full = batch["lr_full"].to(self.accelerator.device, dtype=torch.float32)  # [B,3,F,h,w] in [-1,1]
        h, w = lr_full.shape[-2:]
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
        scale = int(self.args.sr_scale)
        # Latent grid = HQ/8 = LR * scale / 8 (x8: 1:1, x4: down2, x16: up2); the crop window is in latent coordinates.
        lq_h, lq_w = self.args.train_resolution[1] // 8, self.args.train_resolution[2] // 8
        oh, ow = h * scale // 8, w * scale // 8
        out = []
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            for b in range(lr_full.shape[0]):
                top, left = batch["lr_box"][b]
                frames = lr_full[b].permute(1, 0, 2, 3)  # [F,3,h,w]
                if pad_h or pad_w:
                    frames = F.pad(frames, (0, pad_w, 0, pad_h), mode="replicate")
                z = self._lr_proj(frames)[..., :oh, :ow]
                t0, l0 = top * scale // 8, left * scale // 8
                out.append(z[..., t0:t0 + lq_h, l0:l0 + lq_w].permute(1, 0, 2, 3))  # [16,F,lat_h,lat_w]
        return torch.stack(out)

    def _maybe_add_depth_residual(
        self,
        latent: torch.Tensor,
        depth: torch.Tensor | None,
        *,
        training: bool,
    ) -> torch.Tensor:
        """Fuse trainable depth residual into an RGB latent [B,C,F,H,W]."""
        if not self.args.use_depth_residual or self.components.depth_residual is None:
            return latent
        if depth is None:
            return latent
        if training and self.args.depth_dropout > 0 and torch.rand(1).item() < self.args.depth_dropout:
            return latent
        depth = depth.to(device=latent.device)
        residual_module = unwrap_model(self.accelerator, self.components.depth_residual)
        residual = residual_module(depth, latent)
        return latent + residual.to(dtype=latent.dtype)

    def _depth_attention_kwargs(
        self,
        depth: torch.Tensor | None,
        latent: torch.Tensor,
        *,
        training: bool,
        dtype: torch.dtype | None = None,
    ) -> dict | None:
        if not self.args.use_depth_cross_attn or self.components.depth_cross_attn is None:
            return None
        if depth is None:
            return None
        if training and self.args.depth_dropout > 0 and torch.rand(1).item() < self.args.depth_dropout:
            return None
        module = unwrap_model(self.accelerator, self.components.depth_cross_attn)
        depth = depth.to(device=next(module.parameters()).device)
        cfg = self.state.transformer_config
        return module.attention_kwargs(depth, latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype)

    def _motion_attention_kwargs(
        self,
        motion: torch.Tensor | None,
        latent: torch.Tensor,
        *,
        training: bool,
        dtype: torch.dtype | None = None,
    ) -> dict | None:
        if not self.args.use_motion_conditioning or self.components.motion_cross_attn is None:
            return None
        if motion is None:
            return None
        if training and self.args.motion_dropout > 0 and torch.rand(1).item() < self.args.motion_dropout:
            return None
        module = unwrap_model(self.accelerator, self.components.motion_cross_attn)
        motion = motion.to(device=next(module.parameters()).device)
        cfg = self.state.transformer_config
        return module.attention_kwargs(motion, latent, cfg.patch_size, cfg.patch_size_t, dtype=dtype)

    def _conditioning_attention_kwargs(
        self,
        depth: torch.Tensor | None,
        motion: torch.Tensor | None,
        latent: torch.Tensor,
        *,
        training: bool,
        dtype: torch.dtype | None = None,
    ) -> dict | None:
        packed: dict = {}
        if self.args.causal_attention:
            cfg = self.state.transformer_config
            packed["causal_token_grid"] = latent_token_grid(latent, cfg.patch_size, cfg.patch_size_t)
            if self.args.causal_band > 0:
                packed["causal_band"] = int(self.args.causal_band)
        depth_kwargs = self._depth_attention_kwargs(depth, latent, training=training, dtype=dtype)
        if depth_kwargs:
            packed.update(depth_kwargs)
        motion_kwargs = self._motion_attention_kwargs(motion, latent, training=training, dtype=dtype)
        if motion_kwargs:
            packed.update(motion_kwargs)
        return packed or None

    @override
    def encode_text(self, prompt: str) -> torch.Tensor:
        prompt_token_ids = self.components.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.state.transformer_config.max_text_seq_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        prompt_token_ids = prompt_token_ids.input_ids
        prompt_embedding = self.components.text_encoder(
            prompt_token_ids.to(self.accelerator.device)
        )[0]
        return prompt_embedding

    @override
    def collate_fn(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        ret = {"encoded_hq_videos": [], "encoded_lq_videos": [], "hq_videos": [], "lq_videos": [], "depths": [], "motions": [], "hq_images": [], "lq_images": [], "prompts": [], "prompt_embeddings": [], "video_metadatas": [], "encoded_video_metadatas": []}

        for sample in samples:
            ret["hq_videos"].append(sample["hq_video"])
            ret["lq_videos"].append(sample["lq_video"])
            if sample.get("depth") is not None:
                ret["depths"].append(sample["depth"])
            if sample.get("motion") is not None:
                ret["motions"].append(sample["motion"])
            # Paired video-only datasets deliberately omit these keys.
            if "hq_image" in sample:
                ret["hq_images"].append(sample["hq_image"])
                ret["lq_images"].append(sample["lq_image"])
            ret["prompts"].append(sample["prompt"])
            ret["prompt_embeddings"].append(sample["prompt_embedding"])
            ret["video_metadatas"].append(sample["video_metadata"])
            if "lr_full" in sample:
                ret.setdefault("lr_full", []).append(sample["lr_full"])
                ret.setdefault("lr_box", []).append(sample["lr_box"])
            if sample["encoded_hq_video"] != None:
                ret["encoded_hq_videos"].append(sample["encoded_hq_video"])
            if sample["encoded_lq_video"] != None:
                ret["encoded_lq_videos"].append(sample["encoded_lq_video"])
            if sample["encoded_video_metadata"] != None:
                ret["encoded_video_metadatas"].append(sample["encoded_video_metadata"])

        ret["hq_videos"] = torch.stack(ret["hq_videos"])
        ret["lq_videos"] = torch.stack(ret["lq_videos"])
        if "lr_full" in ret:
            ret["lr_full"] = torch.stack(ret["lr_full"])
        if ret["depths"]:
            ret["depths"] = torch.stack(ret["depths"])
        if ret["motions"]:
            ret["motions"] = torch.stack(ret["motions"])
        if ret["hq_images"]:
            ret["hq_images"] = torch.stack(ret["hq_images"])
            ret["lq_images"] = torch.stack(ret["lq_images"])
        else:
            ret.pop("hq_images")
            ret.pop("lq_images")
        ret["prompt_embeddings"] = torch.stack(ret["prompt_embeddings"])
        if len(ret["encoded_hq_videos"]) > 0:
            ret["encoded_hq_videos"] = torch.stack(ret["encoded_hq_videos"])
        if len(ret["encoded_lq_videos"]) > 0:
            ret["encoded_lq_videos"] = torch.stack(ret["encoded_lq_videos"])

        return ret

    @override
    def compute_loss(self, batch) -> torch.Tensor:
        has_images = "hq_images" in batch and "lq_images" in batch
        if self.args.image_ratio > 0 and not has_images:
            raise ValueError("image_ratio > 0 requires image samples, but the paired dataset is video-only")
        is_image_batch = has_images and random.random() < self.args.image_ratio
        windowed = self.args.s2_windowed and not is_image_batch
        if self.args.causal_attention and not windowed and self.state.transformer_config.patch_size_t != 1:
            raise ValueError("--causal_attention needs --s2_windowed true (or --temporal_patch_one: one token per frame).")

        if self.args.use_history_cross_attn:
            return self._compute_loss_history(batch)
        if self.args.ctx_kv_frames > 0:
            return self._compute_loss_ctx_kv(batch)
        if self.args.warp_frames > 0:
            return self._compute_loss_warp(batch)
        if self.args.mem_compress_frames > 0:
            return self._compute_loss_memcomp(batch)

        prompt_embedding = batch["prompt_embeddings"]
        attention_kwargs = None
        depths = None
        if self.args.is_latent:
            lq_latent = batch["encoded_lq_videos"]
            hq_videos = batch["hq_videos"]
        else:
            with torch.no_grad():
                if is_image_batch:
                    lq_videos = batch["lq_images"]
                    hq_videos = batch["hq_images"]
                else:
                    lq_videos = batch["lq_videos"]
                    hq_videos = batch["hq_videos"]

                if self.args.use_depth_conditioning:
                    if is_image_batch:
                        raise ValueError("RGBD depth conditioning does not support image batches.")
                    lq_videos = append_depth(lq_videos, batch["depths"])

                self.components.vae.to(self.accelerator.device)
                if self.args.lr_latent_proj:
                    if windowed or is_image_batch:
                        raise ValueError("--lr_latent_proj needs per-frame video latents (no --s2_windowed, no image batches).")
                    lq_latent = self._project_lr_latents(batch)
                elif windowed:
                    # Whole clip through the causal VAE at once, as inference does.
                    lq_latent = self.encode_video(lq_videos)
                else:
                    latents = []
                    for i in range(lq_videos.shape[2]):
                        frame = lq_videos[:, :, i:i+1, :, :]
                        latent_i = self.encode_video(frame)
                        latents.append(latent_i)
                    lq_latent = torch.cat(latents, dim=2)
            depths = batch.get("depths")
            if self.args.use_depth_residual and isinstance(depths, torch.Tensor):
                lq_latent = self._maybe_add_depth_residual(lq_latent, depths, training=True)
            if not (self.args.use_depth_cross_attn and isinstance(depths, torch.Tensor)):
                depths = None

        motions = batch.get("motions")
        if is_image_batch or not (self.args.use_motion_conditioning and isinstance(motions, torch.Tensor)):
            motions = None

        # hq videos: [-1, 1], [B, C, F, H, W]
        hq_videos = (hq_videos * 0.5 + 0.5).clamp(0.0, 1.0)
        # GT: [0, 1], [B, C, F, H, W]
        hq_videos = hq_videos.to(self.accelerator.device)

        # Shape of prompt_embedding: [B, seq_len, hidden_size]
        # Shape of latent: [B, C, F, H, W]

        patch_size_t = self.state.transformer_config.patch_size_t
        if patch_size_t is not None:
            ncopy = lq_latent.shape[2] % patch_size_t
            # Copy the first frame ncopy times to match patch_size_t
            lq_first_frame = lq_latent[:, :, :1, :, :]  # Get first frame [B, C, 1, H, W]
            lq_latent = torch.cat([lq_first_frame.repeat(1, 1, ncopy, 1, 1), lq_latent], dim=2)

            assert lq_latent.shape[2] % patch_size_t == 0

        attention_kwargs = self._conditioning_attention_kwargs(
            depths, motions, lq_latent, training=True, dtype=lq_latent.dtype
        )

        batch_size, num_channels, num_frames, height, width = lq_latent.shape

        # Get prompt embeddings
        _, seq_len, _ = prompt_embedding.shape
        prompt_embedding = prompt_embedding.view(batch_size, seq_len, -1).to(dtype=lq_latent.dtype)

        lq_latent = lq_latent.permute(0, 2, 1, 3, 4)  # from [B, C, F, H, W] to [B, F, C, H, W]

        # Noise Step (Select)
        if self.args.noise_step != 0:
            add_timesteps = torch.full(
                (batch_size,),
                fill_value=self.args.noise_step,
                dtype=torch.long,
                device=self.accelerator.device,
            )

            # Add noise to latent
            noise = torch.randn_like(lq_latent)
            lq_latent = self.components.scheduler.add_noise(lq_latent, noise, add_timesteps)
        
        timesteps = torch.full(
            (batch_size,),
            fill_value=self.args.sr_noise_step,
            dtype=torch.long,
            device=self.accelerator.device,
        )

        # Prepare rotary embeds
        vae_scale_factor_spatial = 2 ** (len(self.components.vae.config.block_out_channels) - 1)
        transformer_config = self.state.transformer_config
        rotary_emb = (
            self.prepare_rotary_positional_embeddings(
                height=height * vae_scale_factor_spatial,
                width=width * vae_scale_factor_spatial,
                num_frames=num_frames,
                transformer_config=transformer_config,
                vae_scale_factor_spatial=vae_scale_factor_spatial,
                device=self.accelerator.device,
            )
            if transformer_config.use_rotary_positional_embeddings
            else None
        )

        # Predict noise (actual is velocity)
        predicted_noise = self.components.transformer(
            hidden_states=lq_latent,
            encoder_hidden_states=prompt_embedding,
            timestep=timesteps,
            image_rotary_emb=rotary_emb,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
        
        # Denoise: x0 (x0' = αt x_t - σt * vθ(z_t))
        latent_pred = self.components.scheduler.get_velocity(
            predicted_noise, lq_latent, timesteps
        )

        # generate video
        if patch_size_t is not None and ncopy > 0:
            latent_pred = latent_pred[:, ncopy:, :, :, :]
        # from [B, F, C, H, W] to [B, C, F, H, W]
        latent_pred = latent_pred.permute(0, 2, 1, 3, 4)
        return self._loss_from_latents(latent_pred, hq_videos, windowed)

    def _compute_loss_warp(self, batch):
        """One DiT token grid per target frame. The previous ``warp_frames`` frames' LR latents, warped into the
        target's coordinates with the motion buffer, are extra input channels: no history tokens, no attention over
        the past. The clip is ``warp_frames`` + target frames; only the targets get a loss."""
        args = self.args
        k = args.warp_frames
        cfg = self.state.transformer_config
        if cfg.patch_size_t != 1:
            raise ValueError("--warp_frames needs --temporal_patch_one (one token per frame).")
        if args.noise_step != 0:
            raise ValueError("--warp_frames assumes --noise_step 0")
        if args.is_latent or args.use_depth_conditioning or args.use_depth_residual or args.s2_windowed:
            raise ValueError("--warp_frames needs pixel inputs, per-frame latents and no RGBD/depth-residual.")
        motions, depths = batch.get("motions"), batch.get("depths")
        if not (args.use_motion_conditioning and isinstance(motions, torch.Tensor)):
            raise ValueError("--warp_frames needs the motion buffer (--use_motion_conditioning).")
        if batch["lq_videos"].shape[0] != 1:
            raise ValueError("--warp_frames training expects batch size 1 (the targets of one clip form the DiT batch).")
        device = self.accelerator.device
        with torch.no_grad():
            lq_videos, hq_videos = batch["lq_videos"], batch["hq_videos"]
            self.components.vae.to(device)
            frames = lq_videos.shape[2]
            targets = frames - k
            if targets < 1:
                raise ValueError(f"A clip of {frames} frames has no target after {k} warped frames; raise --train_resolution frames.")
            if args.lr_latent_proj:
                lq_latent = self._project_lr_latents(batch)
            else:
                lq_latent = torch.cat([self.encode_video(lq_videos[:, :, i:i + 1]) for i in range(frames)], dim=2)
            frame_latents = lq_latent[0].permute(1, 0, 2, 3).to(device)  # [F,C,h,w]
            raw_motion = motions[0].permute(1, 0, 2, 3).to(device) * args.motion_scale  # fraction of the frame
            extra = warped_context(frame_latents, raw_motion, k, tuple(batch["lr_full"].shape[-2:]))  # [T,k*C,h,w]
        dtype = lq_latent.dtype
        current = frame_latents[k:].unsqueeze(1)  # [T,1,C,h,w], the frames to generate
        hidden = torch.cat([current, extra.unsqueeze(1).to(dtype)], dim=2)
        height, width = frame_latents.shape[-2:]
        grid_h, grid_w = height // cfg.patch_size, width // cfg.patch_size

        def per_target(tensor):
            return tensor[0, :, k:].permute(1, 0, 2, 3).unsqueeze(2)  # [T,C,1,H,W]

        target_latent = current.permute(0, 2, 1, 3, 4)  # [T,C,1,h,w]
        attention_kwargs = {}
        if args.use_depth_cross_attn and isinstance(depths, torch.Tensor):
            attention_kwargs.update(self._depth_attention_kwargs(per_target(depths), target_latent, training=True, dtype=dtype) or {})
        attention_kwargs.update(self._motion_attention_kwargs(per_target(motions), target_latent, training=True, dtype=dtype) or {})
        prompt_embedding = batch["prompt_embeddings"].to(dtype=dtype)
        timesteps = torch.full((targets,), fill_value=args.sr_noise_step, dtype=torch.long, device=device)
        predicted_noise = self.components.transformer(
            hidden_states=hidden, encoder_hidden_states=prompt_embedding.expand(targets, -1, -1), timestep=timesteps,
            image_rotary_emb=ctx_rotary(cfg.attention_head_dim, grid_h, grid_w, 0, device)[1],
            attention_kwargs=attention_kwargs, return_dict=False,
        )[0]
        latent_pred = self.components.scheduler.get_velocity(predicted_noise, current, timesteps)  # [T,1,C,h,w]
        latent_pred = latent_pred[:, 0].permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,h,w]
        hq_videos = (hq_videos[:, :, k:] * 0.5 + 0.5).clamp(0.0, 1.0).to(device)
        return self._loss_from_latents(latent_pred, hq_videos, windowed=False)

    def _compute_loss_ctx_kv(self, batch):
        """One DiT token grid per target frame. The previous ``ctx_kv_frames`` frames are each run through the model
        alone (no grad) to record per-layer K/V; the target's self-attention then also reads those detached K/V."""
        args = self.args
        slots = args.ctx_kv_frames
        cfg = self.state.transformer_config
        if cfg.patch_size_t != 1:
            raise ValueError("--ctx_kv_frames needs --temporal_patch_one (one token per frame).")
        if args.noise_step != 0:
            raise ValueError("--ctx_kv_frames assumes --noise_step 0")
        if args.is_latent or args.use_depth_conditioning or args.use_depth_residual or args.s2_windowed:
            raise ValueError("--ctx_kv_frames needs pixel inputs, per-frame latents and no RGBD/depth-residual.")
        if batch["lq_videos"].shape[0] != 1:
            raise ValueError("ctx_kv training expects batch size 1 (the targets of one clip form the DiT batch).")
        device = self.accelerator.device
        with torch.no_grad():
            lq_videos, hq_videos = batch["lq_videos"], batch["hq_videos"]
            self.components.vae.to(device)
            frames = lq_videos.shape[2]
            targets = frames - slots
            if targets < 1:
                raise ValueError(f"A clip of {frames} frames has no target after {slots} history frames; raise --train_resolution frames.")
            if args.lr_latent_proj:
                lq_latent = self._project_lr_latents(batch)
            else:
                lq_latent = torch.cat([self.encode_video(lq_videos[:, :, i:i + 1]) for i in range(frames)], dim=2)
        frame_latents = lq_latent[0].permute(1, 0, 2, 3).to(device)  # [F,C,h,w]
        dtype = lq_latent.dtype
        every = frame_latents.unsqueeze(1)  # [F,1,C,h,w]
        current = every[slots:]  # [T,1,C,h,w], the frames to generate
        height, width = frame_latents.shape[-2:]
        grid_h, grid_w = height // cfg.patch_size, width // cfg.patch_size
        depths, motions = batch.get("depths"), batch.get("motions")

        def cond_kwargs(start, latent, training, stop=None):
            def per_frame(tensor):
                return tensor[0, :, start:stop].permute(1, 0, 2, 3).unsqueeze(2)  # [N,C,1,H,W]

            out = {}
            if args.use_depth_cross_attn and isinstance(depths, torch.Tensor):
                out.update(self._depth_attention_kwargs(per_frame(depths), latent, training=training, dtype=dtype) or {})
            if args.use_motion_conditioning and isinstance(motions, torch.Tensor):
                out.update(self._motion_attention_kwargs(per_frame(motions), latent, training=training, dtype=dtype) or {})
            return out

        transformer = self.components.transformer
        prompt_embedding = batch["prompt_embeddings"].to(dtype=dtype)
        if args.ctx_kv_chain:
            # Frames are generated in order; each pass reads the cached K/V of the previous `slots` frames' own
            # generation passes (detached) and records its own. The first `slots` frames are a no-grad burn-in.
            timestep = torch.full((1,), fill_value=args.sr_noise_step, dtype=torch.long, device=device)
            recorders, preds = [], []
            for i in range(0 if not args.ctx_kv_control else slots, frames):
                train_pass = i >= slots
                past = [] if args.ctx_kv_control else recorders[-slots:]
                hist_rope, cur_rope = ctx_rotary(cfg.attention_head_dim, grid_h, grid_w, len(past), device, args.ctx_kv_pool)
                frame = every[i:i + 1]  # [1,1,C,h,w]
                kwargs = cond_kwargs(i, frame.permute(0, 2, 1, 3, 4), train_pass, i + 1)
                recorder = CtxKVRecorder()
                kwargs["ctx_record"] = recorder
                if past:
                    kwargs["ctx_kv"] = CtxKVState(
                        {layer: [r.keys[layer] for r in past] for layer in past[0].keys},
                        {layer: [r.values[layer] for r in past] for layer in past[0].values},
                        torch.arange(len(past), device=device)[None], hist_rope, cur_rope,
                        pool=args.ctx_kv_pool, grid=(grid_h, grid_w),
                    )
                with torch.set_grad_enabled(train_pass):
                    out = transformer(
                        hidden_states=frame, encoder_hidden_states=prompt_embedding, timestep=timestep,
                        image_rotary_emb=cur_rope, attention_kwargs=kwargs, return_dict=False,
                    )[0]
                    if train_pass:
                        preds.append(self.components.scheduler.get_velocity(out, frame, timestep))
                recorders.append(recorder)
            latent_pred = torch.cat(preds)[:, 0].permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,h,w]
            hq_videos = (hq_videos[:, :, slots:] * 0.5 + 0.5).clamp(0.0, 1.0).to(device)
            return self._loss_from_latents(latent_pred, hq_videos, windowed=False)
        hist_rope, cur_rope = ctx_rotary(cfg.attention_head_dim, grid_h, grid_w, slots, device, args.ctx_kv_pool)
        history = None
        if not args.ctx_kv_control:
            recorder = CtxKVRecorder()
            with torch.no_grad():
                transformer(
                    hidden_states=every, encoder_hidden_states=prompt_embedding.expand(frames, -1, -1),
                    timestep=torch.full((frames,), fill_value=args.sr_noise_step, dtype=torch.long, device=device),
                    image_rotary_emb=ctx_rotary(cfg.attention_head_dim, grid_h, grid_w, 0, device)[1],
                    attention_kwargs={**cond_kwargs(0, every.permute(0, 2, 1, 3, 4), False), "ctx_record": recorder},
                    return_dict=False,
                )
            # target i reads frames i .. i+slots-1 (the slots frames just before it)
            index = torch.arange(targets, device=device)[:, None] + torch.arange(slots, device=device)[None, :]
            history = CtxKVState(recorder.keys, recorder.values, index, hist_rope, cur_rope, pool=args.ctx_kv_pool, grid=(grid_h, grid_w))
        attention_kwargs = cond_kwargs(slots, current.permute(0, 2, 1, 3, 4), True)
        if history is not None:
            attention_kwargs["ctx_kv"] = history
        timesteps = torch.full((targets,), fill_value=args.sr_noise_step, dtype=torch.long, device=device)
        predicted_noise = transformer(
            hidden_states=current, encoder_hidden_states=prompt_embedding.expand(targets, -1, -1), timestep=timesteps,
            image_rotary_emb=cur_rope, attention_kwargs=attention_kwargs, return_dict=False,
        )[0]
        latent_pred = self.components.scheduler.get_velocity(predicted_noise, current, timesteps)  # [T,1,C,h,w]
        latent_pred = latent_pred[:, 0].permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,h,w]
        hq_videos = (hq_videos[:, :, slots:] * 0.5 + 0.5).clamp(0.0, 1.0).to(device)
        return self._loss_from_latents(latent_pred, hq_videos, windowed=False)

    def _compute_loss_history(self, batch):
        """One DiT token grid per target frame; the previous ``history_frames`` LR frames enter by cross-attention."""
        args = self.args
        slots = args.history_frames
        if batch["lq_videos"].shape[0] != 1:
            raise ValueError("History training expects batch size 1 (the targets of one clip form the DiT batch).")
        with torch.no_grad():
            lq_videos, hq_videos = batch["lq_videos"], batch["hq_videos"]
            self.components.vae.to(self.accelerator.device)
            frames = lq_videos.shape[2]
            targets = frames - slots
            if targets < 1:
                raise ValueError(f"A clip of {frames} frames has no target after {slots} history frames; raise --train_resolution frames.")
            if args.lr_latent_proj:
                lq_latent = self._project_lr_latents(batch)
            else:
                lq_latent = torch.cat([self.encode_video(lq_videos[:, :, i:i + 1]) for i in range(frames)], dim=2)
        frame_latents = lq_latent[0].permute(1, 0, 2, 3)  # [F,C,h,w]
        dtype = lq_latent.dtype
        device = self.accelerator.device

        hidden = frame_latents[slots:].unsqueeze(1)  # [T,1,C,h,w], the frames to generate
        index = torch.arange(targets, device=device)[:, None] + torch.arange(slots, device=device)[None, :]
        if args.history_train_masked:
            index[:] = -1
        elif args.history_truncate_prob > 0:
            for row in range(targets):
                if random.random() < args.history_truncate_prob:
                    index[row, : slots - random.randint(0, slots)] = -1

        cfg = self.state.transformer_config
        history_module = unwrap_model(self.accelerator, self.components.history_cross_attn)
        packed = history_module.attention_kwargs(
            frame_latents.to(device), index, dtype=dtype,
            patch_embed=unwrap_model(self.accelerator, self.components.transformer).patch_embed,
        )
        target_latent = hidden.permute(0, 2, 1, 3, 4)  # [T,C,1,h,w]

        def per_target(tensor):
            return tensor[0, :, slots:].permute(1, 0, 2, 3).unsqueeze(2)  # [T,C,1,H,W]

        depths, motions = batch.get("depths"), batch.get("motions")
        depth_kwargs = None
        if args.use_depth_cross_attn and isinstance(depths, torch.Tensor):
            depth_kwargs = self._depth_attention_kwargs(per_target(depths), target_latent, training=True, dtype=dtype)
        motion_kwargs = None
        if args.use_motion_conditioning and isinstance(motions, torch.Tensor):
            motion_kwargs = self._motion_attention_kwargs(per_target(motions), target_latent, training=True, dtype=dtype)
        attention_kwargs = {**packed, **(depth_kwargs or {}), **(motion_kwargs or {})}

        hq_videos = (hq_videos[:, :, slots:] * 0.5 + 0.5).clamp(0.0, 1.0).to(device)
        height, width = hidden.shape[-2:]
        rotary_emb = current_frame_rotary(
            cfg.attention_head_dim, height // cfg.patch_size, width // cfg.patch_size, slots, device
        )
        prompt_embedding = batch["prompt_embeddings"].to(dtype=dtype).expand(targets, -1, -1)
        if args.noise_step != 0:
            add_timesteps = torch.full((targets,), fill_value=args.noise_step, dtype=torch.long, device=device)
            hidden = self.components.scheduler.add_noise(hidden, torch.randn_like(hidden), add_timesteps)
        timesteps = torch.full((targets,), fill_value=args.sr_noise_step, dtype=torch.long, device=device)

        predicted_noise = self.components.transformer(
            hidden_states=hidden,
            encoder_hidden_states=prompt_embedding,
            timestep=timesteps,
            image_rotary_emb=rotary_emb,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
        latent_pred = self.components.scheduler.get_velocity(predicted_noise, hidden, timesteps)  # [T,1,C,h,w]
        distill = None
        if args.history_distill_ctx > 0 and args.history_distill_weight > 0:
            teacher = self._explicit_context_latents(
                frame_latents, slots, targets, batch, prompt_embedding, dtype, device
            )  # [T,C,h,w], no grad
            distill = F.mse_loss(latent_pred[:, 0].float(), teacher.float())
        latent_pred = latent_pred[:, 0].permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,h,w]
        result = self._loss_from_latents(latent_pred, hq_videos, windowed=False)
        if distill is None:
            return result
        loss, loss_dict = result
        loss = loss + args.history_distill_weight * distill
        loss_dict["distill_loss"] = distill.detach().item()
        loss_dict["loss"] = loss.detach().item()
        return loss, loss_dict

    def _compute_loss_memcomp(self, batch):
        """The previous ``mem_compress_frames`` frames are compressed by ``transformer.mem_compress`` into one memory frame; the
        DiT reads the 2-frame window ``[memory, current]`` (explicit-context path with one context frame). Only the current
        frame gets a loss; the gradient reaches the compressor through the DiT."""
        args = self.args
        n = args.mem_compress_frames
        cfg = self.state.transformer_config
        if cfg.patch_size_t != 1:
            raise ValueError("--mem_compress_frames needs --temporal_patch_one (one token per frame).")
        if args.noise_step != 0:
            raise ValueError("--mem_compress_frames assumes --noise_step 0")
        if args.is_latent or args.use_depth_residual or args.s2_windowed:
            raise ValueError("--mem_compress_frames needs pixel inputs, per-frame latents and no depth residual.")
        motions, depths = batch.get("motions"), batch.get("depths")
        if not (args.use_motion_conditioning and isinstance(motions, torch.Tensor)):
            raise ValueError("--mem_compress_frames needs the motion buffer (--use_motion_conditioning).")
        if batch["lq_videos"].shape[0] != 1:
            raise ValueError("--mem_compress_frames training expects batch size 1 (the targets of one clip form the DiT batch).")
        device = self.accelerator.device
        with torch.no_grad():
            lq_videos, hq_videos = batch["lq_videos"], batch["hq_videos"]
            self.components.vae.to(device)
            frames = lq_videos.shape[2]
            targets = frames - n
            if targets < 1:
                raise ValueError(f"A clip of {frames} frames has no target after {n} memory frames; raise --train_resolution frames.")
            if args.lr_latent_proj:
                lq_latent = self._project_lr_latents(batch)
            else:
                lq_latent = torch.cat([self.encode_video(lq_videos[:, :, i:i + 1]) for i in range(frames)], dim=2)
            frame_latents = lq_latent[0].permute(1, 0, 2, 3).to(device)  # [F,C,h,w]
            raw_motion = motions[0].permute(1, 0, 2, 3).to(device) * args.motion_scale
        dtype = lq_latent.dtype
        compressor = unwrap_model(self.accelerator, self.components.transformer).mem_compress
        use = args.mem_compress_use or None
        memory, current = memory_frames(compressor, frame_latents, raw_motion, tuple(batch["lr_full"].shape[-2:]), use)
        hidden = torch.stack([memory, current], dim=1).to(dtype)  # [T,2,C,h,w]: [memory frame, frame to generate]
        latent_cfhw = hidden.permute(0, 2, 1, 3, 4)
        starts = torch.arange(targets, device=device) + n - 1  # window = frames (t-1, t)

        def windows(tensor):
            return torch.cat([tensor[:, :, int(s):int(s) + 2] for s in starts.tolist()], dim=0)

        attention_kwargs = {}
        if args.use_depth_cross_attn and isinstance(depths, torch.Tensor):
            attention_kwargs.update(self._depth_attention_kwargs(windows(depths), latent_cfhw, training=True, dtype=dtype) or {})
        attention_kwargs.update(self._motion_attention_kwargs(windows(motions), latent_cfhw, training=True, dtype=dtype) or {})
        height, width = frame_latents.shape[-2:]
        vae_scale = 2 ** (len(self.components.vae.config.block_out_channels) - 1)
        rotary_emb = self.prepare_rotary_positional_embeddings(
            height=height * vae_scale, width=width * vae_scale, num_frames=2,
            transformer_config=self.state.transformer_config, vae_scale_factor_spatial=vae_scale, device=device,
        )
        prompt_embedding = batch["prompt_embeddings"].to(dtype=dtype)
        timesteps = torch.full((targets,), fill_value=args.sr_noise_step, dtype=torch.long, device=device)
        predicted = self.components.transformer(
            hidden_states=hidden, encoder_hidden_states=prompt_embedding.expand(targets, -1, -1), timestep=timesteps,
            image_rotary_emb=rotary_emb, attention_kwargs=attention_kwargs, return_dict=False,
        )[0]
        x0 = self.components.scheduler.get_velocity(predicted, hidden, timesteps)[:, -1]  # [T,C,h,w], the current frame
        latent_pred = x0.permute(1, 0, 2, 3).unsqueeze(0)  # [1,C,T,h,w]
        hq_videos = (hq_videos[:, :, n:] * 0.5 + 0.5).clamp(0.0, 1.0).to(device)
        return self._loss_from_latents(latent_pred, hq_videos, windowed=False)

    @torch.no_grad()
    def _explicit_context_latents(self, frame_latents, slots, targets, batch, prompt_embedding, dtype, device):
        """Teacher for memory distillation: the same model, memory off, fed the previous ``history_distill_ctx``
        LR frames as explicit DiT context (the ctx-N inference path). Returns the newest frame's x0 prediction per
        target, ``[T,C,h,w]``. The model is its own teacher (stop-gradient), so the target moves slowly with the weights."""
        args = self.args
        ctx = args.history_distill_ctx
        if ctx > slots:
            raise ValueError(f"--history_distill_ctx {ctx} exceeds history_frames {slots}")
        if args.noise_step != 0:
            raise ValueError("Memory distillation assumes --noise_step 0")
        starts = torch.arange(targets, device=device) + slots - ctx
        window = starts[:, None] + torch.arange(ctx + 1, device=device)[None, :]  # [T,ctx+1] frame indices
        hidden = frame_latents.to(device)[window]  # [T,ctx+1,C,h,w]
        latent_cfhw = hidden.permute(0, 2, 1, 3, 4)  # [T,C,ctx+1,h,w]

        def windows(tensor):
            if not isinstance(tensor, torch.Tensor):
                return None
            return torch.cat([tensor[:, :, int(s):int(s) + ctx + 1] for s in starts.tolist()], dim=0)

        depth_kwargs = None
        if args.use_depth_cross_attn:
            depth_kwargs = self._depth_attention_kwargs(
                windows(batch.get("depths")), latent_cfhw, training=False, dtype=dtype
            ) if isinstance(batch.get("depths"), torch.Tensor) else None
        motion_kwargs = None
        if args.use_motion_conditioning and isinstance(batch.get("motions"), torch.Tensor):
            motion_kwargs = self._motion_attention_kwargs(
                windows(batch["motions"]), latent_cfhw, training=False, dtype=dtype
            )
        attention_kwargs = {**(depth_kwargs or {}), **(motion_kwargs or {})} or None
        height, width = hidden.shape[-2:]
        vae_scale = 2 ** (len(self.components.vae.config.block_out_channels) - 1)
        rotary_emb = self.prepare_rotary_positional_embeddings(
            height=height * vae_scale, width=width * vae_scale, num_frames=ctx + 1,
            transformer_config=self.state.transformer_config, vae_scale_factor_spatial=vae_scale, device=device,
        )
        timesteps = torch.full((targets,), fill_value=args.sr_noise_step, dtype=torch.long, device=device)
        pred = self.components.transformer(
            hidden_states=hidden, encoder_hidden_states=prompt_embedding, timestep=timesteps,
            image_rotary_emb=rotary_emb, attention_kwargs=attention_kwargs, return_dict=False,
        )[0]
        x0 = self.components.scheduler.get_velocity(pred, hidden, timesteps)  # [T,ctx+1,C,h,w]
        return x0[:, -1]

    def _latent_only_loss(self, latent_pred, hq_videos):
        """MSE between predicted x0 latents ``[B,C,F,h,w]`` (DiT scale) and the HQ frames' stock-VAE posterior-mean latents (single-frame encode)."""
        vae = self.components.vae
        vae.to(self.accelerator.device)
        with torch.no_grad():
            tgt = []
            for i in range(hq_videos.shape[2]):
                x = (hq_videos[:, :, i:i + 1].to(vae.device, dtype=vae.dtype) * 2 - 1)
                tgt.append(vae.encode(x).latent_dist.mode() * vae.config.scaling_factor)
            tgt = torch.cat(tgt, dim=2).to(latent_pred.dtype)
        pred = latent_pred.float(); tgt = tgt.float()
        mse = F.mse_loss(pred, tgt)
        if pred.shape[2] > 1:
            fd = F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], tgt[:, :, 1:] - tgt[:, :, :-1]) * self.args.frame_diff_weight
        else:
            fd = mse.new_zeros(())
        loss = mse + fd
        perc = mse.new_zeros(())
        if getattr(self.args, "tae_dists_weight", 0.0) > 0 and self.args.tae_loss_decoder:
            # DISTS on the last k predicted latents decoded by the frozen P1b TAE1F (cheap, differentiable); the latent terms above stay the base loss.
            if getattr(self, "_tae_loss_dec", None) is None:
                from finetune.models.dove.tae1f import TAE1F
                m = TAE1F(); m.load_state_dict(torch.load(self.args.tae_loss_decoder, map_location="cpu", weights_only=True))
                self._tae_loss_dec = m.to(self.accelerator.device, torch.bfloat16).eval().requires_grad_(False)
            k = min(int(self.args.tae_loss_frames), pred.shape[2])
            z = (pred[:, :, -k:] / self.components.vae.config.scaling_factor).permute(0, 2, 1, 3, 4).flatten(0, 1).to(torch.bfloat16)   # [B*k,C,h,w]
            pix = self._tae_loss_dec(z).float().clamp(0, 1)
            gt = hq_videos[:, :, -k:].permute(0, 2, 1, 3, 4).flatten(0, 1).to(pix.device, torch.float32)
            perc = self.dists_loss(pix, gt).mean() * self.args.tae_dists_weight
            loss = loss + perc
        return loss, {"perceptual_loss": float(perc.detach().item()), "mse_loss": mse.detach().item(), "frame_diff_loss": fd.detach().item(), "loss": loss.detach().item()}

    def _loss_from_latents(self, latent_pred, hq_videos, windowed):
        """Decode predicted latents ``[B,C,F,h,w]`` and score them against ``hq_videos`` ``[B,C,F,H,W]`` in [0,1]."""
        n_loss = int(getattr(self.args, "loss_last_frames", 0))
        if n_loss > 0 and not windowed and latent_pred.shape[2] > n_loss:
            latent_pred = latent_pred[:, :, -n_loss:]
            hq_videos = hq_videos[:, :, -n_loss:]
        if getattr(self.args, "latent_loss_only", False):
            if windowed:
                raise ValueError("--latent_loss_only supports the per-frame path only (no --s2_windowed).")
            return self._latent_only_loss(latent_pred, hq_videos)
        latent_pred = 1 / self.components.vae.config.scaling_factor * latent_pred
        # Scheduler get_velocity can promote latents to fp32 while the VAE stays
        # in the training weight dtype (bf16); match before decode.
        latent_pred = latent_pred.to(dtype=self.components.vae.dtype)
        # Motion attention allocates and frees many mid-size blocks. The VAE's
        # conv-cache concat is only ~32MB, and that alloc can fail while the
        # driver still reports tens of GB free. Return unused blocks first.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if windowed:
            video_generate = self.components.vae.decode(latent_pred).sample
            if video_generate.shape[2] != hq_videos.shape[2]:
                raise ValueError(
                    f"Windowed decode gave {video_generate.shape[2]} frames for {hq_videos.shape[2]} HQ frames; "
                    "use an 8k+1 frame --train_resolution (e.g. 17x320x640)."
                )
        else:
            decoded_frames = []
            for i in range(latent_pred.shape[2]):
                latent_frame = latent_pred[:, :, i:i+1, :, :]
                if n_loss > 0 and torch.is_grad_enabled():
                    # Long-clip training: recompute the VAE decode in backward instead of holding all its activations.
                    frame_decoded = torch.utils.checkpoint.checkpoint(
                        lambda z: self.components.vae.decode(z).sample, latent_frame, use_reentrant=False)
                else:
                    frame_decoded = self.components.vae.decode(latent_frame).sample
                decoded_frames.append(frame_decoded)
            video_generate = torch.cat(decoded_frames, dim=2)
        video_generate = (video_generate * 0.5 + 0.5).clamp(0.0, 1.0)

        # Compute loss
        loss_dict = {}
        mse_loss = F.mse_loss(video_generate.float(), hq_videos.float(), reduction="mean")

        # Keep this a tensor even when every perceptual-loss weight is zero so
        # the aggregate loss and metric logging have a consistent type.
        perceptual_loss = mse_loss.new_zeros(())
        for f in range(video_generate.shape[2]):
            pred_frame = video_generate[:, :, f, :, :].to(dtype=torch.float32, device=self.accelerator.device)  # [B, C, H, W]
            gt_frame = hq_videos[:, :, f, :, :].to(dtype=torch.float32, device=self.accelerator.device)

            if self.args.ea_dists_weight > 0:
                dists_loss = self.dists_loss(pred_frame, gt_frame)
                edge_loss = self.dists_loss(
                    self.edge_detection_model(pred_frame), 
                    self.edge_detection_model(gt_frame)
                )
                perceptual_loss = perceptual_loss + dists_loss + edge_loss
            elif self.args.dists_weight > 0:
                dists_loss = self.dists_loss(pred_frame, gt_frame)
                perceptual_loss = perceptual_loss + dists_loss
            elif self.args.ea_lpips_weight > 0:
                lpips_loss = self.lpips_loss(pred_frame, gt_frame)
                edge_loss = self.lpips_loss(
                    self.edge_detection_model(pred_frame), 
                    self.edge_detection_model(gt_frame)
                )
                perceptual_loss = perceptual_loss + lpips_loss + edge_loss
            elif self.args.lpips_weight > 0:
                lpips_loss = self.lpips_loss(pred_frame, gt_frame)
                perceptual_loss = perceptual_loss + lpips_loss

        if self.args.ea_dists_weight > 0:
            perceptual_loss = perceptual_loss / (video_generate.shape[2] * 2)
            perceptual_loss = perceptual_loss * self.args.ea_dists_weight
        elif self.args.dists_weight > 0:
            perceptual_loss = perceptual_loss / video_generate.shape[2]
            perceptual_loss = perceptual_loss * self.args.dists_weight
        elif self.args.ea_lpips_weight > 0:
            perceptual_loss = perceptual_loss / (video_generate.shape[2] * 2)
            perceptual_loss = perceptual_loss * self.args.ea_lpips_weight
        elif self.args.lpips_weight > 0:
            perceptual_loss = perceptual_loss / video_generate.shape[2]
            perceptual_loss = perceptual_loss * self.args.lpips_weight
        
        lpips_extra = mse_loss.new_zeros(())
        if getattr(self.args, "lpips_extra_weight", 0.0) > 0:
            for f in range(video_generate.shape[2]):
                lpips_extra = lpips_extra + self.lpips_loss(video_generate[:, :, f].float(), hq_videos[:, :, f].float()).mean()
            lpips_extra = lpips_extra / video_generate.shape[2] * self.args.lpips_extra_weight
        perceptual_loss = perceptual_loss + lpips_extra

        if video_generate.shape[2] > 1:
            # video_generate, hq_videos: [B, C, F, H, W]
            video_generate = video_generate.to(dtype=torch.float32, device=self.accelerator.device)
            hq_videos = hq_videos.to(dtype=torch.float32, device=self.accelerator.device)
            diff_gen = video_generate[:, :, 1:, :, :] - video_generate[:, :, :-1, :, :]  # [B, C, F-1, H, W]
            diff_gt  = hq_videos[:, :, 1:, :, :]      - hq_videos[:, :, :-1, :, :]       # [B, C, F-1, H, W]
            frame_diff_loss = torch.nn.functional.l1_loss(diff_gen, diff_gt)
            frame_diff_loss = frame_diff_loss * self.args.frame_diff_weight
        else:
            frame_diff_loss = torch.tensor(0.0, device=self.accelerator.device)

        loss = getattr(self.args, "mse_weight", 1.0) * mse_loss + perceptual_loss + frame_diff_loss

        loss_dict['perceptual_loss'] = perceptual_loss.detach().item() # original loss
        loss_dict['mse_loss'] = mse_loss.detach().item()
        loss_dict['frame_diff_loss'] = frame_diff_loss.detach().item()
        loss_dict['loss'] = loss.detach().item()

        return (loss, loss_dict)

    @override
    def validation_step(
        self, eval_data: Dict[str, Any], pipe: CogVideoXPipeline
    ) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        """
        Return the data that needs to be saved. For videos, the data format is List[PIL],
        and for images, the data format is PIL
        """
        prompt, video, ref_video = eval_data["prompt"], eval_data["video_tensor"], eval_data["ref_video"]
        depth_path = eval_data.get("depth_condition")
        motion_path = eval_data.get("motion_condition")

        # [F, C, H, W]
        H_, W_ = video.shape[2], video.shape[3]
        scale = self.args.sr_scale
        video = torch.nn.functional.interpolate(video, size=(H_ * scale, W_ * scale), mode="bilinear", align_corners=False)
        self.__frame_transform = transforms.Compose(
            [transforms.Lambda(lambda x: x / 255.0 * 2.0 - 1.0)] # -1, 1
        )
        video = torch.stack([self.__frame_transform(f) for f in video], dim=0)
        video = video.unsqueeze(0)
        # [B, C, F, H, W]
        video = video.permute(0, 2, 1, 3, 4).contiguous()

        if self.args.use_depth_conditioning:
            array = np.load(depth_path, mmap_mode="r")
            if array.ndim != 4 or array.shape[1] != 1:
                raise ValueError(f"Invalid validation depth shape {array.shape}: {depth_path}")
            array = array[:video.shape[2]]
            array = match_depth_resolution(array, H_, W_, self.args.depth_at_hr, scale=scale)
            depth = torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).permute(1, 0, 2, 3).unsqueeze(0)
            depth = (depth / self.args.depth_scale).clamp(0, 1)
            video = append_depth(video, depth)

        residual_depth = None
        if self.args.use_depth_residual or self.args.use_depth_cross_attn:
            array = np.load(depth_path, mmap_mode="r")
            if array.ndim != 4 or array.shape[1] != 1:
                raise ValueError(f"Invalid validation depth shape {array.shape}: {depth_path}")
            array = array[:video.shape[2]]
            array = match_depth_resolution(array, H_, W_, self.args.depth_at_hr, scale=scale)
            residual_depth = torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).permute(1, 0, 2, 3).unsqueeze(0)
            residual_depth = (residual_depth / self.args.depth_scale).clamp(0, 1)

        motion = None
        if self.args.use_motion_conditioning:
            if motion_path is None:
                raise ValueError("Validation motion buffer is missing.")
            motion = load_lr_motion(
                motion_path, video.shape[2], H_, W_, self.args.motion_scale, scale=scale,
                motion_at_hr=self.args.motion_at_hr,
            )

        with torch.no_grad():
            self.components.vae.to(self.accelerator.device)
            latent = self.encode_video(video)
            latent = self._maybe_add_depth_residual(latent, residual_depth, training=False)

            patch_size_t = self.state.transformer_config.patch_size_t
            if patch_size_t is not None:
                ncopy = latent.shape[2] % patch_size_t
                # Copy the first frame ncopy times to match patch_size_t
                first_frame = latent[:, :, :1, :, :]  # Get first frame [B, C, 1, H, W]
                latent = torch.cat([first_frame.repeat(1, 1, ncopy, 1, 1), latent], dim=2)

                assert latent.shape[2] % patch_size_t == 0

            attention_kwargs = self._conditioning_attention_kwargs(
                residual_depth if self.args.use_depth_cross_attn else None,
                motion,
                latent,
                training=False,
                dtype=latent.dtype,
            )

            batch_size, num_channels, num_frames, height, width = latent.shape

            # Get prompt embeddings
            self.components.text_encoder.to(self.accelerator.device)
            prompt_embedding = self.encode_text(prompt)
            _, seq_len, _ = prompt_embedding.shape
            prompt_embedding = prompt_embedding.view(batch_size, seq_len, -1).to(dtype=latent.dtype)

            latent = latent.permute(0, 2, 1, 3, 4)

            # Add noise to latent (Select)
            if self.args.noise_step != 0:
                noise = torch.randn_like(latent)
                add_timesteps = torch.full(
                    (batch_size,),
                    fill_value=self.args.noise_step,
                    dtype=torch.long,
                    device=self.accelerator.device,
                )
                latent = self.components.scheduler.add_noise(latent, noise, add_timesteps)

            timesteps = torch.full(
                (batch_size,),
                fill_value=self.args.sr_noise_step,
                dtype=torch.long,
                device=self.accelerator.device,
            )

            # Prepare rotary embeds
            vae_scale_factor_spatial = 2 ** (len(self.components.vae.config.block_out_channels) - 1)
            transformer_config = self.state.transformer_config
            rotary_emb = (
                self.prepare_rotary_positional_embeddings(
                    height=height * vae_scale_factor_spatial,
                    width=width * vae_scale_factor_spatial,
                    num_frames=num_frames,
                    transformer_config=transformer_config,
                    vae_scale_factor_spatial=vae_scale_factor_spatial,
                    device=self.accelerator.device,
                )
                if transformer_config.use_rotary_positional_embeddings
                else None
            )

            # Predict noise (actual is velocity)
            predicted_noise = self.components.transformer(
                hidden_states=latent,
                encoder_hidden_states=prompt_embedding,
                timestep=timesteps,
                image_rotary_emb=rotary_emb,
                attention_kwargs=attention_kwargs,
                return_dict=False,
            )[0]
            
            # Denoise: x0 (x0' = αt x_t - σt * vθ(z_t))
            latent_generate = self.components.scheduler.get_velocity(
                predicted_noise, latent, timesteps
            )
            # get_velocity (function): velocity = sqrt_alpha_prod * input2 - sqrt_one_minus_alpha_prod * input1
            # get_velocity (here): latent_pred = sqrt_alpha_prod * latent - sqrt_one_minus_alpha_prod * predicted_noise

            # generate video
            if patch_size_t is not None and ncopy > 0:
                latent_generate = latent_generate[:, ncopy:, :, :, :]
            # Scheduler arithmetic can promote the predicted latent to fp32,
            # while the validation VAE is loaded in the training weight dtype.
            video = pipe.decode_latents(latent_generate.to(dtype=pipe.vae.dtype))
            video = pipe.video_processor.postprocess_video(video=video, output_type='pil')
            video = CogVideoXPipelineOutput(frames=video).frames[0]
            
        return [("video", video)]

    # Similar to diffusers.pipelines.hunyuandit.pipeline_hunyuandit.get_resize_crop_region_for_grid
    def get_resize_crop_region_for_grid(self, src, tgt_width, tgt_height):
        tw = tgt_width
        th = tgt_height
        h, w = src
        r = h / w
        if r > (th / tw):
            resize_height = th
            resize_width = int(round(th / h * w))
        else:
            resize_width = tw
            resize_height = int(round(tw / w * h))

        crop_top = int(round((th - resize_height) / 2.0))
        crop_left = int(round((tw - resize_width) / 2.0))

        return (crop_top, crop_left), (crop_top + resize_height, crop_left + resize_width)

    def prepare_rotary_positional_embeddings(
        self,
        height: int,
        width: int,
        num_frames: int,
        transformer_config: Dict,
        vae_scale_factor_spatial: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
    
        grid_height = height // (vae_scale_factor_spatial * transformer_config.patch_size)
        grid_width = width // (vae_scale_factor_spatial * transformer_config.patch_size)

        p = transformer_config.patch_size
        p_t = transformer_config.patch_size_t

        base_size_width = transformer_config.sample_width // p
        base_size_height = transformer_config.sample_height // p

        if p_t is None:
            # CogVideoX 1.0
            grid_crops_coords = self.get_resize_crop_region_for_grid(
                (grid_height, grid_width), base_size_width, base_size_height
            )
            freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
                embed_dim=transformer_config.attention_head_dim,
                crops_coords=grid_crops_coords,
                grid_size=(grid_height, grid_width),
                temporal_size=num_frames,
                device=device,
            )
        else:
            # CogVideoX 1.5
            base_num_frames = (num_frames + p_t - 1) // p_t

            freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
                embed_dim=transformer_config.attention_head_dim,
                crops_coords=None,
                grid_size=(grid_height, grid_width),
                temporal_size=base_num_frames,
                grid_type="slice",
                max_size=(base_size_height, base_size_width),
                device=device,
            )

        return freqs_cos, freqs_sin

register("dove-s2", "lora", DOVES2Trainer)
