from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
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

from ..utils import register
from functools import partial
from torchvision import transforms
from diffusers.pipelines.cogvideo.pipeline_output import CogVideoXPipelineOutput
from .rgbd import add_depth_input_channel, append_depth, match_depth_resolution
from .depth_residual import DepthResidualEncoder
from .depth_cross_attn import DepthCrossAttnConditioner, install_depth_cross_attn_processors, latent_token_grid
from .motion_cross_attn import build_motion_cross_attn, load_lr_motion
class DOVES1Trainer(Trainer):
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
                raise ValueError("RGBD depth conditioning requires --is_latent false so depth is encoded with each LQ video.")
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
        if (
            components.depth_cross_attn is not None
            or components.motion_cross_attn is not None
            or self.args.causal_attention
        ):
            install_depth_cross_attn_processors(
                components.transformer,
                components.depth_cross_attn,
                components.motion_cross_attn,
                causal=self.args.causal_attention,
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

    def _rgbd_video(self, rgb: torch.Tensor, depth: torch.Tensor | None) -> torch.Tensor:
        """Append normalized depth to RGB, aligned to the VAE input grid."""
        if not self.args.use_depth_conditioning:
            return rgb
        if depth is None:
            # Targets remain RGB: a zero depth plane makes the target latent
            # independent of the conditioning signal.
            return append_depth(rgb, None)
        return append_depth(rgb, depth)

    def _maybe_add_depth_residual(
        self,
        latent: torch.Tensor,
        depth: torch.Tensor | None,
        *,
        training: bool,
    ) -> torch.Tensor:
        """Fuse trainable depth residual into an RGB latent [B,C,F,H,W].

        ``depth`` must already be normalized to [0, 1] (dataset / caller).
        """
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
        ret = {"encoded_hq_videos": [], "encoded_lq_videos": [], "hq_videos": [], "lq_videos": [], "depths": [], "motions": [], "prompts": [], "prompt_embeddings": [], "video_metadatas": [], "encoded_video_metadatas": []}

        for sample in samples:
            ret["hq_videos"].append(sample["hq_video"])
            ret["lq_videos"].append(sample["lq_video"])
            if sample["depth"] is not None:
                ret["depths"].append(sample["depth"])
            if sample["motion"] is not None:
                ret["motions"].append(sample["motion"])
            ret["prompts"].append(sample["prompt"])
            ret["prompt_embeddings"].append(sample["prompt_embedding"])
            ret["video_metadatas"].append(sample["video_metadata"])
            if sample["encoded_hq_video"] != None:
                ret["encoded_hq_videos"].append(sample["encoded_hq_video"])
            if sample["encoded_lq_video"] != None:
                ret["encoded_lq_videos"].append(sample["encoded_lq_video"])
            if sample["encoded_video_metadata"] != None:
                ret["encoded_video_metadatas"].append(sample["encoded_video_metadata"])

        ret["hq_videos"] = torch.stack(ret["hq_videos"])
        ret["lq_videos"] = torch.stack(ret["lq_videos"])
        if ret["depths"]:
            ret["depths"] = torch.stack(ret["depths"])
        if ret["motions"]:
            ret["motions"] = torch.stack(ret["motions"])
        ret["prompt_embeddings"] = torch.stack(ret["prompt_embeddings"])
        if len(ret["encoded_hq_videos"]) > 0:
            ret["encoded_hq_videos"] = torch.stack(ret["encoded_hq_videos"])
        if len(ret["encoded_lq_videos"]) > 0:
            ret["encoded_lq_videos"] = torch.stack(ret["encoded_lq_videos"])

        return ret

    @override
    def compute_loss(self, batch) -> torch.Tensor:
        prompt_embedding = batch["prompt_embeddings"]
        attention_kwargs = None
        depths = None
        if self.args.is_latent:
            lq_latent = batch["encoded_lq_videos"]
            hq_latent = batch["encoded_hq_videos"]
        else:
            with torch.no_grad():
                self.components.vae.to(self.accelerator.device)
                lq_videos = self._rgbd_video(batch["lq_videos"], batch["depths"] if self.args.use_depth_conditioning else None)
                hq_videos = self._rgbd_video(batch["hq_videos"], None)
                mix_videos = torch.cat([lq_videos, hq_videos], dim=0).to(self.accelerator.device)
                mix_latent = self.encode_video(mix_videos)
                lq_latent, hq_latent = mix_latent.chunk(2, dim=0)
            depths = batch["depths"] if (
                (self.args.use_depth_residual or self.args.use_depth_cross_attn)
                and batch.get("depths") is not None
                and len(batch["depths"]) > 0
            ) else None
            if depths is not None and not isinstance(depths, torch.Tensor):
                depths = None
            lq_latent = self._maybe_add_depth_residual(lq_latent, depths, training=True)
        motions = batch.get("motions")
        if not (self.args.use_motion_conditioning and isinstance(motions, torch.Tensor)):
            motions = None

        # Shape of prompt_embedding: [B, seq_len, hidden_size]
        # Shape of latent: [B, C, F, H, W]

        ncopy = 0
        patch_size_t = self.state.transformer_config.patch_size_t
        if patch_size_t is not None:
            ncopy = lq_latent.shape[2] % patch_size_t
            # Copy the first frame ncopy times to match patch_size_t
            lq_first_frame = lq_latent[:, :, :1, :, :]  # Get first frame [B, C, 1, H, W]
            lq_latent = torch.cat([lq_first_frame.repeat(1, 1, ncopy, 1, 1), lq_latent], dim=2)

            hq_first_frame = hq_latent[:, :, :1, :, :]  # Get first frame [B, C, 1, H, W]
            hq_latent = torch.cat([hq_first_frame.repeat(1, 1, ncopy, 1, 1), hq_latent], dim=2)

            assert lq_latent.shape[2] % patch_size_t == 0 and hq_latent.shape[2] % patch_size_t == 0

        attention_kwargs = self._conditioning_attention_kwargs(
            depths, motions, lq_latent, training=True, dtype=lq_latent.dtype
        )

        batch_size, num_channels, num_frames, height, width = lq_latent.shape

        # Get prompt embeddings
        _, seq_len, _ = prompt_embedding.shape
        prompt_embedding = prompt_embedding.view(batch_size, seq_len, -1).to(dtype=lq_latent.dtype)

        lq_latent = lq_latent.permute(0, 2, 1, 3, 4)  # from [B, C, F, H, W] to [B, F, C, H, W]
        reshape_hq_latent = hq_latent.permute(0, 2, 1, 3, 4)  # from [B, C, F, H, W] to [B, F, C, H, W]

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

        hidden_states = lq_latent
        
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
            hidden_states=hidden_states,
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
        # get_velocity (function): velocity = sqrt_alpha_prod * input2 - sqrt_one_minus_alpha_prod * input1
        # get_velocity (here): latent_pred = sqrt_alpha_prod * lq_latent - sqrt_one_minus_alpha_prod * predicted_noise

        # Calculate loss (MSE)
        loss = F.mse_loss(latent_pred.float(), reshape_hq_latent.float(), reduction="mean")

        return loss

    @override
    def validation_step(
        self, eval_data: Dict[str, Any], pipe: CogVideoXPipeline
    ) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        """
        Return the data that needs to be saved. For videos, the data format is List[PIL],
        and for images, the data format is PIL
        """
        prompt, video, ref_video = eval_data["prompt"], eval_data["video_tensor"], eval_data["ref_video"]
        depth_path, motion_path = eval_data.get("depth_condition"), eval_data.get("motion_condition")

        # [F, C, H, W]
        H_, W_ = video.shape[2], video.shape[3]
        input_frames = video.shape[0]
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
            if array.shape[0] < input_frames:
                if array.shape[0] == 0:
                    raise ValueError(f"Empty validation depth array: {depth_path}")
                array = np.concatenate([array, np.repeat(array[-1:], input_frames - array.shape[0], axis=0)], axis=0)
            elif array.shape[0] > input_frames:
                array = array[:input_frames]
            array = match_depth_resolution(array, H_, W_, self.args.depth_at_hr, scale=scale)
            depth = torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).permute(1, 0, 2, 3).unsqueeze(0)
            depth = (depth / self.args.depth_scale).clamp(0, 1)
            video = self._rgbd_video(video, depth)

        residual_depth = None
        if self.args.use_depth_residual or self.args.use_depth_cross_attn:
            array = np.load(depth_path, mmap_mode="r")
            if array.ndim != 4 or array.shape[1] != 1:
                raise ValueError(f"Invalid validation depth shape {array.shape}: {depth_path}")
            if array.shape[0] < input_frames:
                if array.shape[0] == 0:
                    raise ValueError(f"Empty validation depth array: {depth_path}")
                array = np.concatenate([array, np.repeat(array[-1:], input_frames - array.shape[0], axis=0)], axis=0)
            elif array.shape[0] > input_frames:
                array = array[:input_frames]
            array = match_depth_resolution(array, H_, W_, self.args.depth_at_hr, scale=scale)
            residual_depth = torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).permute(1, 0, 2, 3).unsqueeze(0)
            residual_depth = (residual_depth / self.args.depth_scale).clamp(0, 1)

        motion = None
        if self.args.use_motion_conditioning:
            if motion_path is None:
                raise ValueError("Validation motion buffer is missing.")
            motion = load_lr_motion(
                motion_path, input_frames, H_, W_, self.args.motion_scale, scale=scale,
                motion_at_hr=self.args.motion_at_hr,
            )

        with torch.no_grad():
            self.components.vae.to(self.accelerator.device)
            latent = self.encode_video(video)
            latent = self._maybe_add_depth_residual(latent, residual_depth, training=False)

            ncopy = 0
            patch_size_t = self.state.transformer_config.patch_size_t
            if patch_size_t is not None:
                ncopy = latent.shape[2] % patch_size_t
                # Copy the first frame ncopy times to match patch_size_t
                first_frame = latent[:, :, :1, :, :]  # Get first frame [B, C, 1, H, W]
                latent = torch.cat([first_frame.repeat(1, 1, ncopy, 1, 1), latent], dim=2)

                assert latent.shape[2] % patch_size_t == 0

            attention_kwargs = self._conditioning_attention_kwargs(
                residual_depth,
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

            hidden_states = latent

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
                hidden_states=hidden_states,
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

            # # output video as PIL list
            # video = pipe.video_processor.postprocess_video(video=video, output_type='pil')
            # video = CogVideoXPipelineOutput(frames=video).frames[0]

            # output video as tensor [B, C, F, H, W]
            video = (video * 0.5 + 0.5).clamp(0.0, 1.0)
            
        return [("video", video[0])]
    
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

register("dove-s1", "lora", DOVES1Trainer)
