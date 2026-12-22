import argparse
import datetime
import logging
from pathlib import Path
from typing import Any, List, Literal, Tuple

from pydantic import BaseModel, ValidationInfo, field_validator


class Args(BaseModel):
    ########## Model ##########
    model_path: Path
    model_name: str
    model_type: Literal["real-sr", "real-sr-image-video"]
    training_type: Literal["lora", "sft"] = "lora"

    ########## Output ##########
    output_dir: Path = Path("train_results/{:%Y-%m-%d-%H-%M-%S}".format(datetime.datetime.now()))
    report_to: Literal["tensorboard", "wandb", "all"] | None = None
    tracker_name: str = "VSR"

    ########## Data ###########
    data_root: Path
    image_data_root: Path | None = None
    caption_column: Path | None = None
    image_column: Path | None = None
    video_column: Path
    lq_video_column: Path | None = None
    sr_scale: int = 4
    depth_video_column: Path | None = None
    motion_video_column: Path | None = None
    use_depth_conditioning: bool = False
    use_depth_residual: bool = False
    use_depth_cross_attn: bool = False
    use_motion_conditioning: bool = False
    depth_scale: float = 0.05
    motion_scale: float = 0.05
    motion_dropout: float = 0.25
    motion_cross_scale_init: float = 1.0
    init_motion_cross_attn_from: Path | None = None
    depth_dropout: float = 0.25
    depth_fuse_init: float = 0.0
    depth_residual_hidden: int = 32
    depth_cross_tokens: int = 32
    depth_cross_hidden: int = 32
    depth_cross_scale_init: float = 1.0
    depth_cross_window: int = 0
    depth_cross_subpatch: int = 1
    depth_cross_raw: bool = False
    causal_attention: bool = False
    causal_band: int = 0
    loss_last_frames: int = 0
    latent_loss_only: bool = False
    tae_loss_decoder: str | None = None
    tae_dists_weight: float = 0.0
    tae_loss_frames: int = 3
    s2_windowed: bool = False
    temporal_patch_one: bool = False
    lr_latent_proj: str | None = None
    ctx_kv_frames: int = 0
    ctx_kv_control: bool = False
    ctx_kv_chain: bool = False
    ctx_kv_pool: int = 1
    warp_frames: int = 0
    mem_compress_frames: int = 0
    mem_compress_use: int = 0
    use_history_cross_attn: bool = False
    history_frames: int = 8
    history_hidden: int = 64
    history_pool: int = 2
    history_scale_init: float = 0.1
    history_truncate_prob: float = 0.25
    history_train_masked: bool = False
    history_mode: str = "branch"
    history_adapter_rank: int = 32
    history_bias_init: float = -3.0
    history_modulation_init: bool = True
    history_lr_mult: float = 1.0
    history_stats_every: int = 10
    history_distill_ctx: int = 0
    history_distill_weight: float = 1.0
    history_layer_start: int = 0
    history_layer_end: int = -1
    init_history_cross_attn_from: Path | None = None
    depth_at_hr: bool = False
    motion_at_hr: bool = False
    init_depth_residual_from: Path | None = None
    init_depth_cross_attn_from: Path | None = None

    ########## Training #########
    resume_from_checkpoint: Path | None = None
    init_lora_from: Path | None = None

    seed: int | None = None
    train_epochs: int
    train_steps: int | None = None
    checkpointing_steps: int = 200
    checkpointing_limit: int = 10

    batch_size: int
    gradient_accumulation_steps: int = 1

    train_resolution: Tuple[int, int, int]  # shape: (frames, height, width)
    crop_mode: str = "random_crop" # for sr

    mixed_precision: Literal["no", "fp16", "bf16"]

    learning_rate: float = 2e-5
    optimizer: str = "adamw"
    beta1: float = 0.9
    beta2: float = 0.95
    beta3: float = 0.98
    epsilon: float = 1e-8
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0

    lr_scheduler: str = "constant_with_warmup"
    lr_warmup_steps: int = 100
    lr_num_cycles: int = 1
    lr_power: float = 1.0
    lr_warmup_type: str = "linear"

    num_workers: int = 8
    pin_memory: bool = True

    gradient_checkpointing: bool = True
    enable_slicing: bool = True
    enable_tiling: bool = True
    nccl_timeout: int = 1800
    stastic_frequency: int = 100

    ########## Lora ##########
    rank: int = 128
    lora_alpha: int = 64
    target_modules: List[str] = ["to_q", "to_k", "to_v", "to_out.0"]

    ########## Validation ##########
    do_validation: bool = False
    validate_at_start: bool = False
    validation_steps: int | None
    validation_dir: Path | None  # if set do_validation, should not be None
    validation_prompts: str | None  # if set do_validation, should not be None
    validation_images: str | None  # if set do_validation and model_type == i2v, should not be None
    validation_videos: str | None  # if set do_validation and model_type == v2v, should not be None
    validation_ref_videos: str | None
    validation_depth_videos: str | None = None
    validation_motion_videos: str | None = None
    gen_fps: int = 15
    raw_test: bool = False # Whether to use raw image for validation
    validation_max_frames: int = 0
    validation_chunk_len: int = 0
    validation_overlap_t: int = 8
    num_inference_steps: int = 50
    eval_metric_list: str = '' # ["psnr", "ssim", "lpips", "dists", "clipiqa", "musiq", "maniqa", 'niqe']

    ########## SR ##########
    is_latent: bool = False
    is_prompt_latent: bool = False
    is_cache: bool = True
    prompt_cache: str = "prompt_embeddings"
    empty_prompt: bool = True
    empty_ratio: float = 0.0 # The ratio of empty prompt in the training set
    sr_noise_step: int = 399
    degradation_config: str = "configs/degradation.yaml"  # if set model_type == real-sr, should not be None
    is_image_video_mix: bool = False # Whether to use video and image mix for training
    image_step: int = 0
    video_step: int = 0
    use_optical_flow: bool = False # Whether to use optical flow
    is_learnable_fuse: bool = False # Whether to use learnable optical flow
    image_ratio: float = 0.0 # The ratio of image and video in the training set

    ########## Flow Match ##########
    noise_step: int = 700
    shift_t: float = 1.0

    ########## GAN ##########
    diffusion_gan_max_timestep: int = 1000
    gen_cls_loss_weight: float = 5e-3

    ########## Perceptual Loss ##########
    use_perceptual_loss: bool = False
    ea_dists_weight: float = 0.0
    dists_weight: float = 0.0
    ea_lpips_weight: float = 0.0
    lpips_weight: float = 0.0
    lpips_extra_weight: float = 0.0  # LPIPS added on top of whichever perceptual loss is active
    mse_weight: float = 1.0
    frame_diff_weight: float = 0.0


    @field_validator("image_column")
    def validate_image_column(cls, v: str | None, info: ValidationInfo) -> str | None:
        values = info.data
        if values.get("model_type") == "i2v" and not v:
            logging.warning(
                "No `image_column` specified for i2v model. Will automatically extract first frames from videos as conditioning images."
            )
        return v

    @field_validator("validation_dir", "validation_videos")
    def validate_validation_required_fields(cls, v: Any, info: ValidationInfo) -> Any:
        values = info.data
        if values.get("do_validation") and not v:
            field_name = info.field_name
            raise ValueError(f"{field_name} must be specified when do_validation is True")
        return v

    @field_validator("validation_images")
    def validate_validation_images(cls, v: str | None, info: ValidationInfo) -> str | None:
        values = info.data
        if values.get("do_validation") and values.get("model_type") == "i2v" and not v:
            raise ValueError(
                "validation_images must be specified when do_validation is True and model_type is i2v"
            )
        return v

    @field_validator("validation_videos")
    def validate_validation_videos(cls, v: str | None, info: ValidationInfo) -> str | None:
        values = info.data
        if values.get("do_validation") and values.get("model_type") == "v2v" and not v:
            raise ValueError(
                "validation_videos must be specified when do_validation is True and model_type is v2v"
            )
        return v

    @field_validator("validation_steps")
    def validate_validation_steps(cls, v: int | None, info: ValidationInfo) -> int | None:
        values = info.data
        if values.get("do_validation"):
            if v is None:
                raise ValueError("validation_steps must be specified when do_validation is True")
            # if values.get("checkpointing_steps") and v % values["checkpointing_steps"] != 0:
            #     raise ValueError("validation_steps must be a multiple of checkpointing_steps")
        return v

    @field_validator("train_resolution")
    def validate_train_resolution(cls, v: Tuple[int, int, int], info: ValidationInfo) -> str:
        try:
            frames, height, width = v

            # # Check if (frames - 1) is multiple of 8
            # if (frames - 1) % 8 != 0:
            #     raise ValueError("Number of frames - 1 must be a multiple of 8")

            # Check resolution for cogvideox-5b models
            model_name = info.data.get("model_name", "")
            if model_name in ["cogvideox-5b-i2v", "cogvideox-5b-t2v"]:
                if (height, width) != (480, 720):
                    raise ValueError(
                        "For cogvideox-5b models, height must be 480 and width must be 720"
                    )

            return v

        except ValueError as e:
            if (
                str(e) == "not enough values to unpack (expected 3, got 0)"
                or str(e) == "invalid literal for int() with base 10"
            ):
                raise ValueError("train_resolution must be in format 'frames x height x width'")
            raise e

    @field_validator("mixed_precision")
    def validate_mixed_precision(cls, v: str, info: ValidationInfo) -> str:
        if v == "fp16" and "cogvideox-2b" not in str(info.data.get("model_path", "")).lower():
            logging.warning(
                "All CogVideoX models except cogvideox-2b were trained with bfloat16. "
                "Using fp16 precision may lead to training instability."
            )
        return v

    @classmethod
    def parse_args(cls):
        """Parse command line arguments and return Args instance"""
        parser = argparse.ArgumentParser()
        # Required arguments
        parser.add_argument("--model_path", type=str, required=True)
        parser.add_argument("--model_name", type=str, required=True)
        parser.add_argument("--model_type", type=str, required=True)
        parser.add_argument("--training_type", type=str, required=True)
        parser.add_argument("--output_dir", type=str, required=True)
        parser.add_argument("--data_root", type=str, required=True)
        parser.add_argument("--image_data_root", type=str, default=None)
        parser.add_argument("--caption_column", type=str, default=None)
        parser.add_argument("--video_column", type=str, required=True)
        parser.add_argument(
            "--lq_video_column", type=str, default=None,
            help="Manifest of paired low-resolution videos. Enables deterministic paired SR training.",
        )
        parser.add_argument(
            "--sr_scale", type=int, default=4,
            help="Integer scale from paired LQ frames to HQ. 4 is 120p to 480p; 8 is 60p to 480p.",
        )
        parser.add_argument("--depth_video_column", type=str, default=None,
                            help="Manifest of HR-aligned depth videos (one scalar depth value per pixel).")
        parser.add_argument("--motion_video_column", type=str, default=None,
                            help="Manifest of low-resolution motion arrays [F,2,H,W] with vx/vy in channels 0/1.")
        parser.add_argument("--use_depth_conditioning", type=lambda x: x.lower() == 'true', default=False,
                            help="Legacy RGBD VAE 4th-channel path (frozen conv_in expansion).")
        parser.add_argument("--use_depth_residual", type=lambda x: x.lower() == 'true', default=False,
                            help="Trainable attention-gated depth residual fused into RGB latents.")
        parser.add_argument("--use_depth_cross_attn", type=lambda x: x.lower() == 'true', default=False,
                            help="IP-Adapter-style depth tokens into CogVideoX joint attn (extra K/V).")
        parser.add_argument("--use_motion_conditioning", type=lambda x: x.lower() == 'true', default=False,
                            help="Low-resolution velocity tokens in CogVideoX attn. Uses --depth_cross_window, --depth_cross_subpatch, and --depth_cross_hidden. Not compatible with RGBD or the depth residual.")
        parser.add_argument("--depth_scale", type=float, default=0.05,
                            help="Raw EXR depth value mapped to normalized depth 1.0.")
        parser.add_argument("--motion_scale", type=float, default=0.05,
                            help="Absolute raw EXR motion value mapped to normalized motion +/-1.0.")
        parser.add_argument("--motion_dropout", type=float, default=0.25,
                            help="Probability of dropping the motion attention branch on a training batch.")
        parser.add_argument("--motion_cross_scale_init", type=float, default=1.0,
                            help="Initial per-layer motion cross-attn scale (softplus-parameterized).")
        parser.add_argument("--init_motion_cross_attn_from", type=str, default=None,
                            help="Optional path to a motion_cross_attn.pt (or checkpoint dir containing it).")
        parser.add_argument("--depth_dropout", type=float, default=0.25,
                            help="Probability of dropping depth conditioning on a training batch.")
        parser.add_argument("--depth_fuse_init", type=float, default=0.0,
                            help="Initial fuse scale for the depth residual (softplus-parameterized).")
        parser.add_argument("--depth_residual_hidden", type=int, default=32,
                            help="Hidden channels in the depth residual encoder.")
        parser.add_argument("--depth_cross_tokens", type=int, default=32,
                            help="Unused. Depth tokens follow the video patch grid of the padded latent.")
        parser.add_argument("--depth_cross_hidden", type=int, default=32,
                            help="Hidden channels in the depth token encoder.")
        parser.add_argument("--depth_cross_scale_init", type=float, default=1.0,
                            help="Initial per-layer depth cross-attn scale (softplus-parameterized).")
        parser.add_argument("--depth_cross_window", type=int, default=0,
                            help="Spatial radius for depth attention. 0 uses every patch token. 1 uses a 3x3 neighborhood plus a separate clip token.")
        parser.add_argument("--depth_cross_subpatch", type=int, default=1,
                            help="Depth cells per video patch edge. 4 keeps a 4x4 block instead of one pooled token.")
        parser.add_argument("--depth_cross_raw", type=lambda x: x.lower() == "true", default=False,
                            help="Project each depth cell from its raw pixels. No convolution or pooling.")
        parser.add_argument("--causal_attention", type=lambda x: x.lower() == "true", default=False,
                            help="Frame-causal temporal attention (temporal token t sees tokens <= t) and causal depth/motion conditioners. Needs windows of 8k+1 frames.")
        parser.add_argument("--causal_band", type=int, default=0,
                            help="With --causal_attention: frame t sees only frames t-band..t (0 = whole past). Matches the K/V-cache stream.")
        parser.add_argument("--loss_last_frames", type=int, default=0,
                            help="Decode and score only the last N frames of each clip (earlier frames are history). 0 = all.")
        parser.add_argument("--latent_loss_only", type=lambda x: x.lower() == "true", default=False,
                            help="Stage 2 per-frame path: no VAE decode / pixel loss. MSE (+ frame_diff_weight * L1 of consecutive-frame differences) between the predicted x0 latents and the stock-VAE posterior-mean latents of the HQ frames (scored on the last --loss_last_frames frames). Same objective family as distillation.")
        parser.add_argument("--tae_loss_decoder", type=str, default=None,
                            help="With --latent_loss_only: TAE1F state dict (P1b). The last --tae_loss_frames predicted latents are decoded by this frozen decoder and scored with DISTS vs the HQ frames.")
        parser.add_argument("--tae_dists_weight", type=float, default=0.0, help="Weight of that TAE-decoded DISTS term (0 = off).")
        parser.add_argument("--tae_loss_frames", type=int, default=3, help="Frames (the last N of the loss window) decoded for the TAE DISTS term.")
        parser.add_argument("--s2_windowed", type=lambda x: x.lower() == "true", default=False,
                            help="Stage 2: encode and decode the whole 8k+1-frame clip at once (as inference does) instead of one latent per frame. Needed for causal training.")
        parser.add_argument("--temporal_patch_one", type=lambda x: x.lower() == "true", default=False,
                            help="Stage 2: DiT patch_size_t 2 -> 1 (one token per latent frame). Converts patch_embed.proj and proj_out and trains them; saved as patch_io.pt.")
        parser.add_argument("--lr_latent_proj", type=str, default=None,
                            help="Stage 2 (per-frame latents): path to lr_latent_proj.pt. Replaces the bilinear upscale + VAE encode of the LQ frames with the light LR->latent projection (run on the full LR frame, then cropped), as inference does with --lr-latent-proj.")
        parser.add_argument("--ctx_kv_frames", type=int, default=0,
                            help="Stage 2 (needs --temporal_patch_one): the DiT sees one frame; the previous N frames, each run through the model alone, give detached per-layer K/V that the current frame's self-attention also reads. The training clip is N + target frames. 0 = off.")
        parser.add_argument("--ctx_kv_control", type=lambda x: x.lower() == "true", default=False,
                            help="With --ctx_kv_frames: same clip, targets and loss but no history at all (the fine-tuned ctx0 control).")
        parser.add_argument("--ctx_kv_chain", type=lambda x: x.lower() == "true", default=False,
                            help="With --ctx_kv_frames: the cached K/V of a frame are the ones its own generation pass produced (reading its own history), not a separate run of the frame alone. Frames are generated in sequence; the first N are a no-grad burn-in. One pass per frame at inference.")
        parser.add_argument("--ctx_kv_pool", type=int, default=1,
                            help="With --ctx_kv_frames: average-pool the cached history K/V P x P over the token grid before the current frame reads them (P=1 off). Cuts the attention keys by P^2.")
        parser.add_argument("--warp_frames", type=int, default=0,
                            help="Stage 2 (needs --temporal_patch_one, --use_motion_conditioning): the DiT sees one frame; the previous N frames' LR latents, warped into the current frame with the motion buffer, are appended to its input channels (patch_embed.proj is widened, new columns start at zero). The training clip is N + target frames. 0 = off.")
        parser.add_argument("--mem_compress_frames", type=int, default=0,
                            help="Stage 2 (needs --temporal_patch_one, --use_motion_conditioning): a learned compressor (transformer.mem_compress) turns the previous N frames' LR latents into ONE memory frame; the DiT sees the 2-frame window [memory, current] (explicit ctx1 path). The memory frame starts as frame t-1 (zero-init residual). The training clip is N + target frames. 0 = off.")
        parser.add_argument("--mem_compress_use", type=int, default=0,
                            help="With --mem_compress_frames N: how many past frames the compressor may see (0 = all N). 1 = matched control that only sees frame t-1.")
        parser.add_argument("--use_history_cross_attn", type=lambda x: x.lower() == "true", default=False,
                            help="Stage 2: feed the DiT one frame's tokens and give it the previous --history_frames low-res frames through a cross-attention branch. Needs --temporal_patch_one.")
        parser.add_argument("--history_frames", type=int, default=8,
                            help="History slots. The training clip is history_frames + target frames; the last frames are the targets.")
        parser.add_argument("--history_hidden", type=int, default=64, help="Channels of the history frame encoder.")
        parser.add_argument("--history_pool", type=int, default=2, help="Average-pool history tokens pool x pool (fewer keys).")
        parser.add_argument("--history_scale_init", type=float, default=0.1, help="Initial per-layer gain of the history branch.")
        parser.add_argument("--history_truncate_prob", type=float, default=0.25,
                            help="Chance a training sample sees only a random number (0..history_frames) of its newest history frames, as at stream start.")
        parser.add_argument("--history_train_masked", type=lambda v: str(v).lower() == "true", default=False,
                            help="Control: every training sample sees no history (same code path, same weights trained).")
        parser.add_argument("--history_mode", type=str, default="branch", choices=["branch", "memory"],
                            help="branch: separate cross-attention branch. memory: history keys/values join the self-attention softmax.")
        parser.add_argument("--history_adapter_rank", type=int, default=32,
                            help="memory mode: rank of the per-layer residual adapter on the memory tokens (0 = none).")
        parser.add_argument("--history_bias_init", type=float, default=-3.0,
                            help="memory mode: initial logit bias on memory keys (low = start close to the pretrained attention).")
        parser.add_argument("--history_modulation_init", type=lambda v: str(v).lower() == "true", default=True,
                            help="memory mode: initialise each layer's memory LayerNorm to that block's timestep-modulated norm1 "
                                 "(at --sr_noise_step), so memory tokens match the scale of the current frame's tokens.")
        parser.add_argument("--history_lr_mult", type=float, default=1.0,
                            help="Learning-rate multiplier for the history module's parameters.")
        parser.add_argument("--history_distill_ctx", type=int, default=0,
                            help="Memory distillation: also match (latent MSE) the same model's prediction with this many previous "
                                 "LR frames as explicit DiT context and the memory off (stop-gradient teacher). 0 = off.")
        parser.add_argument("--history_distill_weight", type=float, default=1.0,
                            help="Weight of the memory-distillation latent MSE.")
        parser.add_argument("--history_layer_start", type=int, default=0,
                            help="memory mode: first DiT block that gets memory K/V.")
        parser.add_argument("--history_layer_end", type=int, default=-1,
                            help="memory mode: block after the last one with memory (exclusive; -1 = through the last block).")
        parser.add_argument("--history_stats_every", type=int, default=10,
                            help="Log memory attention mass and history-module gradient norms every N optimizer steps (0 = off).")
        parser.add_argument("--init_history_cross_attn_from", type=str, default=None,
                            help="history_cross_attn.pt (or its directory) to start from.")
        parser.add_argument("--depth_at_hr", type=lambda x: x.lower() == "true", default=False,
                            help="Feed ground-truth depth at the HQ pixel grid instead of the x4 center sample.")
        parser.add_argument("--motion_at_hr", type=lambda x: x.lower() == "true", default=False,
                            help="Feed velocity at the 480p pixel grid instead of the low-resolution center sample.")
        parser.add_argument("--init_depth_residual_from", type=str, default=None,
                            help="Optional path to a depth_residual.pt (or checkpoint dir containing it).")
        parser.add_argument("--init_depth_cross_attn_from", type=str, default=None,
                            help="Optional path to a depth_cross_attn.pt (or checkpoint dir containing it).")
        parser.add_argument("--train_resolution", type=str, required=True)
        parser.add_argument("--report_to", type=str, required=True)
        parser.add_argument("--crop_mode", type=str, default="random_crop") # for sr

        # Training hyperparameters
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--train_epochs", type=int, default=10)
        parser.add_argument("--train_steps", type=int, default=None)
        parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
        parser.add_argument("--batch_size", type=int, default=1)
        parser.add_argument("--learning_rate", type=float, default=2e-5)
        parser.add_argument("--optimizer", type=str, default="adamw")
        parser.add_argument("--beta1", type=float, default=0.9)
        parser.add_argument("--beta2", type=float, default=0.95)
        parser.add_argument("--beta3", type=float, default=0.98)
        parser.add_argument("--epsilon", type=float, default=1e-8)
        parser.add_argument("--weight_decay", type=float, default=1e-4)
        parser.add_argument("--max_grad_norm", type=float, default=1.0)

        # Learning rate scheduler
        parser.add_argument("--lr_scheduler", type=str, default="constant_with_warmup")
        parser.add_argument("--lr_warmup_steps", type=int, default=100)
        parser.add_argument("--lr_num_cycles", type=int, default=1)
        parser.add_argument("--lr_power", type=float, default=1.0)
        parser.add_argument("--lr_warmup_type", type=str, default="linear")

        # Data loading
        parser.add_argument("--num_workers", type=int, default=8)
        parser.add_argument("--pin_memory", type=lambda x: x.lower() == 'true', default=True) # 固定数据到CUDA
        parser.add_argument("--image_column", type=str, default=None)

        # Model configuration
        parser.add_argument("--mixed_precision", type=str, default="no")
        parser.add_argument("--gradient_checkpointing", type=lambda x: x.lower() == 'true', default=True)
        parser.add_argument("--enable_slicing", type=lambda x: x.lower() == 'true', default=True)
        parser.add_argument("--enable_tiling", type=lambda x: x.lower() == 'true', default=True)
        parser.add_argument("--nccl_timeout", type=int, default=1800)
        parser.add_argument("--stastic_frequency", type=int, default=100)

        # LoRA parameters
        parser.add_argument("--rank", type=int, default=128)
        parser.add_argument("--lora_alpha", type=int, default=64)
        parser.add_argument(
            "--target_modules", type=str, nargs="+", default=["to_q", "to_k", "to_v", "to_out.0"]
        )

        # Checkpointing
        parser.add_argument("--checkpointing_steps", type=int, default=200)
        parser.add_argument("--checkpointing_limit", type=int, default=10)
        parser.add_argument("--resume_from_checkpoint", type=str, default=None)
        parser.add_argument("--init_lora_from", type=str, default=None,
                            help="Initialize transformer LoRA weights only; do not restore optimizer/training state.")

        # Validation
        parser.add_argument("--do_validation", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--validate_at_start", type=lambda x: x.lower() == 'true', default=False,
                            help="Run validation before the first optimizer update.")
        parser.add_argument("--validation_steps", type=int, default=None)
        parser.add_argument("--validation_dir", type=str, default=None)
        parser.add_argument("--validation_prompts", type=str, default=None)
        parser.add_argument("--validation_images", type=str, default=None)
        parser.add_argument("--validation_videos", type=str, default=None)
        parser.add_argument("--validation_ref_videos", type=str, default=None)
        parser.add_argument("--validation_depth_videos", type=str, default=None)
        parser.add_argument("--validation_motion_videos", type=str, default=None)
        parser.add_argument("--gen_fps", type=int, default=15)
        parser.add_argument("--raw_test", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--validation_max_frames", type=int, default=0,
                            help="Limit each validation video to this many frames; 0 uses every frame.")
        parser.add_argument("--validation_chunk_len", type=int, default=0,
                            help="Frames per temporal chunk for raw validation; 0 disables chunking")
        parser.add_argument("--validation_overlap_t", type=int, default=8,
                            help="Overlapping frames between raw-validation chunks")
        parser.add_argument("--num_inference_steps", type=int, default=50)
        parser.add_argument("--eval_metric_list", type=str, default='') # ["psnr", "ssim", "lpips", "dists", "clipiqa", "musiq", "maniqa", 'niqe']

        # SR parameters
        parser.add_argument("--is_latent", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--is_prompt_latent", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--is_cache", type=lambda x: x.lower() == 'true', default=True)
        parser.add_argument("--empty_prompt", type=lambda x: x.lower() == 'true', default=True)
        parser.add_argument("--empty_ratio", type=float, default=0.0) # The ratio of empty prompt in the training set
        parser.add_argument("--prompt_cache", type=str, default="prompt_embeddings")
        parser.add_argument("--sr_noise_step", type=int, default=399)
        parser.add_argument("--degradation_config", type=str, default="configs/degradation.yaml")
        parser.add_argument("--is_image_video_mix", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--image_step", type=int, default=0)
        parser.add_argument("--video_step", type=int, default=0)
        parser.add_argument("--use_optical_flow", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--is_learnable_fuse", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--image_ratio", type=float, default=0.0) # The ratio of image and video in the training set

        # Flow Match parameters
        parser.add_argument("--noise_step", type=int, default=700)
        parser.add_argument("--shift_t", type=float, default=1.0)

        # GAN parameters
        parser.add_argument("--diffusion_gan_max_timestep", type=int, default=1000)
        parser.add_argument("--gen_cls_loss_weight", type=float, default=5e-3)

        # Perceptual Loss parameters
        parser.add_argument("--use_perceptual_loss", type=lambda x: x.lower() == 'true', default=False)
        parser.add_argument("--ea_dists_weight", type=float, default=0.0)
        parser.add_argument("--dists_weight", type=float, default=0.0)
        parser.add_argument("--ea_lpips_weight", type=float, default=0.0)
        parser.add_argument("--lpips_weight", type=float, default=0.0)
        parser.add_argument("--lpips_extra_weight", type=float, default=0.0, help="Pixel stage: weight of an LPIPS term added on top of the active perceptual loss (DISTS).")
        parser.add_argument("--mse_weight", type=float, default=1.0, help="Pixel stage: weight of the pixel MSE term.")
        parser.add_argument("--frame_diff_weight", type=float, default=0.0)

        args = parser.parse_args()

        # Convert video_resolution_buckets string to list of tuples
        frames, height, width = args.train_resolution.split("x")
        args.train_resolution = (int(frames), int(height), int(width))

        return cls(**vars(args))
