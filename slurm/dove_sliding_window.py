#!/usr/bin/env python3
"""Streaming, causal sliding-window DOVE inference.

Each call contains up to ``--condition-frames`` preceding frames followed by
up to ``--predict-frames`` new source frames.  Only the new-frame outputs are
written, so adjacent calls never duplicate frames in the final video.

``--condition-source lowres`` reuses prior source frames as context.
``--condition-source generated`` reuses the previously generated high-
resolution frames as context.  Those frames are kept at DOVE's upscaled input
resolution; only the newly decoded low-resolution frames are interpolated.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import logging
import shutil
import subprocess
import time
import sys
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import av
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline
from safetensors.torch import load_file
from transformers import set_seed

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference_script import (  # noqa: E402
    get_valid_tile_region,
    make_spatial_tiles,
    prepare_rotary_positional_embeddings,
    process_video,
)
from finetune.models.dove.kv_cache import KVCache  # noqa: E402
from finetune.models.dove.frame_stream import FrameKVCache  # noqa: E402
from finetune.models.dove.streaming_vae import StreamingVAE  # noqa: E402
from finetune.models.dove.history_cross_attn import HISTORY_FILE, build_history_cross_attn_from_checkpoint  # noqa: E402
from finetune.models.dove.ctx_kv import CtxKVRecorder, CtxKVState  # noqa: E402
from finetune.models.dove.warp_input import warped_context, widen_patch_embed  # noqa: E402
from finetune.models.dove.mem_compress import build_mem_compress, memory_frames  # noqa: E402
from finetune.models.dove.sft_utils import SFT_FILE, load_sft  # noqa: E402
from finetune.models.dove.temporal_patch import PATCH_IO_FILE, convert_to_patch_size_t_1, load_patch_io  # noqa: E402
from finetune.models.dove.lr_latent_proj import load_lr_latent_proj  # noqa: E402
from finetune.models.dove.rgbd import add_depth_input_channel  # noqa: E402
from finetune.models.dove.depth_residual import DepthResidualEncoder, load_depth_residual  # noqa: E402
from finetune.models.dove.depth_cross_attn import (  # noqa: E402
    DepthCrossAttnConditioner,
    install_depth_cross_attn_processors,
    latent_token_grid,
    load_depth_cross_attn,
)
from finetune.models.dove.motion_cross_attn import (  # noqa: E402
    build_motion_cross_attn,
    load_motion_cross_attn,
)


_last_tick = [time.time()]
LOGGER = logging.getLogger("dove_sliding_window")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Causal sliding-window DOVE inference.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--depth-dir", default=None, help="Directory of aligned <video-stem>.npy depth arrays [F,1,H,W].")
    parser.add_argument("--depth-scale", type=float, default=0.05)
    parser.add_argument("--drop-depth-cond", action="store_true", help="Ablation: skip the depth cross-attn branch at inference (frame-stream only).")
    parser.add_argument("--drop-motion-cond", action="store_true", help="Ablation: skip the motion cross-attn branch at inference (frame-stream only).")
    parser.add_argument(
        "--depth-mode",
        choices=("rgbd", "residual", "cross_attn"),
        default="rgbd",
        help="rgbd: 4th VAE channel. residual: latent residual. cross_attn: DiT depth K/V.",
    )
    parser.add_argument(
        "--depth-residual-path",
        default=None,
        help="Path to depth_residual.pt (or checkpoint dir containing it). Required for --depth-mode residual.",
    )
    parser.add_argument("--depth-residual-hidden", type=int, default=32)
    parser.add_argument(
        "--depth-cross-attn-path",
        default=None,
        help="Path to depth_cross_attn.pt (or checkpoint dir). Required for --depth-mode cross_attn.",
    )
    parser.add_argument("--depth-cross-tokens", type=int, default=32)
    parser.add_argument("--depth-cross-hidden", type=int, default=32)
    parser.add_argument(
        "--depth-cross-window",
        type=int,
        default=0,
        help="Spatial radius for depth attention. 0 uses every patch token. 1 uses a 3x3 neighborhood plus a clip token.",
    )
    parser.add_argument(
        "--depth-cross-subpatch",
        type=int,
        default=1,
        help="Depth cells per video patch edge. 4 attends to a 4x4 block inside each patch.",
    )
    parser.add_argument(
        "--depth-cross-raw",
        action="store_true",
        help="Project each depth cell from its raw pixels, with no convolution or pooling.",
    )
    parser.add_argument(
        "--causal-attention", action="store_true",
        help="Model was trained with frame-causal attention. Windows are 8k+1 frames, only the last --predict-frames are emitted.",
    )
    parser.add_argument("--motion-dir", default=None, help="Directory of low-resolution <video-stem>.npy velocity arrays [F,2,H,W].")
    parser.add_argument("--motion-scale", type=float, default=0.05)
    parser.add_argument(
        "--motion-cross-attn-path",
        default=None,
        help="Path to motion_cross_attn.pt (or checkpoint dir). Required with --motion-dir.",
    )
    parser.add_argument("--motion-cross-scale-init", type=float, default=1.0)
    parser.add_argument(
        "--motion-at-hr", action="store_true",
        help="Keep 480p velocity instead of center-sampling it down to the low-resolution grid.",
    )
    parser.add_argument(
        "--lora-path",
        default=None,
        help="Optional LoRA checkpoint directory containing pytorch_lora_weights.safetensors.",
    )
    parser.add_argument(
        "--condition-frames", type=int, default=8,
        help="Maximum number of preceding frames supplied as temporal context.",
    )
    parser.add_argument(
        "--predict-frames", type=int, default=1,
        help="Number of new source frames to process and stitch per window.",
    )
    parser.add_argument(
        "--condition-source", choices=["lowres", "generated"], default="lowres",
        help="Use prior source frames, or prior generated high-resolution frames, as context.",
    )
    parser.add_argument("--fps", type=float, default=0.0)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--upscale-mode", default="bilinear")
    parser.add_argument(
        "--cond-scale", type=int, default=1,
        help="Depth/motion arrays are supplied at (low-res x cond-scale). Default 1 = low-res grid. Use upscale/8 "
             "when --upscale exceeds the model's trained sr_scale (e.g. x16 with an x8 model: --cond-scale 2).",
    )
    parser.add_argument(
        "--model-sr-scale", type=int, default=0,
        help="sr_scale used to build the motion cross-attn (0 = --upscale). Set to the trained value (8) for x16 zero-shot.",
    )
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-step", type=int, default=0)
    parser.add_argument("--sr-noise-step", type=int, default=399)
    parser.add_argument(
        "--student-config", default=None,
        help="student_config.json of a distilled student (finetune/models/dove/distill_student.py). Replaces the "
             "transformer + depth/motion conditioners with the pruned student; weights come from --lora-path "
             "(transformer_sft.pt, patch_io.pt, depth/motion_cross_attn.pt). Use with --frame-stream for K/V-cache streaming.",
    )
    parser.add_argument("--tile-height", type=int, default=0)
    parser.add_argument("--tile-width", type=int, default=0)
    parser.add_argument("--overlap-height", type=int, default=32)
    parser.add_argument("--overlap-width", type=int, default=32)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--disable-vae-tiling", action="store_true")
    parser.add_argument(
        "--kv-cache", action="store_true",
        help="Frame-by-frame streaming with a transformer K/V cache and streaming VAE (needs --causal-attention). "
             "Use with --predict-frames 1; --condition-frames is ignored.",
    )
    parser.add_argument(
        "--frame-stream", action="store_true",
        help="True frame-by-frame streaming of the frame-causal per-frame model with a per-layer K/V cache "
             "(needs --causal-attention --per-frame-latents, --predict-frames 1). --condition-frames = frames cached.",
    )
    parser.add_argument("--stream-reset-every", type=int, default=0,
                        help="With --frame-stream: empty the K/V cache every N frames (0 = never). A diagnostic for drift over long streams.")
    parser.add_argument("--stream-tile", type=int, default=8, help="Query tile size of the --frame-stream window kernel (divides the token grid).")
    parser.add_argument(
        "--stream-radius", type=int, default=-1,
        help="With --frame-stream: attend to a same-position (2r+1)^2 window of every cached frame; -1 = dense.",
    )
    parser.add_argument(
        "--cache-tokens", type=int, default=2,
        help="Finished temporal tokens (8 frames each) kept as context by --kv-cache; 0 keeps all.",
    )
    parser.add_argument(
        "--per-frame-latents", action="store_true",
        help="Encode each frame to its own latent (cached across windows) and decode only the new frame(s), "
             "matching Stage 2 training. Skips re-encoding/decoding the context.",
    )
    parser.add_argument(
        "--max-frames", type=int, default=0,
        help="Process only the first N frames of each video (0 = all). For quick checks.",
    )
    parser.add_argument(
        "--lr-latent-proj", default=None,
        help="Path to lr_latent_proj.pt (finetune/train_lr_latent_proj.py). With --per-frame-latents, replaces the "
             "bilinear upscale + VAE encode of each new frame by a light LR->latent projection (posterior mean).",
    )
    parser.add_argument(
        "--lr-latent-noise", default=None,
        help="Tensor file with the per-channel posterior std (scaled latents, [16]). With --lr-latent-proj, adds "
             "N(0, std^2) noise to the projected latent, standing in for the VAE's posterior .sample().",
    )
    parser.add_argument(
        "--mask-history", action="store_true",
        help="Ablation for history cross-attention checkpoints: give the model an empty history (null slot only).",
    )
    parser.add_argument(
        "--ctx-kv-frames", type=int, default=0,
        help="Checkpoints trained with --ctx_kv_frames N: the DiT sees one frame and also reads the detached per-layer "
             "K/V of the previous N frames (each run alone, cached per frame). Needs --per-frame-latents and "
             "--condition-frames 0.",
    )
    parser.add_argument(
        "--ctx-kv-chain", action="store_true",
        help="With --ctx-kv-frames, for checkpoints trained with --ctx_kv_chain true: each frame's cached K/V come from "
             "its own generation pass (one DiT pass per frame, no separate record pass).",
    )
    parser.add_argument(
        "--ctx-kv-pool", type=int, default=1,
        help="With --ctx-kv-frames: average-pool the cached history K/V P x P over the token grid (P=1 off).",
    )
    parser.add_argument(
        "--warp-frames", type=int, default=0,
        help="Checkpoints trained with --warp_frames N: the DiT sees one frame; the previous N frames' latents, warped "
             "into the current frame with the motion buffer, are extra input channels. Needs --per-frame-latents, "
             "--condition-frames 0 and a motion buffer.",
    )
    parser.add_argument(
        "--mask-warp", action="store_true",
        help="With --warp-frames: zero the warped channels (the model runs as a plain ctx0 model).",
    )
    parser.add_argument(
        "--mem-compress-frames", type=int, default=0,
        help="Checkpoints trained with --mem_compress_frames N: the previous N frames are compressed into one memory frame; the "
             "DiT reads [memory, current]. Needs --per-frame-latents, --condition-frames 0 and a motion buffer.",
    )
    parser.add_argument(
        "--mem-compress-use", type=int, default=0,
        help="With --mem-compress-frames: how many past frames the compressor sees (0 = all; 1 = only frame t-1, the masked ablation).",
    )
    parser.add_argument(
        "--mask-ctx-kv", action="store_true",
        help="Ablation for --ctx-kv-frames: generate every frame with no history K/V.",
    )
    parser.add_argument(
        "--vae-tile-size", type=int, nargs=2, default=None, metavar=("H", "W"),
        help="VAE tile size in output pixels (diffusers default 480 720). Larger is faster but uses more memory.",
    )
    parser.add_argument("--no-cudnn-benchmark", action="store_true")
    parser.add_argument(
        "--tae-decoder", default=None,
        help="Use the CogVideoX tiny VAE (taecvx) fine-tuned by finetune/train_tae_decoder.py as the frame decoder of --frame-stream "
             "(path to its state dict; 'stock' = the off-the-shelf taecvx.pth). Needs --tae-dir.",
    )
    parser.add_argument("--tae-dir", default=None, help="Directory with taehv.py and taecvx.pth (github.com/madebyollin/taehv).")
    parser.add_argument(
        "--compile-vae", action="store_true",
        help="torch.compile the VAE encoder and decoder (fuses GroupNorm/elementwise ops; ~1/3 faster per-frame "
             "encode+decode). The first windows pay a one-time compile of about 2 minutes.",
    )
    parser.add_argument(
        "--compile-transformer", action="store_true",
        help="torch.compile the elementwise glue of the DiT blocks (q/k LayerNorm + RoPE, block norm1/norm2). "
             "One compile per input shape (ctx/resolution), shared by all 42 layers.",
    )
    parser.add_argument(
        "--empty-cache-above-gb", type=float, default=40.0,
        help="Release cached CUDA blocks after a window once reserved memory exceeds this. Without it the "
             "allocator fragments up to the whole GPU and WSL2 starts paging (100x slowdown).",
    )
    parser.add_argument("--save-format", choices=["yuv420p", "yuv444p"], default="yuv420p")
    parser.add_argument("--crf", type=int, default=10)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--keep-audio", action="store_true")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-suffix", default="_dove_sliding")
    parser.add_argument(
        "--preserve-extension",
        action="store_true",
        help="Write using the source file extension instead of forcing .mp4.",
    )
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--prompt-embedding",
        default=("pretrained_models/prompt_embeddings/"
                 "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors"),
    )
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def get_source_fps(stream: av.video.stream.VideoStream) -> float:
    rate = stream.average_rate or stream.guessed_rate or stream.base_rate
    if rate is None:
        raise ValueError("Could not determine source FPS. Pass --fps explicitly.")
    return float(rate)


def iter_rgb_frames(container: av.container.InputContainer, stream: av.video.stream.VideoStream) -> Iterator[np.ndarray]:
    for frame in container.decode(stream):
        yield frame.to_rgb().to_ndarray()


def interpolate(frames: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
    kwargs: dict[str, object] = {"size": size, "mode": mode}
    if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
        kwargs["align_corners"] = False
    return F.interpolate(frames, **kwargs)


def prepare_window(
    lowres_frames: list[np.ndarray],
    generated_condition: list[torch.Tensor] | None,
    depth_frames: list[np.ndarray] | None,
    args: argparse.Namespace,
    motion_frames: list[np.ndarray] | None = None,
    align_temporal: bool = True,
    video_tail: int | None = None,
    lr_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, int, int]:
    """Return DOVE input and temporal/spatial output padding to remove.

    ``align_temporal=False`` skips the 8k+1 repeat-padding. ``video_tail=N`` builds the RGB
    video for only the last N source frames (depth/motion still cover the whole window).
    ``lr_only`` leaves the RGB video at the (padded) low-res size, for the LR->latent projection.
    """
    if not lowres_frames:
        raise ValueError("A window must contain at least one new source frame.")
    source = torch.from_numpy(np.stack(lowres_frames)).permute(0, 3, 1, 2).float()
    height, width = source.shape[-2:]
    pad_h, pad_w = (16 - height % 16) % 16, (16 - width % 16) % 16
    if pad_h or pad_w:
        source = F.pad(source, (0, pad_w, 0, pad_h), mode="replicate")
    target_size = (source.shape[-2] * args.upscale, source.shape[-1] * args.upscale)
    source = source[-video_tail:] if video_tail else source
    if not lr_only:
        source = interpolate(source, target_size, args.upscale_mode)

    if generated_condition:
        # Generated history is already high resolution. Resize only to handle
        # source padding or an unusual prior output shape; never apply --upscale again.
        # Stored generated frames are [0,1], while decoded source frames are
        # still [0,255] at this point.
        condition = torch.stack(generated_condition).float().mul(255.0)
        if condition.shape[-2:] != target_size:
            condition = interpolate(condition, target_size, args.upscale_mode)
        frames = torch.cat([condition, source], dim=0)
    else:
        frames = source

    real_frames = len(lowres_frames) + (len(generated_condition) if generated_condition else 0)
    temporal_pad = (8 - (real_frames - 1) % 8) % 8 if align_temporal else 0
    if temporal_pad:
        frames = torch.cat([frames, frames[-1:].repeat(temporal_pad, 1, 1, 1)], dim=0)
    video = frames.div(255.0).mul(2.0).sub(1.0).unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()
    depth = None
    if depth_frames is not None:
        if len(depth_frames) != real_frames:
            raise ValueError(f"Depth/window frame mismatch: {len(depth_frames)} != {real_frames}")
        depth = torch.from_numpy(np.stack(depth_frames)).float()
        depth_hw = tuple(depth.shape[-2:])
        lowres_hw = (height * args.cond_scale, width * args.cond_scale)
        hr_hw = (height * args.upscale, width * args.upscale)
        if depth_hw == hr_hw:
            if pad_h or pad_w:
                depth = F.pad(depth, (0, pad_w * args.upscale, 0, pad_h * args.upscale), mode="replicate")
        elif depth_hw == lowres_hw:
            if pad_h or pad_w:
                depth = F.pad(depth, (0, pad_w * args.cond_scale, 0, pad_h * args.cond_scale), mode="replicate")
            depth = interpolate(depth, target_size, args.upscale_mode)
        else:
            raise ValueError(
                f"Depth frame {depth_hw} matches neither the low-res window {lowres_hw} nor the high-res window {hr_hw}"
            )
        if temporal_pad:
            depth = torch.cat([depth, depth[-1:].repeat(temporal_pad, 1, 1, 1)], dim=0)
        depth = depth.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous().div(args.depth_scale).clamp(0, 1)
    motion = None
    if motion_frames is not None:
        if len(motion_frames) != real_frames:
            raise ValueError(f"Motion/window frame mismatch: {len(motion_frames)} != {real_frames}")
        motion = torch.from_numpy(np.stack(motion_frames)).float()
        motion_hw = tuple(motion.shape[-2:])
        lowres_hw = (height * args.cond_scale, width * args.cond_scale)
        hr_hw = (height * args.upscale, width * args.upscale)
        if motion_hw == hr_hw and args.motion_at_hr:
            if pad_h or pad_w:
                motion = F.pad(motion, (0, pad_w * args.upscale, 0, pad_h * args.upscale), mode="replicate")
        else:
            if motion_hw == hr_hw:
                step = args.upscale // args.cond_scale
                motion = motion[:, :, step // 2::step, step // 2::step]
                motion_hw = tuple(motion.shape[-2:])
            if motion_hw != lowres_hw:
                raise ValueError(
                    f"Motion frame {motion_hw} must be the low-res window {lowres_hw} "
                    f"or the high-res window {hr_hw}"
                )
            if pad_h or pad_w:
                motion = F.pad(motion, (0, pad_w * args.cond_scale, 0, pad_h * args.cond_scale), mode="replicate")
        if temporal_pad:
            motion = torch.cat([motion, motion[-1:].repeat(temporal_pad, 1, 1, 1)], dim=0)
        motion = motion.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous().div(args.motion_scale).clamp(-1, 1)
    return video, depth, motion, temporal_pad, pad_h * args.upscale, pad_w * args.upscale


@torch.inference_mode()
def run_window(
    pipe: CogVideoXPipeline, lowres_frames: list[np.ndarray], generated_condition: list[torch.Tensor] | None,
    depth_frames: list[np.ndarray] | None, args: argparse.Namespace, empty_prompt_embedding: torch.Tensor | None,
    depth_residual: torch.nn.Module | None = None,
    depth_cross_attn: torch.nn.Module | None = None,
    motion_frames: list[np.ndarray] | None = None,
    motion_cross_attn: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Generate the full window, returning [real_window_frames,C,H,W] on CPU."""
    video, depth, motion, temporal_pad, pad_h, pad_w = prepare_window(
        lowres_frames, generated_condition, depth_frames, args, motion_frames
    )
    _, _, total_frames, total_height, total_width = video.shape
    tile_size = (args.tile_height, args.tile_width)
    overlap_hw = (0, 0) if tile_size == (0, 0) else (args.overlap_height, args.overlap_width)
    output = torch.empty_like(video)
    for hs, he, ws, we in make_spatial_tiles(total_height, total_width, tile_size, overlap_hw):
        tile = video[:, :, :, hs:he, ws:we]
        depth_tile = depth[:, :, :, hs:he, ws:we] if depth is not None else None
        motion_tile = None
        if motion is not None:
            if args.motion_at_hr:
                motion_tile = motion[:, :, :, hs:he, ws:we]
            else:
                scale = args.upscale // args.cond_scale
                if hs % scale or he % scale or ws % scale or we % scale:
                    raise ValueError(
                        f"Motion tiles must align to the x{scale} grid, got {(hs, he, ws, we)}"
                    )
                motion_tile = motion[:, :, :, hs // scale:he // scale, ws // scale:we // scale]
        generated = process_video(
            pipe=pipe, video=tile, depth=depth_tile, prompt="", noise_step=args.noise_step,
            sr_noise_step=args.sr_noise_step, empty_prompt_embedding=empty_prompt_embedding,
            depth_residual=depth_residual, depth_cross_attn=depth_cross_attn, depth_mode=args.depth_mode,
            motion=motion_tile, motion_cross_attn=motion_cross_attn, causal=args.causal_attention,
        )
        valid = get_valid_tile_region(0, total_frames, hs, he, ws, we, video_shape=video.shape,
                                      overlap_t=0, overlap_h=overlap_hw[0], overlap_w=overlap_hw[1])
        output[:, :, :, valid["out_h_start"]:valid["out_h_end"], valid["out_w_start"]:valid["out_w_end"]] = generated[:, :, :, valid["valid_h_start"]:valid["valid_h_end"], valid["valid_w_start"]:valid["valid_w_end"]]
        del tile, depth_tile, generated
    if temporal_pad:
        output = output[:, :, :-temporal_pad]
    if pad_h:
        output = output[:, :, :, :-pad_h]
    if pad_w:
        output = output[:, :, :, :, :-pad_w]
    result = output[0].permute(1, 0, 2, 3).float().cpu().contiguous()
    del video, output
    return result


@torch.inference_mode()
def run_window_per_frame(
    pipe: CogVideoXPipeline, lowres_frames: list[np.ndarray], depth_frames: list[np.ndarray] | None,
    args: argparse.Namespace, empty_prompt_embedding: torch.Tensor | None, latent_history: list[torch.Tensor],
    depth_cross_attn: torch.nn.Module | None = None, motion_frames: list[np.ndarray] | None = None,
    motion_cross_attn: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One latent per frame, as Stage 2 trains. Context latents come from ``latent_history``.

    ``lowres_frames`` is context + new frames; only the new frames are VAE-encoded and decoded.
    Returns the new frames ``[new,C,H,W]`` on CPU and their latents, for the caller to cache.
    """
    new_count = len(lowres_frames) - len(latent_history)
    proj = None
    if args.lr_latent_proj:
        if getattr(args, "_lr_latent_proj_module", None) is None:
            args._lr_latent_proj_module = load_lr_latent_proj(args.lr_latent_proj, pipe.vae.device)
        proj = args._lr_latent_proj_module
    video, depth, motion, _, pad_h, pad_w = prepare_window(
        lowres_frames, None, depth_frames, args, motion_frames, align_temporal=False, video_tail=new_count,
        lr_only=proj is not None,
    )
    vae = pipe.vae
    new_latents = []
    for index in range(new_count):
        if proj is not None:
            frame = video[:, :, index].to(vae.device, dtype=torch.float32)  # [1,3,h,w] in [-1,1]
            # the projection predicts the posterior mean, already scaled; shape [1,16,1,h,w] like vae.encode
            z = proj(frame)
            if args.lr_latent_noise:
                if getattr(args, "_lr_latent_noise_std", None) is None:
                    args._lr_latent_noise_std = torch.load(args.lr_latent_noise).float().to(z.device).view(1, -1, 1, 1)
                z = z + torch.randn_like(z) * args._lr_latent_noise_std
            new_latents.append(z.unsqueeze(2).to(vae.dtype))
            continue
        frame = video[:, :, index:index + 1].to(vae.device, dtype=vae.dtype)
        new_latents.append(vae.encode(frame).latent_dist.sample() * vae.config.scaling_factor)
    generated = process_video(
        pipe=pipe, video=None, depth=depth, prompt="", noise_step=args.noise_step,
        sr_noise_step=args.sr_noise_step, empty_prompt_embedding=empty_prompt_embedding,
        depth_cross_attn=depth_cross_attn, depth_mode=args.depth_mode,
        motion=motion, motion_cross_attn=motion_cross_attn,
        latent=torch.cat([*latent_history, *new_latents], dim=2), decode_last=new_count,
        causal=args.causal_attention,
    )
    if pad_h:
        generated = generated[:, :, :, :-pad_h]
    if pad_w:
        generated = generated[:, :, :, :, :-pad_w]
    return generated[0].permute(1, 0, 2, 3).float().cpu().contiguous(), new_latents


@torch.inference_mode()
def run_window_history(
    pipe: CogVideoXPipeline, new_frames: list[np.ndarray], new_depth: list[np.ndarray] | None,
    args: argparse.Namespace, empty_prompt_embedding: torch.Tensor | None, history: list[torch.Tensor],
    depth_cross_attn: torch.nn.Module | None = None, new_motion: list[np.ndarray] | None = None,
    motion_cross_attn: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Generate each new frame from its own latent; the cached LR latents of earlier frames are the history.

    Returns the frames ``[new,C,H,W]`` on CPU and their LR latents, for the caller to cache.
    """
    vae = pipe.vae
    proj = None
    if args.lr_latent_proj:
        if getattr(args, "_lr_latent_proj_module", None) is None:
            args._lr_latent_proj_module = load_lr_latent_proj(args.lr_latent_proj, vae.device)
        proj = args._lr_latent_proj_module
    outputs, new_latents = [], []
    for index, frame in enumerate(new_frames):
        video, depth, motion, _, pad_h, pad_w = prepare_window(
            [frame], None, [new_depth[index]] if new_depth is not None else None, args,
            [new_motion[index]] if new_motion is not None else None, align_temporal=False,
            video_tail=1, lr_only=proj is not None,
        )
        if proj is not None:
            latent = proj(video[:, :, 0].to(vae.device, dtype=torch.float32)).unsqueeze(2).to(vae.dtype)
        else:
            latent = vae.encode(video.to(vae.device, dtype=vae.dtype)).latent_dist.sample() * vae.config.scaling_factor
        generated = process_video(
            pipe=pipe, video=None, depth=depth, prompt="", noise_step=args.noise_step,
            sr_noise_step=args.sr_noise_step, empty_prompt_embedding=empty_prompt_embedding,
            depth_cross_attn=depth_cross_attn, depth_mode=args.depth_mode,
            motion=motion, motion_cross_attn=motion_cross_attn,
            latent=latent, decode_last=1, history_latents=[*history, *new_latents],
        )
        if pad_h:
            generated = generated[:, :, :, :-pad_h]
        if pad_w:
            generated = generated[:, :, :, :, :-pad_w]
        outputs.append(generated[0].permute(1, 0, 2, 3).float().cpu().contiguous())
        new_latents.append(latent)
    return torch.cat(outputs), new_latents


@torch.inference_mode()
def run_window_warp(
    pipe: CogVideoXPipeline, new_frames: list[np.ndarray], new_depth: list[np.ndarray] | None,
    args: argparse.Namespace, empty_prompt_embedding: torch.Tensor | None, warp_history: deque,
    depth_cross_attn: torch.nn.Module | None = None, new_motion: list[np.ndarray] | None = None,
    motion_cross_attn: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Generate each new frame from its own latent plus the previous ``--warp-frames`` latents warped into it with the
    motion buffer (extra input channels). ``warp_history`` keeps ``(latent, raw motion)`` of the last frames.
    Returns the frames ``[new,C,H,W]`` on CPU."""
    if new_motion is None:
        raise ValueError("--warp-frames needs the motion buffer (--motion-dir).")
    vae = pipe.vae
    proj = None
    if args.lr_latent_proj:
        if getattr(args, "_lr_latent_proj_module", None) is None:
            args._lr_latent_proj_module = load_lr_latent_proj(args.lr_latent_proj, vae.device)
        proj = args._lr_latent_proj_module
    k = args.warp_frames
    outputs = []
    for index, frame in enumerate(new_frames):
        video, depth, motion, _, pad_h, pad_w = prepare_window(
            [frame], None, [new_depth[index]] if new_depth is not None else None, args,
            [new_motion[index]], align_temporal=False, video_tail=1, lr_only=proj is not None,
        )
        if proj is not None:
            latent = proj(video[:, :, 0].to(vae.device, dtype=torch.float32)).unsqueeze(2).to(vae.dtype)
        else:
            latent = vae.encode(video[:, :, :1].to(vae.device, dtype=vae.dtype)).latent_dist.sample() * vae.config.scaling_factor
        raw = (motion[:, :, 0] * args.motion_scale).to(latent.device, torch.float32)  # [1,2,H,W], fraction of the frame
        past = list(warp_history)[-k:]
        lat_win = [p[0] for p in past]
        mot_win = [p[1] for p in past]
        while len(lat_win) < k:  # start of the video: repeat the oldest frame, no motion
            lat_win.insert(0, lat_win[0] if lat_win else latent[:, :, 0])
            mot_win.insert(0, torch.zeros_like(raw))
        lat_win.append(latent[:, :, 0])
        mot_win.append(raw)
        extra = warped_context(torch.cat(lat_win), torch.cat(mot_win), k, tuple(frame.shape[:2]))  # [1,k*C,H,W]
        if args.mask_warp:
            extra = torch.zeros_like(extra)
        generated = process_video(
            pipe=pipe, video=None, depth=depth, prompt="", noise_step=args.noise_step,
            sr_noise_step=args.sr_noise_step, empty_prompt_embedding=empty_prompt_embedding,
            depth_cross_attn=depth_cross_attn, depth_mode=args.depth_mode,
            motion=motion, motion_cross_attn=motion_cross_attn, latent=latent,
            decode_last=1, extra_latent=extra.unsqueeze(2),
        )
        warp_history.append((latent[:, :, 0], raw))
        if pad_h:
            generated = generated[:, :, :, :-pad_h]
        if pad_w:
            generated = generated[:, :, :, :, :-pad_w]
        outputs.append(generated[0].permute(1, 0, 2, 3).float().cpu().contiguous())
    return torch.cat(outputs)


@torch.inference_mode()
def run_window_memcomp(
    pipe: CogVideoXPipeline, new_frames: list[np.ndarray], new_depth: list[np.ndarray] | None,
    args: argparse.Namespace, empty_prompt_embedding: torch.Tensor | None, mem_history: deque,
    depth_cross_attn: torch.nn.Module | None = None, new_motion: list[np.ndarray] | None = None,
    motion_cross_attn: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Each new frame: compress the previous ``--mem-compress-frames`` frames' latents into one memory frame and generate the frame
    from the 2-frame window ``[memory, current]``. ``mem_history`` keeps ``(latent, raw motion, depth, motion)`` of the last
    frames. Returns the frames ``[new,C,H,W]`` on CPU."""
    if new_motion is None:
        raise ValueError("--mem-compress-frames needs the motion buffer (--motion-dir).")
    vae = pipe.vae
    proj = None
    if args.lr_latent_proj:
        if getattr(args, "_lr_latent_proj_module", None) is None:
            args._lr_latent_proj_module = load_lr_latent_proj(args.lr_latent_proj, vae.device)
        proj = args._lr_latent_proj_module
    compressor = pipe.transformer.mem_compress
    n = args.mem_compress_frames
    use = args.mem_compress_use or None
    outputs = []
    for index, frame in enumerate(new_frames):
        video, depth, motion, _, pad_h, pad_w = prepare_window(
            [frame], None, [new_depth[index]] if new_depth is not None else None, args,
            [new_motion[index]], align_temporal=False, video_tail=1, lr_only=proj is not None,
        )
        if proj is not None:
            latent = proj(video[:, :, 0].to(vae.device, dtype=torch.float32)).unsqueeze(2).to(vae.dtype)
        else:
            latent = vae.encode(video[:, :, :1].to(vae.device, dtype=vae.dtype)).latent_dist.sample() * vae.config.scaling_factor
        raw = (motion[:, :, 0] * args.motion_scale).to(latent.device, torch.float32)  # [1,2,H,W], fraction of the frame
        past = list(mem_history)[-n:]
        lat_win = [p[0] for p in past]
        mot_win = [p[1] for p in past]
        while len(lat_win) < n:  # start of the video: repeat the oldest frame, no motion
            lat_win.insert(0, lat_win[0] if lat_win else latent[:, :, 0])
            mot_win.insert(0, torch.zeros_like(raw))
        lat_win.append(latent[:, :, 0])
        mot_win.append(raw)
        memory, _ = memory_frames(compressor, torch.cat(lat_win), torch.cat(mot_win), tuple(frame.shape[:2]), use)  # [1,C,H,W]
        window = torch.stack([memory.to(latent.dtype), latent[:, :, 0]], dim=2)  # [1,C,2,H,W]
        prev_depth, prev_motion = (past[-1][2], past[-1][3]) if past else (depth, motion)
        depth2 = torch.cat([prev_depth, depth], dim=2) if depth is not None else None
        motion2 = torch.cat([prev_motion, motion], dim=2)
        generated = process_video(
            pipe=pipe, video=None, depth=depth2, prompt="", noise_step=args.noise_step,
            sr_noise_step=args.sr_noise_step, empty_prompt_embedding=empty_prompt_embedding,
            depth_cross_attn=depth_cross_attn, depth_mode=args.depth_mode,
            motion=motion2, motion_cross_attn=motion_cross_attn, latent=window, decode_last=1,
        )
        mem_history.append((latent[:, :, 0], raw, depth, motion))
        if pad_h:
            generated = generated[:, :, :, :-pad_h]
        if pad_w:
            generated = generated[:, :, :, :, :-pad_w]
        outputs.append(generated[0].permute(1, 0, 2, 3).float().cpu().contiguous())
    return torch.cat(outputs)


@torch.inference_mode()
def run_window_ctx_kv(
    pipe: CogVideoXPipeline, new_frames: list[np.ndarray], new_depth: list[np.ndarray] | None,
    args: argparse.Namespace, empty_prompt_embedding: torch.Tensor | None, kv_history: deque,
    depth_cross_attn: torch.nn.Module | None = None, new_motion: list[np.ndarray] | None = None,
    motion_cross_attn: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Generate each new frame from its own latent while its self-attention also reads the cached K/V of the
    previous ``--ctx-kv-frames`` frames. A frame is run alone once (record pass, no decode) and its K/V are kept in
    ``kv_history`` for the next frames; they do not depend on who reads them. Returns the frames ``[new,C,H,W]`` on CPU."""
    vae = pipe.vae
    proj = None
    if args.lr_latent_proj:
        if getattr(args, "_lr_latent_proj_module", None) is None:
            args._lr_latent_proj_module = load_lr_latent_proj(args.lr_latent_proj, vae.device)
        proj = args._lr_latent_proj_module
    outputs = []
    for index, frame in enumerate(new_frames):
        video, depth, motion, _, pad_h, pad_w = prepare_window(
            [frame], None, [new_depth[index]] if new_depth is not None else None, args,
            [new_motion[index]] if new_motion is not None else None, align_temporal=False, video_tail=1,
            lr_only=proj is not None,
        )
        if proj is not None:
            latent = proj(video[:, :, 0].to(vae.device, dtype=torch.float32)).unsqueeze(2).to(vae.dtype)
        else:
            latent = vae.encode(video[:, :, :1].to(vae.device, dtype=vae.dtype)).latent_dist.sample() * vae.config.scaling_factor
        common = dict(
            pipe=pipe, video=None, depth=depth, prompt="", noise_step=args.noise_step,
            sr_noise_step=args.sr_noise_step, empty_prompt_embedding=empty_prompt_embedding,
            depth_cross_attn=depth_cross_attn, depth_mode=args.depth_mode,
            motion=motion, motion_cross_attn=motion_cross_attn, latent=latent,
        )
        state = None
        if kv_history and not args.mask_ctx_kv:
            past = list(kv_history)
            state = CtxKVState(
                {layer: [r.keys[layer] for r in past] for layer in past[0].keys},
                {layer: [r.values[layer] for r in past] for layer in past[0].values},
                torch.arange(len(past), device=latent.device)[None], None, None, pool=args.ctx_kv_pool,
            )
        recorder = CtxKVRecorder()
        if args.ctx_kv_chain:
            generated = process_video(**common, decode_last=1, ctx_kv=state, ctx_record=None if args.mask_ctx_kv else recorder)
            if not args.mask_ctx_kv:
                kv_history.append(recorder)
        else:
            generated = process_video(**common, decode_last=1, ctx_kv=state)
            if not args.mask_ctx_kv:
                process_video(**common, ctx_record=recorder)
                kv_history.append(recorder)
        if pad_h:
            generated = generated[:, :, :, :-pad_h]
        if pad_w:
            generated = generated[:, :, :, :, :-pad_w]
        outputs.append(generated[0].permute(1, 0, 2, 3).float().cpu().contiguous())
    return torch.cat(outputs)


class StreamingRunner:
    """Frame-by-frame causal inference with a transformer K/V cache and streaming VAE state.

    The stock VAE encodes a clip in chunks of 8 frames after a first chunk of 9, so the
    stream is cut the same way: the first block is frames 0-8 (temporal tokens 0 and 1),
    every later block is one token of 8 frames. Finished blocks are cached: per-layer K/V
    and the VAE conv state are committed once and reused. Each new frame recomputes only
    the block it belongs to, with the missing frames repeating the newest one (as the
    non-streaming path pads windows), and emits that newest frame.
    """

    def __init__(self, pipe, args, empty_prompt_embedding, depth_cross_attn=None, motion_cross_attn=None):
        cfg = pipe.transformer.config
        if not cfg.use_rotary_positional_embeddings or cfg.patch_size_t != 2:
            raise ValueError("Streaming expects rotary embeddings and patch_size_t=2.")
        for name, module in (("depth", depth_cross_attn), ("motion", motion_cross_attn)):
            if module is not None and module.window_radius <= 0 and module.subpatch <= 1:
                raise ValueError(
                    f"--kv-cache needs the {name} conditioner to be local in time "
                    "(--depth-cross-window > 0 or --depth-cross-subpatch > 1)."
                )
        if empty_prompt_embedding is None:
            raise ValueError("--kv-cache needs the pre-computed empty prompt embedding.")
        self.pipe, self.args, self.cfg = pipe, args, cfg
        self.depth_cross_attn, self.motion_cross_attn = depth_cross_attn, motion_cross_attn
        prompt = empty_prompt_embedding.to(pipe.vae.device, dtype=pipe.vae.dtype)
        self.prompt = prompt if prompt.ndim == 3 else prompt.unsqueeze(0)
        self.svae = StreamingVAE(pipe.vae)
        self.cache = KVCache(cfg.num_layers, args.cache_tokens)
        self.tokens_done = 0
        self.pending: list[tuple] = []
        self._rope = None
        self._rope_capacity = 0

    def _rotary_for(self, start: int, count: int, latent_h: int, latent_w: int):
        if start + count > self._rope_capacity:
            self._rope_capacity = 64 * ((start + count) // 64 + 1)
            self._rope = prepare_rotary_positional_embeddings(
                height=latent_h * 8, width=latent_w * 8, num_frames=2 * self._rope_capacity,
                transformer_config=self.cfg, vae_scale_factor_spatial=8, device=self.pipe.vae.device,
            )
        per_token = self._rope[0].shape[0] // self._rope_capacity
        window = slice(start * per_token, (start + count) * per_token)
        return self._rope[0][window], self._rope[1][window]

    def _condition_kwargs(self, depth, motion, latent, first: bool) -> dict:
        """Depth/motion tokens for the current block.

        Later blocks are encoded as a 9-frame clip (a copy of the first frame in front) so
        the encoders' ``8k+1`` pooling applies; the second token of that pair is the block.
        """
        cfg, kwargs = self.cfg, {}
        grid_latent = latent if first else torch.cat([latent, latent], dim=2)
        for module, tensor, key in ((self.depth_cross_attn, depth, "depth"), (self.motion_cross_attn, motion, "motion")):
            if module is None or tensor is None:
                continue
            packed = module.attention_kwargs(
                tensor.to(device=latent.device), grid_latent, cfg.patch_size, cfg.patch_size_t, dtype=latent.dtype
            )
            if not first:
                tokens = packed[f"{key}_hidden_states"]
                packed[f"{key}_hidden_states"] = tokens[:, tokens.shape[1] // 2:]
                _, grid_h, grid_w = packed[f"{key}_token_grid"]
                packed[f"{key}_token_grid"] = (1, grid_h, grid_w)
            kwargs.update(packed)
        return kwargs

    @torch.inference_mode()
    def push(self, frame: np.ndarray, depth: np.ndarray | None = None, motion: np.ndarray | None = None) -> torch.Tensor:
        """Feed one source frame, return its super-resolved frame ``[3,H,W]`` in [0,1] on CPU."""
        args, pipe = self.args, self.pipe
        self.pending.append((frame, depth, motion))
        first = self.tokens_done == 0
        need = 9 if first else 8
        real = len(self.pending)
        complete = real == need
        chunk = self.pending + [self.pending[-1]] * (need - real)
        if not first:
            chunk = [chunk[0]] + chunk  # 9-frame clip for the conditioners
        frames = [c[0] for c in chunk]
        depths = [c[1] for c in chunk] if chunk[0][1] is not None else None
        motions = [c[2] for c in chunk] if chunk[0][2] is not None else None
        video, depth_t, motion_t, _, pad_h, pad_w = prepare_window(
            frames, None, depths, args, motions, align_temporal=False, video_tail=None if first else 8
        )
        vae = pipe.vae
        video = video.to(vae.device, dtype=vae.dtype)
        latent = self.svae.encode_latent(video, commit=complete)  # [B,C,3|2,h,w]
        if first:
            latent = torch.cat([latent[:, :, :1], latent], dim=2)  # patch_size_t padding: copy the first latent
        new_tokens = latent.shape[2] // 2
        kwargs = self._condition_kwargs(depth_t, motion_t, latent, first)
        self.cache.commit, self.cache.new_tokens = complete, new_tokens
        self.cache.token_len = (latent.shape[-2] // self.cfg.patch_size) * (latent.shape[-1] // self.cfg.patch_size)
        kwargs["kv_cache"] = self.cache

        hidden = latent.permute(0, 2, 1, 3, 4)  # [B,2*tokens,C,h,w]
        timesteps = torch.full((hidden.shape[0],), args.sr_noise_step, dtype=torch.long, device=hidden.device)
        rotary = self._rotary_for(self.tokens_done, new_tokens, hidden.shape[-2], hidden.shape[-1])
        predicted = pipe.transformer(
            hidden_states=hidden, encoder_hidden_states=self.prompt.to(hidden.dtype), timestep=timesteps,
            image_rotary_emb=rotary, attention_kwargs=kwargs, return_dict=False,
        )[0]
        x0 = pipe.scheduler.get_velocity(predicted, hidden, timesteps)
        if first:
            x0 = x0[:, 1:]
        decoded = self.svae.decode(x0.permute(0, 2, 1, 3, 4) / vae.config.scaling_factor, commit=complete)
        out = decoded[:, :, real - 1]
        out = (out * 0.5 + 0.5).clamp(0.0, 1.0)
        if pad_h:
            out = out[:, :, :-pad_h]
        if pad_w:
            out = out[:, :, :, :-pad_w]
        if complete:
            self.tokens_done += new_tokens
            self.pending = []
        return out[0].float().cpu().contiguous()


class FrameStreamRunner:
    """One DiT forward per new frame for the frame-causal per-frame model, with a per-layer K/V cache.

    See ``finetune/models/dove/frame_stream.py``. ``push`` has the same interface as ``StreamingRunner.push``.
    """

    def __init__(self, pipe, args, empty_prompt_embedding, depth_cross_attn=None, motion_cross_attn=None):
        cfg = pipe.transformer.config
        if cfg.patch_size_t != 1:
            raise ValueError("--frame-stream needs the per-frame model (patch_size_t=1).")
        if not args.causal_attention or not args.per_frame_latents:
            raise ValueError("--frame-stream needs --causal-attention and --per-frame-latents.")
        if empty_prompt_embedding is None:
            raise ValueError("--frame-stream needs the pre-computed empty prompt embedding.")
        self.pipe, self.args, self.cfg = pipe, args, cfg
        self.depth_cross_attn, self.motion_cross_attn = depth_cross_attn, motion_cross_attn
        prompt = empty_prompt_embedding.to(pipe.vae.device, dtype=pipe.vae.dtype)
        self.prompt = prompt if prompt.ndim == 3 else prompt.unsqueeze(0)
        self.cache = None
        self.proj = None
        self.frames_seen = 0
        self.tae = None
        self._prev_feat_inputs = None  # (depth, gray) of the previous frame for the derived motion-branch features
        if args.tae_decoder:
            from finetune.models.dove.tae_decoder import TAEFrameDecoder

            if not args.tae_dir:
                raise ValueError("--tae-decoder needs --tae-dir.")
            self.tae = TAEFrameDecoder(
                args.tae_dir, None if args.tae_decoder == "stock" else args.tae_decoder, pipe.vae.device, compile=args.compile_vae,
            )

    def _ensure_cache(self, latent: torch.Tensor) -> None:
        if self.cache is not None:
            return
        cfg, args = self.cfg, self.args
        h, w = latent.shape[-2:]
        rope = prepare_rotary_positional_embeddings(
            height=h * 8, width=w * 8, num_frames=args.condition_frames + 1, transformer_config=cfg,
            vae_scale_factor_spatial=8, device=latent.device,
        )
        self.cache = FrameKVCache(
            cfg.num_layers, args.condition_frames, cfg.num_attention_heads, (h // cfg.patch_size, w // cfg.patch_size),
            cfg.attention_head_dim, self.prompt.shape[1], latent.device, latent.dtype, rope,
            None if args.stream_radius < 0 else args.stream_radius, tile=args.stream_tile,
        )

    @torch.inference_mode()
    def _derived_motion(self, depth, motion, gray):
        """Motion branch input with the derived features (buffer_features.py) appended: ``[1,2+NUM_FEATURES,1,H,W]``."""
        from finetune.models.dove.buffer_features import residuals

        dev = motion.device
        d = None if depth is None else depth.to(dev, torch.float32)
        g = None if gray is None else gray.to(dev, torch.float32)
        m = motion[:, :, 0].to(dev, torch.float32)
        pd, pg = self._prev_feat_inputs if self._prev_feat_inputs is not None else (None, None)
        feats = residuals(d if pd is not None else None, pd, g, pg, m, float(self.args.motion_scale))
        self._prev_feat_inputs = (d, g)
        return torch.cat([m, feats], 1)[:, :, None]

    @torch.inference_mode()
    def step_latent(self, latent: torch.Tensor, depth: torch.Tensor | None, motion: torch.Tensor | None, gray: torch.Tensor | None = None,
                    depth_lr: torch.Tensor | None = None) -> torch.Tensor:
        """One forward for a new frame latent ``[1,C,1,h,w]``; returns the denoised latent ``[1,1,C,h,w]``."""
        pipe, cfg, args = self.pipe, self.cfg, self.args
        self._ensure_cache(latent)
        kwargs: dict = {}
        if motion is not None and self.motion_cross_attn is not None and getattr(self.motion_cross_attn.encoder, "in_channels", 2) > 2:
            if gray is None:
                raise ValueError("this motion branch uses derived features: pass the LR frame (gray) to step_latent")
            motion = self._derived_motion(depth_lr, motion, gray)
        if args.drop_depth_cond:
            depth = None
        if args.drop_motion_cond:
            motion = None
        if depth is not None and self.depth_cross_attn is not None:
            kwargs.update(self.depth_cross_attn.attention_kwargs(
                depth.to(device=latent.device), latent, cfg.patch_size, cfg.patch_size_t, dtype=latent.dtype))
        if motion is not None and self.motion_cross_attn is not None:
            kwargs.update(self.motion_cross_attn.attention_kwargs(
                motion.to(device=latent.device), latent, cfg.patch_size, cfg.patch_size_t, dtype=latent.dtype))
        kwargs["frame_cache"] = self.cache
        self.cache.begin_step()
        hidden = latent.permute(0, 2, 1, 3, 4)
        timesteps = torch.full((1,), args.sr_noise_step, dtype=torch.long, device=hidden.device)
        predicted = pipe.transformer(
            hidden_states=hidden, encoder_hidden_states=self.prompt.to(hidden.dtype), timestep=timesteps,
            image_rotary_emb=self.cache.rope_for_new(), attention_kwargs=kwargs, return_dict=False,
        )[0]
        x0 = pipe.scheduler.get_velocity(predicted, hidden, timesteps)
        self.cache.advance()
        return x0

    @torch.inference_mode()
    def push(self, frame: np.ndarray, depth: np.ndarray | None = None, motion: np.ndarray | None = None) -> torch.Tensor:
        """Feed one source frame, return its super-resolved frame ``[3,H,W]`` in [0,1] on CPU."""
        args, pipe = self.args, self.pipe
        vae = pipe.vae
        if args.lr_latent_proj and self.proj is None:
            self.proj = load_lr_latent_proj(args.lr_latent_proj, vae.device)
        if args.stream_reset_every and self.cache is not None and self.frames_seen % args.stream_reset_every == 0:
            self.cache.reset()
            self._prev_feat_inputs = None
        self.frames_seen += 1
        video, depth_t, motion_t, _, pad_h, pad_w = prepare_window(
            [frame], None, [depth] if depth is not None else None, args,
            [motion] if motion is not None else None, align_temporal=False, video_tail=1, lr_only=self.proj is not None,
        )
        gray = video[:, :, 0].float().mean(1, keepdim=True) if self.proj is not None else None  # LR frame in [-1,1] on the padded grid
        depth_lr = None  # normalized depth on the padded LR grid (what the training features use), before the HR interpolation
        if depth is not None and motion_t is not None:
            d = torch.from_numpy(np.asarray(depth)).float()[None]  # [1,1,h,w]
            if d.shape[-2:] != motion_t.shape[-2:]:
                step = args.upscale
                d = d[..., step // 2::step, step // 2::step] if d.shape[-1] > motion_t.shape[-1] else d
                d = F.pad(d, (0, motion_t.shape[-1] - d.shape[-1], 0, motion_t.shape[-2] - d.shape[-2]), mode="replicate")
            depth_lr = (d / args.depth_scale).clamp(0, 1)
        if self.proj is not None:
            latent = self.proj(video[:, :, 0].to(vae.device, dtype=torch.float32)).unsqueeze(2).to(vae.dtype)
        else:
            latent = vae.encode(video[:, :, 0:1].to(vae.device, dtype=vae.dtype)).latent_dist.sample() * vae.config.scaling_factor
        x0 = self.step_latent(latent, depth_t, motion_t, gray, depth_lr)
        if self.tae is not None:
            out = self.tae(x0, vae.config.scaling_factor)  # [1,3,1,H,W] in [0,1]
        else:
            out = (pipe.decode_latents(x0) * 0.5 + 0.5).clamp(0.0, 1.0)  # [1,3,1,H,W]
        if pad_h:
            out = out[:, :, :, :-pad_h]
        if pad_w:
            out = out[:, :, :, :, :-pad_w]
        return out[0, :, 0].float().cpu().contiguous()


def _install_conditioners(pipe, depth_cross_attn, motion_cross_attn, causal: bool = False) -> None:
    history = getattr(pipe, "history_cross_attn", None)
    if depth_cross_attn is None and motion_cross_attn is None and history is None and not causal:
        return
    install_depth_cross_attn_processors(
        pipe.transformer, depth_cross_attn, motion_cross_attn, causal=causal, history_conditioner=history
    )


def load_pipeline(args: argparse.Namespace):
    if args.student_config:  # the 5B teacher DiT is never needed: only its config, to size the student
        from diffusers import CogVideoXTransformer3DModel

        teacher_config = dict(CogVideoXTransformer3DModel.load_config(args.model_path, subfolder="transformer"))
        # The student is text-free and prompts come from the cached embedding, so skip the 9.5 GB T5 encoder too.
        pipe = CogVideoXPipeline.from_pretrained(
            args.model_path, transformer=None, text_encoder=None, tokenizer=None, torch_dtype=resolve_dtype(args.dtype))
    else:
        _emb = Path(args.prompt_embedding)
        if not _emb.is_absolute():
            _emb = REPO_ROOT / _emb
        extra = {"text_encoder": None, "tokenizer": None} if _emb.exists() else {}  # cached embedding: skip T5 (9.5 GB host RAM)
        pipe = CogVideoXPipeline.from_pretrained(args.model_path, torch_dtype=resolve_dtype(args.dtype), **extra)
    patch_io = Path(args.lora_path) / PATCH_IO_FILE if args.lora_path else None
    student_mode = bool(args.student_config)
    student_depth = student_motion = None
    if student_mode:
        from finetune.models.dove.distill_student import StudentConfig, student_skeleton

        scfg = StudentConfig.from_file(args.student_config)
        student, student_depth, student_motion = student_skeleton(teacher_config, scfg)
        pipe.transformer = student.to(resolve_dtype(args.dtype))
        load_patch_io(pipe.transformer, patch_io)
        if student_depth is not None:
            load_depth_cross_attn(student_depth, Path(args.lora_path) / "depth_cross_attn.pt")
        load_motion_cross_attn(student_motion, Path(args.lora_path) / "motion_cross_attn.pt")
        LOGGER.info("Distilled student: %d layers, %d heads, from %s", scfg.layers, scfg.heads, args.lora_path)
    elif patch_io is not None and patch_io.is_file():
        convert_to_patch_size_t_1(pipe.transformer)
        if args.warp_frames > 0:
            widen_patch_embed(pipe.transformer, args.warp_frames * pipe.transformer.config.in_channels)
        if args.mem_compress_frames > 0:
            build_mem_compress(pipe.transformer, args.mem_compress_frames)
        load_patch_io(pipe.transformer, patch_io)
        LOGGER.info("One token per latent frame (patch_size_t=1); loaded %s", patch_io)
    history_path = Path(args.lora_path) / HISTORY_FILE if args.lora_path else None
    pipe.history_cross_attn = None
    if history_path is not None and history_path.is_file():
        pipe.history_cross_attn = build_history_cross_attn_from_checkpoint(history_path)
        LOGGER.info("History cross-attention: %d past frames, from %s", pipe.history_cross_attn.history_frames, history_path)
    depth_residual = None
    depth_cross_attn = None
    motion_cross_attn = None
    if student_mode:
        depth_cross_attn, motion_cross_attn = student_depth, student_motion
    if args.depth_dir and not student_mode:
        if args.depth_mode == "rgbd":
            add_depth_input_channel(pipe.vae)
        elif args.depth_mode == "residual":
            residual_path = Path(args.depth_residual_path) if args.depth_residual_path else None
            if residual_path is not None and residual_path.is_dir():
                residual_path = residual_path / "depth_residual.pt"
            if residual_path is None or not residual_path.is_file():
                raise FileNotFoundError(
                    "--depth-mode residual requires --depth-residual-path pointing to depth_residual.pt"
                )
            latent_channels = getattr(pipe.transformer.config, "in_channels", 16)
            depth_residual = DepthResidualEncoder(
                latent_channels=latent_channels,
                hidden_channels=args.depth_residual_hidden,
                fuse_init=0.0,
            )
            load_depth_residual(depth_residual, residual_path)
            LOGGER.info("Loaded depth residual from %s", residual_path)
        elif args.depth_mode == "cross_attn":
            cross_path = Path(args.depth_cross_attn_path) if args.depth_cross_attn_path else None
            if cross_path is not None and cross_path.is_dir():
                cross_path = cross_path / "depth_cross_attn.pt"
            if cross_path is None or not cross_path.is_file():
                raise FileNotFoundError(
                    "--depth-mode cross_attn requires --depth-cross-attn-path pointing to depth_cross_attn.pt"
                )
            cfg = pipe.transformer.config
            inner_dim = cfg.num_attention_heads * cfg.attention_head_dim
            depth_cross_attn = DepthCrossAttnConditioner(
                inner_dim=inner_dim,
                num_layers=cfg.num_layers,
                num_tokens=args.depth_cross_tokens,
                hidden_channels=args.depth_cross_hidden,
                scale_init=0.0,
                window_radius=args.depth_cross_window,
                subpatch=args.depth_cross_subpatch,
                raw_pixels=args.depth_cross_raw,
                causal=args.causal_attention,
            )
            load_depth_cross_attn(depth_cross_attn, cross_path)
            LOGGER.info("Loaded depth cross-attn from %s", cross_path)
    if args.motion_dir and not student_mode:
        motion_path = Path(args.motion_cross_attn_path) if args.motion_cross_attn_path else None
        if motion_path is not None and motion_path.is_dir():
            motion_path = motion_path / "motion_cross_attn.pt"
        if motion_path is None or not motion_path.is_file():
            raise FileNotFoundError(
                "--motion-dir requires --motion-cross-attn-path pointing to motion_cross_attn.pt"
            )
        if args.depth_mode in {"rgbd", "residual"} and args.depth_dir:
            raise ValueError("Motion cross-attn cannot be combined with RGBD or residual depth.")
        motion_cross_attn = build_motion_cross_attn(
            pipe.transformer,
            subpatch=args.depth_cross_subpatch,
            scale_init=args.motion_cross_scale_init,
            window_radius=args.depth_cross_window,
            hidden_channels=args.depth_cross_hidden,
            sr_scale=args.model_sr_scale or args.upscale,
            motion_at_hr=args.motion_at_hr,
            causal=args.causal_attention,
        )
        load_motion_cross_attn(motion_cross_attn, motion_path)
        LOGGER.info("Loaded motion cross-attn from %s", motion_path)
    _install_conditioners(pipe, depth_cross_attn, motion_cross_attn, args.causal_attention)
    if args.lora_path and (Path(args.lora_path) / SFT_FILE).is_file():
        load_sft(pipe.transformer, args.lora_path)
        LOGGER.info("Loaded full fine-tuned transformer from %s", Path(args.lora_path) / SFT_FILE)
    elif args.lora_path:
        LOGGER.info("Loading LoRA weights from %s", args.lora_path)
        pipe.load_lora_weights(
            args.lora_path,
            weight_name="pytorch_lora_weights.safetensors",
            adapter_name="sliding_window",
        )
        pipe.fuse_lora(components=["transformer"], lora_scale=1.0)
        # Re-install after fuse so processors still point at the conditioners.
        _install_conditioners(pipe, depth_cross_attn, motion_cross_attn, args.causal_attention)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    if args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to("cuda")
    if depth_residual is not None:
        depth_residual = depth_residual.to(device="cuda", dtype=resolve_dtype(args.dtype)).eval()
    if depth_cross_attn is not None:
        depth_cross_attn = depth_cross_attn.to(device="cuda", dtype=resolve_dtype(args.dtype)).eval()
    if motion_cross_attn is not None:
        motion_cross_attn = motion_cross_attn.to(device="cuda", dtype=resolve_dtype(args.dtype)).eval()
    if pipe.history_cross_attn is not None:
        pipe.history_cross_attn = pipe.history_cross_attn.to(device="cuda", dtype=resolve_dtype(args.dtype)).eval()
    _install_conditioners(pipe, depth_cross_attn, motion_cross_attn, args.causal_attention)
    if not args.disable_vae_tiling:
        pipe.vae.enable_slicing()
        tile_h, tile_w = args.vae_tile_size or (None, None)
        pipe.vae.enable_tiling(tile_sample_min_height=tile_h, tile_sample_min_width=tile_w)
    if args.compile_vae:
        # Edge tiles have their own shapes, so allow a few more specializations than the default of 8.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        pipe.vae.encoder = torch.compile(pipe.vae.encoder, dynamic=False)
        pipe.vae.decoder = torch.compile(pipe.vae.decoder, dynamic=False)
    if args.compile_transformer:
        from finetune.models.dove import compiled_glue

        compiled_glue.enable()
        LOGGER.info("Compiling DiT glue: %d block norms wrapped", compiled_glue.compile_block_norms(pipe.transformer))
    torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    embedding_path = Path(args.prompt_embedding)
    if not embedding_path.is_absolute():
        embedding_path = REPO_ROOT / embedding_path
    if embedding_path.exists():
        LOGGER.info("Loaded empty-prompt embedding from %s", embedding_path)
        return pipe, load_file(str(embedding_path))["prompt_embedding"], depth_residual, depth_cross_attn, motion_cross_attn
    if student_mode:
        raise FileNotFoundError(f"Student mode needs the cached empty-prompt embedding (no text encoder is loaded): {embedding_path}")
    LOGGER.warning("Prompt embedding not found at %s; using text encoder.", embedding_path)
    return pipe, None, depth_residual, depth_cross_attn, motion_cross_attn


def create_output_stream(container: av.container.OutputContainer, fps: float, width: int, height: int, args: argparse.Namespace) -> av.video.stream.VideoStream:
    stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(100000))
    stream.width, stream.height, stream.pix_fmt = width, height, args.save_format
    stream.options = {"crf": str(args.crf), "preset": args.preset}
    return stream


def write_frames(container: av.container.OutputContainer, stream: av.video.stream.VideoStream, frames: torch.Tensor) -> None:
    for frame_tensor in frames:
        rgb = frame_tensor.mul(255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
        for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            container.mux(packet)


def remux_original_audio(silent_video: Path, source_video: Path, final_output: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("--keep-audio requires ffmpeg.")
    subprocess.run([ffmpeg, "-y", "-i", str(silent_video), "-i", str(source_video), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(final_output)], check=True)


def process_one_video(
    args: argparse.Namespace,
    pipe: CogVideoXPipeline,
    embedding: torch.Tensor | None,
    source_path: Path,
    final_path: Path,
    depth_residual: torch.nn.Module | None = None,
    depth_cross_attn: torch.nn.Module | None = None,
    motion_cross_attn: torch.nn.Module | None = None,
) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    silent_path = final_path.with_name(f"{final_path.stem}.silent{final_path.suffix}") if args.keep_audio else final_path
    set_seed(args.seed)
    input_container = av.open(str(source_path))
    depth_array = None
    if args.depth_dir:
        depth_path = Path(args.depth_dir) / f"{source_path.stem}.npy"
        if not depth_path.is_file():
            raise FileNotFoundError(f"Depth array not found for {source_path.name}: {depth_path}")
        depth_array = np.load(depth_path, mmap_mode="r")
        if depth_array.ndim != 4 or depth_array.shape[1] != 1:
            raise ValueError(f"Expected depth [F,1,H,W], got {depth_array.shape}: {depth_path}")
    motion_array = None
    if args.motion_dir:
        motion_file = Path(args.motion_dir) / f"{source_path.stem}.npy"
        if not motion_file.is_file():
            raise FileNotFoundError(f"Motion array not found for {source_path.name}: {motion_file}")
        motion_array = np.load(motion_file, mmap_mode="r")
        if motion_array.ndim != 4 or motion_array.shape[1] != 2:
            raise ValueError(f"Expected motion [F,2,H,W], got {motion_array.shape}: {motion_file}")
    output_container: av.container.OutputContainer | None = None
    try:
        input_stream = next(stream for stream in input_container.streams if stream.type == "video")
        fps = args.fps if args.fps > 0 else get_source_fps(input_stream)
        LOGGER.info("%s: condition=%d, predict=%d, source=%s", source_path.name, args.condition_frames, args.predict_frames, args.condition_source)
        output_container = av.open(str(silent_path), mode="w")
        iterator = iter_rgb_frames(input_container, input_stream)
        if args.max_frames:
            iterator = itertools.islice(iterator, args.max_frames)
        lowres_history: deque[np.ndarray] = deque(maxlen=args.condition_frames)
        depth_history: deque[np.ndarray] = deque(maxlen=args.condition_frames)
        motion_history: deque[np.ndarray] = deque(maxlen=args.condition_frames)
        generated_history: deque[torch.Tensor] = deque(maxlen=args.condition_frames)
        history_module = getattr(pipe, "history_cross_attn", None)
        latent_history: deque[torch.Tensor] = deque(
            maxlen=history_module.history_frames if history_module is not None else args.condition_frames
        )
        kv_history: deque = deque(maxlen=max(args.ctx_kv_frames, 1))
        warp_history: deque = deque(maxlen=max(args.warp_frames, 1))
        mem_history: deque = deque(maxlen=max(args.mem_compress_frames, 1))
        total_written = window_index = 0
        runner = (
            StreamingRunner(pipe, args, embedding, depth_cross_attn, motion_cross_attn) if args.kv_cache
            else FrameStreamRunner(pipe, args, embedding, depth_cross_attn, motion_cross_attn) if args.frame_stream
            else None
        )
        output_stream: av.video.stream.VideoStream | None = None
        while True:
            new_frames: list[np.ndarray] = []
            # Causal windows must hold 8k+1 frames: frame 0 is the lone first temporal
            # token, so the very first window reads one extra frame.
            wanted = args.predict_frames + (1 if args.causal_attention and not args.kv_cache and not args.frame_stream and total_written == 0 else 0)
            for _ in range(wanted):
                try:
                    new_frames.append(next(iterator))
                except StopIteration:
                    break
            if not new_frames:
                break
            start_frame = total_written
            if depth_array is not None:
                end_frame = start_frame + len(new_frames)
                if end_frame > depth_array.shape[0]:
                    raise ValueError(f"Depth has {depth_array.shape[0]} frames but {source_path.name} needs at least {end_frame}")
                new_depth = [np.asarray(depth_array[index], dtype=np.float32) for index in range(start_frame, end_frame)]
            else:
                new_depth = None
            if motion_array is not None:
                end_frame = start_frame + len(new_frames)
                if end_frame > motion_array.shape[0]:
                    raise ValueError(
                        f"Motion has {motion_array.shape[0]} frames but {source_path.name} needs at least {end_frame}"
                    )
                new_motion = [np.asarray(motion_array[index], dtype=np.float32) for index in range(start_frame, end_frame)]
            else:
                new_motion = None
            if runner is not None:
                generated = torch.stack([
                    runner.push(
                        new_frames[i],
                        new_depth[i] if new_depth is not None else None,
                        new_motion[i] if new_motion is not None else None,
                    )
                    for i in range(len(new_frames))
                ])
                condition_count = 0
            elif args.mem_compress_frames > 0:
                generated = run_window_memcomp(
                    pipe, new_frames, new_depth, args, embedding, mem_history, depth_cross_attn, new_motion,
                    motion_cross_attn,
                )
                condition_count = 0
            elif args.warp_frames > 0:
                generated = run_window_warp(
                    pipe, new_frames, new_depth, args, embedding, warp_history, depth_cross_attn, new_motion,
                    motion_cross_attn,
                )
                condition_count = 0
            elif args.ctx_kv_frames > 0:
                generated = run_window_ctx_kv(
                    pipe, new_frames, new_depth, args, embedding, kv_history, depth_cross_attn, new_motion,
                    motion_cross_attn,
                )
                condition_count = 0
            elif history_module is not None:
                generated, new_latents = run_window_history(
                    pipe, new_frames, new_depth, args, embedding, [] if args.mask_history else list(latent_history),
                    depth_cross_attn, new_motion, motion_cross_attn,
                )
                latent_history.extend(new_latents)
                condition_count = 0
            elif args.per_frame_latents:
                generated, new_latents = run_window_per_frame(
                    pipe, list(lowres_history) + new_frames,
                    list(depth_history) + new_depth if new_depth is not None else None, args, embedding,
                    list(latent_history), depth_cross_attn,
                    list(motion_history) + new_motion if new_motion is not None else None, motion_cross_attn,
                )
                latent_history.extend(new_latents)
                condition_count = 0
            elif args.condition_source == "generated":
                condition = list(generated_history)
                window_depth = list(depth_history) + new_depth if new_depth is not None else None
                window_motion = list(motion_history) + new_motion if new_motion is not None else None
                generated = run_window(
                    pipe, new_frames, condition, window_depth, args, embedding, depth_residual, depth_cross_attn,
                    window_motion, motion_cross_attn,
                )
                condition_count = len(condition)
            else:
                condition_count = len(lowres_history)
                generated = run_window(
                    pipe, list(lowres_history) + new_frames, None,
                    list(depth_history) + new_depth if new_depth is not None else None, args, embedding,
                    depth_residual, depth_cross_attn,
                    list(motion_history) + new_motion if new_motion is not None else None,
                    motion_cross_attn,
                )
            stitched = generated[condition_count:condition_count + len(new_frames)]
            if stitched.shape[0] != len(new_frames):
                raise RuntimeError("DOVE window output did not contain every new frame.")
            if output_stream is None:
                output_stream = create_output_stream(output_container, fps, stitched.shape[-1], stitched.shape[-2], args)
            write_frames(output_container, output_stream, stitched)
            lowres_history.extend(new_frames)
            if new_depth is not None:
                depth_history.extend(new_depth)
            if new_motion is not None:
                motion_history.extend(new_motion)
            generated_history.extend(frame.clone() for frame in stitched)
            total_written += len(stitched)
            window_index += 1
            if args.log_every and (window_index == 1 or window_index % args.log_every == 0):
                LOGGER.info(
                    "%s: window %d wrote %d frame(s); total=%d; %.1fs since last window, peak mem %.1f GB, reserved %.1f GB",
                    source_path.name, window_index, len(stitched), total_written,
                    time.time() - _last_tick[0], torch.cuda.max_memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30,
                )
                _last_tick[0] = time.time()
            del generated, stitched
            if torch.cuda.is_available() and torch.cuda.memory_reserved() > args.empty_cache_above_gb * 2**30:
                torch.cuda.empty_cache()
        if output_stream is None:
            raise ValueError(f"No decodable frames found in {source_path}")
        for packet in output_stream.encode():
            output_container.mux(packet)
    finally:
        input_container.close()
        if output_container is not None:
            output_container.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.keep_audio:
        try:
            remux_original_audio(silent_path, source_path, final_path)
        finally:
            silent_path.unlink(missing_ok=True)


def collect_jobs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    paths = input_dir.rglob("*") if args.recursive else input_dir.glob("*")
    jobs = []
    for path in sorted(paths):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        extension = path.suffix if args.preserve_extension else ".mp4"
        output_name = f"{path.stem}{args.output_suffix}{extension}"
        jobs.append((path, output_dir / path.relative_to(input_dir).with_name(output_name)))
    return jobs


def validate_args(args: argparse.Namespace) -> None:
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model_path}")
    if args.lora_path and not (Path(args.lora_path) / "pytorch_lora_weights.safetensors").is_file() \
            and not (Path(args.lora_path) / SFT_FILE).is_file():
        raise FileNotFoundError(
            "LoRA weights not found: "
            f"{Path(args.lora_path) / 'pytorch_lora_weights.safetensors'}"
        )
    if args.depth_dir and not Path(args.depth_dir).is_dir():
        raise FileNotFoundError(f"Depth directory not found: {args.depth_dir}")
    if args.motion_dir and not Path(args.motion_dir).is_dir():
        raise FileNotFoundError(f"Motion directory not found: {args.motion_dir}")
    if args.motion_scale <= 0:
        raise ValueError("--motion-scale must be > 0.")
    if args.depth_scale <= 0:
        raise ValueError("--depth-scale must be > 0.")
    if args.depth_mode == "residual":
        if not args.depth_dir:
            raise ValueError("--depth-mode residual requires --depth-dir.")
        residual_path = Path(args.depth_residual_path) if args.depth_residual_path else None
        if residual_path is not None and residual_path.is_dir():
            residual_path = residual_path / "depth_residual.pt"
        if residual_path is None or not residual_path.is_file():
            raise FileNotFoundError("--depth-mode residual requires a valid --depth-residual-path.")
    if args.depth_mode == "cross_attn":
        if not args.depth_dir:
            raise ValueError("--depth-mode cross_attn requires --depth-dir.")
        cross_path = Path(args.depth_cross_attn_path) if args.depth_cross_attn_path else None
        if cross_path is not None and cross_path.is_dir():
            cross_path = cross_path / "depth_cross_attn.pt"
        if cross_path is None or not cross_path.is_file():
            raise FileNotFoundError("--depth-mode cross_attn requires a valid --depth-cross-attn-path.")
    if args.condition_frames < 0 or args.predict_frames <= 0:
        raise ValueError("--condition-frames must be >= 0 and --predict-frames must be > 0.")
    if args.lora_path and (Path(args.lora_path) / HISTORY_FILE).is_file():
        if not args.per_frame_latents or args.condition_frames != 0:
            raise ValueError(
                "A checkpoint with history_cross_attn.pt needs --per-frame-latents and --condition-frames 0: "
                "the past frames come from the history branch, not from extra DiT tokens."
            )
    if args.ctx_kv_frames > 0 and (not args.per_frame_latents or args.condition_frames != 0 or args.kv_cache):
        raise ValueError("--ctx-kv-frames needs --per-frame-latents, --condition-frames 0 and no --kv-cache.")
    if args.warp_frames > 0 and (not args.per_frame_latents or args.condition_frames != 0 or args.kv_cache or args.ctx_kv_frames > 0):
        raise ValueError("--warp-frames needs --per-frame-latents, --condition-frames 0, no --kv-cache and no --ctx-kv-frames.")
    if args.mem_compress_frames > 0 and (not args.per_frame_latents or args.condition_frames != 0 or args.kv_cache or args.ctx_kv_frames > 0 or args.warp_frames > 0):
        raise ValueError("--mem-compress-frames needs --per-frame-latents, --condition-frames 0, no --kv-cache, --ctx-kv-frames or --warp-frames.")
    if args.mask_warp and args.warp_frames <= 0:
        raise ValueError("--mask-warp needs --warp-frames.")
    if args.ctx_kv_chain and args.ctx_kv_frames <= 0:
        raise ValueError("--ctx-kv-chain needs --ctx-kv-frames.")
    if args.mask_ctx_kv and args.ctx_kv_frames <= 0:
        raise ValueError("--mask-ctx-kv needs --ctx-kv-frames.")
    if args.lr_latent_proj and not args.per_frame_latents:
        raise ValueError("--lr-latent-proj needs --per-frame-latents.")
    if args.lr_latent_noise and not args.lr_latent_proj:
        raise ValueError("--lr-latent-noise needs --lr-latent-proj.")
    if args.per_frame_latents:
        if args.condition_source != "lowres":
            raise ValueError("--per-frame-latents needs --condition-source lowres.")
        # --causal-attention with per-frame latents means frame-causal attention over one token per frame
        if args.tile_height or args.tile_width:
            raise ValueError("--per-frame-latents does not support spatial tiles (use VAE tiling).")
        if args.depth_dir and args.depth_mode != "cross_attn":
            raise ValueError("--per-frame-latents supports only --depth-mode cross_attn.")
    if args.frame_stream:
        if not (args.causal_attention and args.per_frame_latents) or args.predict_frames != 1 or args.kv_cache:
            raise ValueError("--frame-stream needs --causal-attention --per-frame-latents, --predict-frames 1 and no --kv-cache.")
        if args.condition_frames < 0:
            raise ValueError("--frame-stream needs --condition-frames >= 0 (frames kept in the cache; 0 = no context).")
    if args.kv_cache:
        if not args.causal_attention or args.condition_source != "lowres" or args.per_frame_latents:
            raise ValueError("--kv-cache needs --causal-attention and --condition-source lowres.")
        if args.tile_height or args.tile_width:
            raise ValueError("--kv-cache does not support spatial tiles of the transformer.")
        if args.depth_dir and args.depth_mode != "cross_attn":
            raise ValueError("--kv-cache supports only --depth-mode cross_attn.")
        if args.cache_tokens < 0:
            raise ValueError("--cache-tokens must be >= 0.")
    elif args.causal_attention and not args.per_frame_latents:
        if args.condition_frames % 8 != 1 or args.predict_frames % 8 != 0:
            raise ValueError(
                "--causal-attention needs --condition-frames = 8m+1 (e.g. 9, 17) and "
                "--predict-frames a multiple of 8, so every window is 8k+1 frames."
            )
        if args.condition_source != "lowres":
            raise ValueError("--causal-attention only supports --condition-source lowres.")
    if args.upscale <= 0 or args.fps < 0 or args.log_every < 0:
        raise ValueError("--upscale must be > 0; --fps and --log-every must be >= 0.")
    if (args.tile_height < 0 or args.tile_width < 0 or (args.tile_height == 0) != (args.tile_width == 0)):
        raise ValueError("Tile dimensions must both be zero or both be positive.")
    if args.tile_height and (args.overlap_height < 0 or args.overlap_width < 0 or args.tile_height <= args.overlap_height or args.tile_width <= args.overlap_width):
        raise ValueError("Spatial tiles must be larger than nonnegative overlaps.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    validate_args(args)
    jobs = collect_jobs(args)
    if not jobs:
        raise ValueError(f"No supported videos found in {args.input_dir}")
    pipe, embedding, depth_residual, depth_cross_attn, motion_cross_attn = load_pipeline(args)
    failures: list[tuple[Path, str]] = []
    for index, (source_path, final_path) in enumerate(jobs, start=1):
        if args.skip_existing and final_path.exists():
            LOGGER.info("Skipping existing output: %s", final_path)
            continue
        LOGGER.info("Video %d/%d: %s", index, len(jobs), source_path)
        try:
            process_one_video(
                args, pipe, embedding, source_path, final_path, depth_residual, depth_cross_attn, motion_cross_attn
            )
        except Exception as error:
            LOGGER.exception("Failed processing %s", source_path)
            failures.append((source_path, str(error)))
    if failures:
        raise RuntimeError(f"{len(failures)} video(s) failed.")
    LOGGER.info("All videos completed successfully.")


if __name__ == "__main__":
    main()
