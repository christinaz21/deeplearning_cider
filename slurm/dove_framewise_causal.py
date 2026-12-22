#!/usr/bin/env python3
"""
Strictly causal, frame-by-frame DOVE inference.

Guarantee:
    While generating output frame t, this script has not decoded source frame t+1.
    Each DOVE call receives exactly one source frame: [B, C, 1, H, W].

This intentionally removes temporal context. It is useful when you need the
smallest possible temporal input and a hard no-future-frame guarantee.

Run this file from the DOVE repository, for example:

    python slurm/dove_framewise_causal.py \
        --input-dir /path/to/input_videos \
        --output-dir /path/to/output_videos \
        --model-path pretrained_models/DOVE \
        --upscale 4 \
        --keep-audio

The script imports process_video(), make_spatial_tiles(), and
get_valid_tile_region() from DOVE/inference_script.py.
"""

from __future__ import annotations

import argparse
import gc
import logging
import shutil
import subprocess
import sys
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


# Allow this file to live in DOVE/slurm/.
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference_script import (  # noqa: E402
    get_valid_tile_region,
    make_spatial_tiles,
    process_video,
)


LOGGER = logging.getLogger("dove_framewise_causal")

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strictly causal DOVE inference: process exactly one source frame "
            "per DOVE call and stream the generated frames into one video."
        )
    )

    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", required=True)

    parser.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help=(
            "Output FPS. 0 preserves the source video's reported FPS. "
            "This does not resample input frames."
        ),
    )

    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--upscale-mode", default="bilinear")
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-step", type=int, default=0)
    parser.add_argument("--sr-noise-step", type=int, default=399)

    # Optional spatial tiling. This does not change temporal causality.
    # tile-height/tile-width are dimensions AFTER --upscale.
    parser.add_argument(
        "--tile-height",
        type=int,
        default=0,
        help="Spatial DOVE tile height after upscaling; 0 disables tiling.",
    )
    parser.add_argument(
        "--tile-width",
        type=int,
        default=0,
        help="Spatial DOVE tile width after upscaling; 0 disables tiling.",
    )
    parser.add_argument("--overlap-height", type=int, default=32)
    parser.add_argument("--overlap-width", type=int, default=32)

    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--disable-vae-tiling", action="store_true")

    parser.add_argument(
        "--save-format",
        choices=["yuv420p", "yuv444p"],
        default="yuv420p",
    )
    parser.add_argument("--crf", type=int, default=10)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--keep-audio", action="store_true")

    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-suffix", default="_dove_causal")
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help="Log progress every N generated frames.",
    )

    parser.add_argument(
        "--prompt-embedding",
        default=(
            "pretrained_models/prompt_embeddings/"
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855.safetensors"
        ),
    )

    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def get_source_fps(stream: av.video.stream.VideoStream) -> float:
    rate = stream.average_rate or stream.guessed_rate or stream.base_rate
    if rate is None:
        raise ValueError(
            "Could not determine source FPS. Pass --fps explicitly."
        )
    return float(rate)


def iter_rgb_frames(
    container: av.container.InputContainer,
    stream: av.video.stream.VideoStream,
) -> Iterator[np.ndarray]:
    """Decode frames lazily, one at a time."""
    for frame in container.decode(stream):
        yield frame.to_rgb().to_ndarray()


def prepare_single_frame(
    rgb_frame: np.ndarray,
    upscale: int,
    upscale_mode: str,
) -> tuple[torch.Tensor, int, int]:
    """
    Convert exactly ONE RGB uint8 frame to DOVE input [1,C,1,H,W] in [-1,1].

    Spatial dimensions are padded on the bottom/right to multiples of 16,
    matching DOVE's official preprocessing. There is deliberately no temporal
    padding here because temporal length is exactly 1.

    Returns:
        video: [1, C, 1, H_upscaled_padded, W_upscaled_padded]
        pad_height_out: number of output rows to crop after generation
        pad_width_out: number of output columns to crop after generation
    """
    if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
        raise ValueError(
            f"Expected RGB frame [H,W,3], got {rgb_frame.shape}"
        )

    frame = torch.from_numpy(rgb_frame).permute(2, 0, 1).float()
    frame = frame.unsqueeze(0)  # [1, C, H, W]

    original_height = frame.shape[-2]
    original_width = frame.shape[-1]

    pad_height = (16 - original_height % 16) % 16
    pad_width = (16 - original_width % 16) % 16

    if pad_height or pad_width:
        frame = F.pad(
            frame,
            (0, pad_width, 0, pad_height),
            mode="replicate",
        )

    target_height = frame.shape[-2] * upscale
    target_width = frame.shape[-1] * upscale

    interpolation_args: dict[str, object] = {
        "size": (target_height, target_width),
        "mode": upscale_mode,
    }

    if upscale_mode in {
        "linear",
        "bilinear",
        "bicubic",
        "trilinear",
    }:
        interpolation_args["align_corners"] = False

    frame = F.interpolate(frame, **interpolation_args)
    frame = frame.div(255.0).mul(2.0).sub(1.0)

    # [1, C, H, W] -> [1, C, 1, H, W]
    video = frame.unsqueeze(2).contiguous()

    return (
        video,
        pad_height * upscale,
        pad_width * upscale,
    )


@torch.inference_mode()
def run_dove_single_frame(
    pipe: CogVideoXPipeline,
    rgb_frame: np.ndarray,
    args: argparse.Namespace,
    empty_prompt_embedding: torch.Tensor | None,
) -> torch.Tensor:
    """
    Run DOVE on exactly one source frame.

    Returns:
        CPU float tensor [C,H,W] in [0,1].

    Causality property:
        No frame other than the current source frame is passed to DOVE.
    """
    video, pad_height, pad_width = prepare_single_frame(
        rgb_frame=rgb_frame,
        upscale=args.upscale,
        upscale_mode=args.upscale_mode,
    )

    _, _, total_frames, total_height, total_width = video.shape
    assert total_frames == 1, (
        f"Causal path requires exactly one frame, got {total_frames}."
    )

    tile_size = (args.tile_height, args.tile_width)

    if tile_size == (0, 0):
        overlap_hw = (0, 0)
    else:
        overlap_hw = (
            args.overlap_height,
            args.overlap_width,
        )

    spatial_tiles = make_spatial_tiles(
        total_height,
        total_width,
        tile_size,
        overlap_hw,
    )

    # Only one current-frame output exists in memory.
    output = torch.empty_like(video)

    for height_start, height_end, width_start, width_end in spatial_tiles:
        tile = video[
            :,
            :,
            :,
            height_start:height_end,
            width_start:width_end,
        ]

        # Critical causal call: tile.shape[2] == 1.
        generated = process_video(
            pipe=pipe,
            video=tile,
            prompt="",
            noise_step=args.noise_step,
            sr_noise_step=args.sr_noise_step,
            empty_prompt_embedding=empty_prompt_embedding,
        )

        if generated.shape[2] != 1:
            raise RuntimeError(
                "DOVE returned an unexpected temporal length: "
                f"input F=1, output F={generated.shape[2]}."
            )

        valid_region = get_valid_tile_region(
            0,
            1,
            height_start,
            height_end,
            width_start,
            width_end,
            video_shape=video.shape,
            overlap_t=0,
            overlap_h=overlap_hw[0],
            overlap_w=overlap_hw[1],
        )

        output[
            :,
            :,
            :,
            valid_region["out_h_start"]:
                valid_region["out_h_end"],
            valid_region["out_w_start"]:
                valid_region["out_w_end"],
        ] = generated[
            :,
            :,
            :,
            valid_region["valid_h_start"]:
                valid_region["valid_h_end"],
            valid_region["valid_w_start"]:
                valid_region["valid_w_end"],
        ]

        del tile
        del generated

    if pad_height:
        output = output[:, :, :, :-pad_height, :]

    if pad_width:
        output = output[:, :, :, :, :-pad_width]

    # [1,C,1,H,W] -> [C,H,W]
    result = output[0, :, 0].float().cpu().contiguous()

    del video
    del output

    return result


def load_pipeline(
    args: argparse.Namespace,
) -> tuple[CogVideoXPipeline, torch.Tensor | None]:
    dtype = resolve_dtype(args.dtype)

    LOGGER.info("Loading DOVE model once from %s", args.model_path)

    pipe = CogVideoXPipeline.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
    )

    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="trailing",
    )

    if args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to("cuda")

    if not args.disable_vae_tiling:
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    embedding_path = Path(args.prompt_embedding)

    if not embedding_path.is_absolute():
        embedding_path = REPO_ROOT / embedding_path

    empty_prompt_embedding = None

    if embedding_path.exists():
        empty_prompt_embedding = load_file(
            str(embedding_path)
        )["prompt_embedding"]
        LOGGER.info(
            "Loaded empty-prompt embedding from %s",
            embedding_path,
        )
    else:
        LOGGER.warning(
            "Prompt embedding not found at %s. "
            "DOVE will use the text encoder.",
            embedding_path,
        )

    return pipe, empty_prompt_embedding


def create_output_stream(
    container: av.container.OutputContainer,
    fps: float,
    width: int,
    height: int,
    args: argparse.Namespace,
) -> av.video.stream.VideoStream:
    stream = container.add_stream(
        "libx264",
        rate=Fraction(fps).limit_denominator(100000),
    )

    stream.width = width
    stream.height = height
    stream.pix_fmt = args.save_format
    stream.options = {
        "crf": str(args.crf),
        "preset": args.preset,
    }

    return stream


def write_one_generated_frame(
    output_container: av.container.OutputContainer,
    output_stream: av.video.stream.VideoStream,
    generated: torch.Tensor,
) -> None:
    """Write one [C,H,W] float frame in [0,1] to the output stream."""
    rgb = (
        generated
        .mul(255.0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )

    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")

    for packet in output_stream.encode(frame):
        output_container.mux(packet)


def remux_original_audio(
    silent_video: Path,
    source_video: Path,
    final_output: Path,
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise RuntimeError(
            "--keep-audio requires ffmpeg inside the environment/container."
        )

    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(silent_video),
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        "-movflags",
        "+faststart",
        str(final_output),
    ]

    LOGGER.info("Remuxing source audio into %s", final_output)
    subprocess.run(command, check=True)


def process_one_video(
    args: argparse.Namespace,
    pipe: CogVideoXPipeline,
    empty_prompt_embedding: torch.Tensor | None,
    source_path: Path,
    final_path: Path,
) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)

    if args.keep_audio:
        silent_path = final_path.with_name(
            f"{final_path.stem}.silent{final_path.suffix}"
        )
    else:
        silent_path = final_path

    # Seed once per source video. The RNG then advances naturally frame by frame.
    set_seed(args.seed)

    input_container = av.open(str(source_path))
    output_container: av.container.OutputContainer | None = None
    output_stream: av.video.stream.VideoStream | None = None

    try:
        input_stream = next(
            stream
            for stream in input_container.streams
            if stream.type == "video"
        )

        fps = (
            args.fps
            if args.fps > 0
            else get_source_fps(input_stream)
        )

        LOGGER.info(
            "%s: FPS=%.6f; strict temporal chunk size=1 frame",
            source_path.name,
            fps,
        )

        output_container = av.open(str(silent_path), mode="w")

        total_written = 0

        # IMPORTANT: no lookahead frame is ever read here.
        # The next source frame is decoded only after the current frame has
        # finished DOVE inference and has been written to the output encoder.
        for frame_index, rgb_frame in enumerate(
            iter_rgb_frames(input_container, input_stream)
        ):
            generated = run_dove_single_frame(
                pipe=pipe,
                rgb_frame=rgb_frame,
                args=args,
                empty_prompt_embedding=empty_prompt_embedding,
            )

            if output_stream is None:
                output_stream = create_output_stream(
                    container=output_container,
                    fps=fps,
                    width=generated.shape[-1],
                    height=generated.shape[-2],
                    args=args,
                )

            write_one_generated_frame(
                output_container=output_container,
                output_stream=output_stream,
                generated=generated,
            )

            total_written += 1

            if (
                args.log_every > 0
                and (
                    total_written == 1
                    or total_written % args.log_every == 0
                )
            ):
                LOGGER.info(
                    "%s: generated frame %d; total written=%d",
                    source_path.name,
                    frame_index,
                    total_written,
                )

            # Free the current source/generated frame before the next source
            # frame is decoded.
            del generated
            del rgb_frame
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if output_stream is None:
            raise ValueError(
                f"No decodable frames found in {source_path}"
            )

        for packet in output_stream.encode():
            output_container.mux(packet)

    finally:
        input_container.close()

        if output_container is not None:
            output_container.close()

    if args.keep_audio:
        try:
            remux_original_audio(
                silent_video=silent_path,
                source_video=source_path,
                final_output=final_path,
            )
        finally:
            silent_path.unlink(missing_ok=True)

    LOGGER.info("Completed %s", final_path)


def collect_jobs(
    args: argparse.Namespace,
) -> list[tuple[Path, Path]]:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    if args.recursive:
        iterator = input_dir.rglob("*")
    else:
        iterator = input_dir.glob("*")

    source_videos = sorted(
        path
        for path in iterator
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    jobs: list[tuple[Path, Path]] = []

    for source_path in source_videos:
        relative_path = source_path.relative_to(input_dir)

        output_name = (
            f"{relative_path.stem}"
            f"{args.output_suffix}.mp4"
        )

        output_relative = relative_path.with_name(output_name)
        final_path = output_dir / output_relative
        jobs.append((source_path, final_path))

    return jobs


def validate_args(args: argparse.Namespace) -> None:
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {args.model_path}"
        )

    if args.upscale <= 0:
        raise ValueError("--upscale must be greater than zero.")

    if args.fps < 0:
        raise ValueError("--fps must be >= 0.")

    if args.log_every < 0:
        raise ValueError("--log-every must be >= 0.")

    if args.tile_height < 0 or args.tile_width < 0:
        raise ValueError("Tile dimensions must be nonnegative.")

    only_one_tile_dimension = (
        (args.tile_height > 0) != (args.tile_width > 0)
    )

    if only_one_tile_dimension:
        raise ValueError(
            "--tile-height and --tile-width must either both be zero "
            "or both be positive."
        )

    if args.tile_height > 0:
        if args.overlap_height < 0 or args.overlap_width < 0:
            raise ValueError("Spatial overlaps must be nonnegative.")

        if args.tile_height <= args.overlap_height:
            raise ValueError(
                "--tile-height must be greater than --overlap-height."
            )

        if args.tile_width <= args.overlap_width:
            raise ValueError(
                "--tile-width must be greater than --overlap-width."
            )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = parse_args()
    validate_args(args)

    jobs = collect_jobs(args)

    if not jobs:
        raise ValueError(
            f"No supported videos found in {args.input_dir}"
        )

    LOGGER.info("Found %d video(s)", len(jobs))
    LOGGER.info(
        "Temporal mode: STRICT CAUSAL, exactly 1 source frame per DOVE call"
    )

    pipe, empty_prompt_embedding = load_pipeline(args)

    failures: list[tuple[Path, str]] = []

    for video_index, (source_path, final_path) in enumerate(
        jobs,
        start=1,
    ):
        LOGGER.info(
            "Video %d/%d: %s",
            video_index,
            len(jobs),
            source_path,
        )

        if args.skip_existing and final_path.exists():
            LOGGER.info("Skipping existing output: %s", final_path)
            continue

        try:
            process_one_video(
                args=args,
                pipe=pipe,
                empty_prompt_embedding=empty_prompt_embedding,
                source_path=source_path,
                final_path=final_path,
            )
        except Exception as error:
            LOGGER.exception("Failed processing %s", source_path)
            failures.append((source_path, str(error)))

    if failures:
        LOGGER.error("%d video(s) failed:", len(failures))

        for source_path, error_message in failures:
            LOGGER.error("  %s: %s", source_path, error_message)

        raise RuntimeError(f"{len(failures)} video(s) failed.")

    LOGGER.info("All videos completed successfully.")


if __name__ == "__main__":
    main()
