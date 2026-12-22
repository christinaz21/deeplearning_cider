#!/usr/bin/env python3
"""
Directory-only chunked DOVE inference with simulated grid half-resolution input.

Behavior:
- Loads the DOVE pipeline once.
- Processes every supported video in --input-dir sequentially.
- Grid-downsamples every decoded frame by 2x and expands it back to the original frame size.
- This preserves the nominal input dimensions while retaining only half-resolution samples per axis.
- Saves that exact degraded nominal-resolution video alongside the DOVE output.
- Splits each video into fixed-duration chunks.
- Keeps only one input chunk and one generated chunk in memory.
- Streams generated frames directly into the final MP4.
- Supports zero or nonzero temporal overlap.
- Optionally remuxes the original audio.
- Optionally preserves nested input-directory structure.

Run from the DOVE repository, or set PYTHONPATH to the repository root.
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


LOGGER = logging.getLogger("dove_chunked_directory")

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
            "Process a directory of videos with DOVE, one fixed-duration "
            "chunk at a time."
        )
    )

    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", required=True)

    parser.add_argument(
        "--grid-downscale-factor",
        type=int,
        default=2,
        help=(
            "Spatial grid-decimation factor applied before DOVE. "
            "For factor=2, a 216x120 frame is sampled as 108x60 using "
            "frame[::2, ::2], then each sample is repeated into a 2x2 "
            "block so DOVE still receives 216x120. Use 1 to disable."
        ),
    )

    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=5.0,
        help="Nominal duration of each independently processed chunk.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="Output FPS. Use 0 to preserve each source video's reported FPS.",
    )
    parser.add_argument(
        "--overlap-frames",
        type=int,
        default=0,
        help="Number of source frames shared by adjacent chunks.",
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

    parser.add_argument("--tile-height", type=int, default=0)
    parser.add_argument("--tile-width", type=int, default=0)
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
    parser.add_argument("--output-suffix", default="_dove_gridhalf")
    parser.add_argument(
        "--degraded-suffix",
        default="_gridhalf_120p",
        help=(
            "Suffix for the saved degraded nominal-resolution input video. "
            "For a 216x120 source, this file remains 216x120 but contains "
            "108x60 unique samples expanded back by pixel replication."
        ),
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


def grid_downsample_keep_size(
    rgb: np.ndarray,
    factor: int,
) -> np.ndarray:
    """
    Simulate lower spatial resolution without changing nominal dimensions.

    Example for factor=2:
        216x120 RGB
          -> rgb[::2, ::2] = 108x60 unique samples
          -> repeat each sample as a 2x2 block
          -> 216x120 RGB

    This is true grid/point decimation followed by nearest-neighbor-style
    pixel replication. It does NOT average, bilinear-filter, or antialias.
    """
    if factor == 1:
        return rgb

    height, width = rgb.shape[:2]

    # Keep only one sample from each factor x factor grid cell.
    sampled = rgb[::factor, ::factor, :]

    # Expand each surviving sample back over its original grid cell.
    expanded = np.repeat(sampled, factor, axis=0)
    expanded = np.repeat(expanded, factor, axis=1)

    # Exact original dimensions, including odd/non-divisible sizes.
    expanded = expanded[:height, :width, :]

    if expanded.shape[:2] != (height, width):
        raise RuntimeError(
            f"Grid expansion produced {expanded.shape[1]}x{expanded.shape[0]}, "
            f"expected {width}x{height}."
        )

    return np.ascontiguousarray(expanded)


def iter_rgb_frames(
    container: av.container.InputContainer,
    stream: av.video.stream.VideoStream,
    grid_downscale_factor: int,
    on_degraded_frame=None,
) -> Iterator[np.ndarray]:
    """
    Decode, grid-degrade, optionally save, then yield each frame.

    The callback sees the exact uint8 RGB frame that will later enter DOVE.
    """
    for frame in container.decode(stream):
        rgb = frame.to_rgb().to_ndarray()
        degraded = grid_downsample_keep_size(
            rgb,
            factor=grid_downscale_factor,
        )

        if on_degraded_frame is not None:
            on_degraded_frame(degraded)

        yield degraded


def prepare_dove_tensor(
    rgb_frames: list[np.ndarray],
    upscale: int,
    upscale_mode: str,
) -> tuple[torch.Tensor, int, int, int]:
    """
    Convert a list of RGB uint8 frames to DOVE input [1,C,F,H,W] in [-1,1].

    Temporal length is padded to 1 + 8k.
    Height and width are padded to multiples of 16.
    """
    if not rgb_frames:
        raise ValueError("Cannot process an empty video chunk.")

    frames = torch.from_numpy(np.stack(rgb_frames))
    frames = frames.permute(0, 3, 1, 2).float()

    original_frames = frames.shape[0]
    original_height = frames.shape[-2]
    original_width = frames.shape[-1]

    temporal_remainder = (original_frames - 1) % 8
    pad_frames = 0 if temporal_remainder == 0 else 8 - temporal_remainder

    if pad_frames:
        frames = torch.cat(
            [frames, frames[-1:].repeat(pad_frames, 1, 1, 1)],
            dim=0,
        )

    pad_height = (16 - original_height % 16) % 16
    pad_width = (16 - original_width % 16) % 16

    if pad_height or pad_width:
        frames = F.pad(
            frames,
            (0, pad_width, 0, pad_height),
            mode="replicate",
        )

    target_height = frames.shape[-2] * upscale
    target_width = frames.shape[-1] * upscale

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

    frames = F.interpolate(frames, **interpolation_args)
    frames = frames.div(255.0).mul(2.0).sub(1.0)

    video = (
        frames
        .unsqueeze(0)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
    )

    return (
        video,
        pad_frames,
        pad_height * upscale,
        pad_width * upscale,
    )


@torch.inference_mode()
def run_dove_chunk(
    pipe: CogVideoXPipeline,
    rgb_frames: list[np.ndarray],
    args: argparse.Namespace,
    empty_prompt_embedding: torch.Tensor | None,
) -> torch.Tensor:
    """
    Process one chunk and return CPU tensor [F,C,H,W] in [0,1].
    """
    video, pad_frames, pad_height, pad_width = prepare_dove_tensor(
        rgb_frames=rgb_frames,
        upscale=args.upscale,
        upscale_mode=args.upscale_mode,
    )

    _, _, total_frames, total_height, total_width = video.shape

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

    # Only allocates the current chunk, not the complete source video.
    output = torch.empty_like(video)

    for height_start, height_end, width_start, width_end in spatial_tiles:
        tile = video[
            :,
            :,
            :,
            height_start:height_end,
            width_start:width_end,
        ]

        generated = process_video(
            pipe=pipe,
            video=tile,
            prompt="",
            noise_step=args.noise_step,
            sr_noise_step=args.sr_noise_step,
            empty_prompt_embedding=empty_prompt_embedding,
        )

        valid_region = get_valid_tile_region(
            0,
            total_frames,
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

    if pad_frames:
        output = output[:, :, :-pad_frames]

    if pad_height:
        output = output[:, :, :, :-pad_height]

    if pad_width:
        output = output[:, :, :, :, :-pad_width]

    result = (
        output[0]
        .permute(1, 0, 2, 3)
        .float()
        .cpu()
        .contiguous()
    )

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


def write_rgb_frame(
    output_container: av.container.OutputContainer,
    output_stream: av.video.stream.VideoStream,
    rgb: np.ndarray,
) -> None:
    """Encode one uint8 RGB HxWx3 frame."""
    frame = av.VideoFrame.from_ndarray(
        np.ascontiguousarray(rgb),
        format="rgb24",
    )

    for packet in output_stream.encode(frame):
        output_container.mux(packet)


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


def write_generated_frames(
    output_container: av.container.OutputContainer,
    output_stream: av.video.stream.VideoStream,
    generated: torch.Tensor,
    start_frame: int,
    end_frame: int,
) -> int:
    written = 0

    for frame_tensor in generated[start_frame:end_frame]:
        rgb = (
            frame_tensor
            .mul(255.0)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .numpy()
        )

        frame = av.VideoFrame.from_ndarray(
            rgb,
            format="rgb24",
        )

        for packet in output_stream.encode(frame):
            output_container.mux(packet)

        written += 1

    return written


def remux_original_audio(
    silent_video: Path,
    source_video: Path,
    final_output: Path,
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise RuntimeError(
            "--keep-audio requires ffmpeg inside the container."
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

    degraded_final_path = final_path.with_name(
        f"{source_path.stem}{args.degraded_suffix}.mp4"
    )

    if args.keep_audio:
        silent_path = final_path.with_name(
            f"{final_path.stem}.silent{final_path.suffix}"
        )
        degraded_silent_path = degraded_final_path.with_name(
            f"{degraded_final_path.stem}.silent{degraded_final_path.suffix}"
        )
    else:
        silent_path = final_path
        degraded_silent_path = degraded_final_path

    set_seed(args.seed)

    input_container = av.open(str(source_path))
    output_container: av.container.OutputContainer | None = None
    output_stream: av.video.stream.VideoStream | None = None

    degraded_container: av.container.OutputContainer | None = None
    degraded_stream: av.video.stream.VideoStream | None = None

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

        chunk_frames = max(
            1,
            round(args.chunk_seconds * fps),
        )

        if args.overlap_frames < 0:
            raise ValueError(
                "--overlap-frames must be nonnegative."
            )

        if args.overlap_frames >= chunk_frames:
            raise ValueError(
                "--overlap-frames must be smaller than the "
                "number of frames per chunk."
            )

        LOGGER.info(
            "%s: FPS=%.6f, chunk=%d frames (%.3fs), overlap=%d frames, "
            "grid-downscale=%dx then restore to original dimensions",
            source_path.name,
            fps,
            chunk_frames,
            chunk_frames / fps,
            args.overlap_frames,
            args.grid_downscale_factor,
        )

        degraded_container = av.open(
            str(degraded_silent_path),
            mode="w",
        )

        def save_degraded_frame(rgb: np.ndarray) -> None:
            nonlocal degraded_stream

            if degraded_stream is None:
                degraded_stream = create_output_stream(
                    container=degraded_container,
                    fps=fps,
                    width=rgb.shape[1],
                    height=rgb.shape[0],
                    args=args,
                )

            write_rgb_frame(
                output_container=degraded_container,
                output_stream=degraded_stream,
                rgb=rgb,
            )

        frame_iterator = iter_rgb_frames(
            input_container,
            input_stream,
            grid_downscale_factor=args.grid_downscale_factor,
            on_degraded_frame=save_degraded_frame,
        )

        frame_buffer: list[np.ndarray] = []
        chunk_index = 0
        total_written = 0

        output_container = av.open(
            str(silent_path),
            mode="w",
        )

        while True:
            while len(frame_buffer) < chunk_frames:
                try:
                    frame_buffer.append(next(frame_iterator))
                except StopIteration:
                    break

            if not frame_buffer:
                break

            lookahead_frame: np.ndarray | None = None

            if len(frame_buffer) == chunk_frames:
                try:
                    lookahead_frame = next(frame_iterator)
                except StopIteration:
                    lookahead_frame = None

            is_first_chunk = chunk_index == 0
            is_last_chunk = lookahead_frame is None

            LOGGER.info(
                "%s: processing chunk %d with %d source frames%s",
                source_path.name,
                chunk_index,
                len(frame_buffer),
                " [last]" if is_last_chunk else "",
            )

            generated = run_dove_chunk(
                pipe=pipe,
                rgb_frames=frame_buffer,
                args=args,
                empty_prompt_embedding=empty_prompt_embedding,
            )

            if args.overlap_frames == 0:
                left_trim = 0
                right_trim = 0
            else:
                left_trim = (
                    0
                    if is_first_chunk
                    else args.overlap_frames // 2
                )

                right_trim = (
                    0
                    if is_last_chunk
                    else (
                        args.overlap_frames
                        - args.overlap_frames // 2
                    )
                )

            write_start = left_trim
            write_end = generated.shape[0] - right_trim

            if write_end <= write_start:
                raise RuntimeError(
                    f"Chunk {chunk_index} became empty after "
                    f"overlap trimming."
                )

            if output_stream is None:
                output_stream = create_output_stream(
                    container=output_container,
                    fps=fps,
                    width=generated.shape[-1],
                    height=generated.shape[-2],
                    args=args,
                )

            frames_written = write_generated_frames(
                output_container=output_container,
                output_stream=output_stream,
                generated=generated,
                start_frame=write_start,
                end_frame=write_end,
            )

            total_written += frames_written

            LOGGER.info(
                "%s: finished chunk %d; wrote %d frames; total=%d",
                source_path.name,
                chunk_index,
                frames_written,
                total_written,
            )

            del generated
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if is_last_chunk:
                break

            if args.overlap_frames > 0:
                overlap_frames = frame_buffer[
                    -args.overlap_frames:
                ]
            else:
                overlap_frames = []

            frame_buffer = list(overlap_frames)
            frame_buffer.append(lookahead_frame)
            chunk_index += 1

        if output_stream is None:
            raise ValueError(
                f"No decodable frames found in {source_path}"
            )

        for packet in output_stream.encode():
            output_container.mux(packet)

        if degraded_stream is None:
            raise ValueError(
                f"No degraded frames were written for {source_path}"
            )

        for packet in degraded_stream.encode():
            degraded_container.mux(packet)

    finally:
        input_container.close()

        if output_container is not None:
            output_container.close()

        if degraded_container is not None:
            degraded_container.close()

    if args.keep_audio:
        try:
            remux_original_audio(
                silent_video=silent_path,
                source_video=source_path,
                final_output=final_path,
            )
            remux_original_audio(
                silent_video=degraded_silent_path,
                source_video=source_path,
                final_output=degraded_final_path,
            )
        finally:
            silent_path.unlink(missing_ok=True)
            degraded_silent_path.unlink(missing_ok=True)

    LOGGER.info("Completed DOVE output: %s", final_path)
    LOGGER.info(
        "Saved exact degraded DOVE input video: %s",
        degraded_final_path,
    )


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

        output_relative = relative_path.with_name(
            output_name
        )

        final_path = output_dir / output_relative
        jobs.append((source_path, final_path))

    return jobs


def validate_args(args: argparse.Namespace) -> None:
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {args.model_path}"
        )

    if args.chunk_seconds <= 0:
        raise ValueError(
            "--chunk-seconds must be greater than zero."
        )

    if args.grid_downscale_factor < 1:
        raise ValueError(
            "--grid-downscale-factor must be at least 1."
        )

    if args.upscale <= 0:
        raise ValueError(
            "--upscale must be greater than zero."
        )

    if args.tile_height < 0 or args.tile_width < 0:
        raise ValueError(
            "Tile dimensions must be nonnegative."
        )

    only_one_tile_dimension = (
        (args.tile_height > 0)
        !=
        (args.tile_width > 0)
    )

    if only_one_tile_dimension:
        raise ValueError(
            "--tile-height and --tile-width must either "
            "both be zero or both be positive."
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
            LOGGER.info(
                "Skipping existing output: %s",
                final_path,
            )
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
            LOGGER.exception(
                "Failed processing %s",
                source_path,
            )
            failures.append(
                (source_path, str(error))
            )

    if failures:
        LOGGER.error(
            "%d video(s) failed:",
            len(failures),
        )

        for source_path, error_message in failures:
            LOGGER.error(
                "  %s: %s",
                source_path,
                error_message,
            )

        raise RuntimeError(
            f"{len(failures)} video(s) failed."
        )

    LOGGER.info("All videos completed successfully.")


if __name__ == "__main__":
    main()
