#!/usr/bin/env python3
"""
Directory-only chunked DOVE inference.

Behavior:
- Loads the DOVE pipeline once.
- Processes only the first --max-videos supported videos (default: 2).
- For each video, sweeps chunk duration from 5.0 s downward in 0.5 s steps
  to 0.5 s by default.
- Each chunk-duration setting produces one complete stitched output video.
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
        "--chunk-seconds-start",
        type=float,
        default=5.0,
        help="Largest chunk duration in seconds.",
    )
    parser.add_argument(
        "--chunk-seconds-min",
        type=float,
        default=0.5,
        help="Smallest chunk duration in seconds.",
    )
    parser.add_argument(
        "--chunk-seconds-step",
        type=float,
        default=0.5,
        help="Amount to subtract from chunk duration after each full-video run.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=2,
        help="Process only the first N videos from the sorted input directory.",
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
    parser.add_argument("--output-suffix", default="_dove")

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
    for frame in container.decode(stream):
        yield frame.to_rgb().to_ndarray()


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
    chunk_seconds: float,
) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)

    if args.keep_audio:
        silent_path = final_path.with_name(
            f"{final_path.stem}.silent{final_path.suffix}"
        )
    else:
        silent_path = final_path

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

        chunk_frames = max(
            1,
            round(chunk_seconds * fps),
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
            "%s: FPS=%.6f, chunk=%.3f s (%d frames), overlap=%d frames",
            source_path.name,
            fps,
            chunk_seconds,
            chunk_frames,
            args.overlap_frames,
        )

        frame_iterator = iter_rgb_frames(
            input_container,
            input_stream,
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
    )[: args.max_videos]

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

    if args.chunk_seconds_start <= 0:
        raise ValueError(
            "--chunk-seconds-start must be greater than zero."
        )

    if args.chunk_seconds_min <= 0:
        raise ValueError(
            "--chunk-seconds-min must be greater than zero."
        )

    if args.chunk_seconds_step <= 0:
        raise ValueError(
            "--chunk-seconds-step must be greater than zero."
        )

    if args.chunk_seconds_start < args.chunk_seconds_min:
        raise ValueError(
            "--chunk-seconds-start must be >= --chunk-seconds-min."
        )

    if args.max_videos <= 0:
        raise ValueError(
            "--max-videos must be greater than zero."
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


def build_chunk_schedule(args: argparse.Namespace) -> list[float]:
    durations: list[float] = []
    current = args.chunk_seconds_start

    # Small epsilon avoids dropping the final value due to floating-point error.
    while current + 1e-9 >= args.chunk_seconds_min:
        durations.append(round(current, 6))
        current -= args.chunk_seconds_step

    return durations


def add_chunk_tag(final_path: Path, chunk_seconds: float) -> Path:
    # 5.0 -> 5p0, 0.5 -> 0p5. This keeps filenames shell-friendly.
    chunk_label = f"{chunk_seconds:.1f}".replace(".", "p")
    return final_path.with_name(
        f"{final_path.stem}_chunk{chunk_label}s{final_path.suffix}"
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

    chunk_schedule = build_chunk_schedule(args)

    LOGGER.info(
        "Using %d video(s); chunk-duration sweep: %s seconds",
        len(jobs),
        ", ".join(f"{seconds:.1f}" for seconds in chunk_schedule),
    )

    pipe, empty_prompt_embedding = load_pipeline(args)

    failures: list[tuple[Path, float, str]] = []

    for video_index, (source_path, base_final_path) in enumerate(
        jobs,
        start=1,
    ):
        LOGGER.info(
            "Video %d/%d: %s",
            video_index,
            len(jobs),
            source_path,
        )

        for sweep_index, chunk_seconds in enumerate(
            chunk_schedule,
            start=1,
        ):
            final_path = add_chunk_tag(
                base_final_path,
                chunk_seconds,
            )

            LOGGER.info(
                "Video %d/%d, sweep %d/%d: %.1f-second chunks -> %s",
                video_index,
                len(jobs),
                sweep_index,
                len(chunk_schedule),
                chunk_seconds,
                final_path,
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
                    chunk_seconds=chunk_seconds,
                )
            except Exception as error:
                LOGGER.exception(
                    "Failed processing %s with %.1f-second chunks",
                    source_path,
                    chunk_seconds,
                )
                failures.append(
                    (source_path, chunk_seconds, str(error))
                )

    if failures:
        LOGGER.error(
            "%d video/chunk-size run(s) failed:",
            len(failures),
        )

        for source_path, chunk_seconds, error_message in failures:
            LOGGER.error(
                "  %s @ %.1f s chunks: %s",
                source_path,
                chunk_seconds,
                error_message,
            )

        raise RuntimeError(
            f"{len(failures)} video/chunk-size run(s) failed."
        )

    LOGGER.info("All video/chunk-size runs completed successfully.")


if __name__ == "__main__":
    main()
