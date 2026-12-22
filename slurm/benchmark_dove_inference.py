#!/usr/bin/env python3
"""Benchmark four DOVE inference schedules on one video.

The benchmark excludes model loading, decoding, encoding, and disk I/O. Each
timed unit includes preprocessing plus the DOVE forward/decode path, with CUDA
synchronization on both sides of the timer. It does not write generated video.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from collections import deque
from pathlib import Path
from statistics import mean, median
from typing import Callable, TypeVar

import av
import numpy as np
import torch
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline
from safetensors.torch import load_file
from transformers import set_seed

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slurm.dove_chunked_stream import run_dove_chunk  # noqa: E402
from slurm.dove_framewise_causal import run_dove_single_frame  # noqa: E402
from slurm.dove_sliding_window import run_window  # noqa: E402


LOGGER = logging.getLogger("dove_benchmark")
T = TypeVar("T")
DEFAULT_PROMPT_EMBEDDING = (
    "pretrained_models/prompt_embeddings/"
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark DOVE schedules on one video.")
    parser.add_argument("--input-video", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--fps", type=float, default=0.0, help="0 reads the source FPS.")
    parser.add_argument("--max-frames", type=int, default=0, help="0 uses all frames.")
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument("--warmup", type=int, default=1, help="Untimed calls per schedule.")
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--upscale-mode", default="bilinear")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-step", type=int, default=0)
    parser.add_argument("--sr-noise-step", type=int, default=399)
    parser.add_argument("--tile-height", type=int, default=0)
    parser.add_argument("--tile-width", type=int, default=0)
    parser.add_argument("--overlap-height", type=int, default=32)
    parser.add_argument("--overlap-width", type=int, default=32)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--disable-vae-tiling", action="store_true")
    parser.add_argument("--condition-source", choices=["lowres", "generated"], default="lowres")
    parser.add_argument("--prompt-embedding", default=DEFAULT_PROMPT_EMBEDDING)
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def validate_args(args: argparse.Namespace) -> None:
    if not Path(args.input_video).is_file():
        raise FileNotFoundError(f"Input video not found: {args.input_video}")
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model_path}")
    if args.lora_path and not (Path(args.lora_path) / "pytorch_lora_weights.safetensors").is_file():
        raise FileNotFoundError(f"LoRA weights not found in: {args.lora_path}")
    if args.max_frames < 0 or args.chunk_seconds <= 0 or args.warmup < 0 or args.upscale <= 0:
        raise ValueError("--max-frames and --warmup must be nonnegative; --chunk-seconds and --upscale must be positive.")
    if (args.tile_height < 0 or args.tile_width < 0 or (args.tile_height == 0) != (args.tile_width == 0)):
        raise ValueError("Tile dimensions must both be zero or both be positive.")
    if args.tile_height and (args.tile_height <= args.overlap_height or args.tile_width <= args.overlap_width):
        raise ValueError("Tile dimensions must exceed their overlaps.")


def decode_video(path: Path, requested_fps: float, max_frames: int) -> tuple[list[np.ndarray], float]:
    container = av.open(str(path))
    try:
        stream = next(stream for stream in container.streams if stream.type == "video")
        rate = stream.average_rate or stream.guessed_rate or stream.base_rate
        if requested_fps <= 0:
            if rate is None:
                raise ValueError("Could not determine source FPS. Pass --fps explicitly.")
            fps = float(rate)
        else:
            fps = requested_fps
        frames = []
        for frame in container.decode(stream):
            frames.append(frame.to_rgb().to_ndarray())
            if max_frames and len(frames) >= max_frames:
                break
    finally:
        container.close()
    if not frames:
        raise ValueError(f"No decodable video frames in {path}")
    return frames, fps


def load_pipeline(args: argparse.Namespace) -> tuple[CogVideoXPipeline, torch.Tensor | None]:
    pipe = CogVideoXPipeline.from_pretrained(args.model_path, torch_dtype=dtype_from_name(args.dtype))
    if args.lora_path:
        LOGGER.info("Loading LoRA weights from %s", args.lora_path)
        pipe.load_lora_weights(args.lora_path, weight_name="pytorch_lora_weights.safetensors", adapter_name="benchmark")
        pipe.fuse_lora(components=["transformer"], lora_scale=1.0)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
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
    if embedding_path.is_file():
        return pipe, load_file(str(embedding_path))["prompt_embedding"]
    LOGGER.warning("Prompt embedding not found at %s; text encoder will be timed.", embedding_path)
    return pipe, None


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(call: Callable[[], T]) -> tuple[T, float]:
    synchronize()
    started = time.perf_counter()
    result = call()
    synchronize()
    return result, time.perf_counter() - started


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def summarize(durations: list[float], units: int, unit_name: str) -> dict[str, object]:
    if not durations:
        raise ValueError("No timed calls were recorded.")
    total = sum(durations)
    return {
        "unit": unit_name,
        "units": units,
        "calls": len(durations),
        "total_seconds": total,
        f"seconds_per_{unit_name}": total / units,
        "mean_call_seconds": mean(durations),
        "median_call_seconds": median(durations),
        "min_call_seconds": min(durations),
        "max_call_seconds": max(durations),
        "call_seconds": durations,
    }


def warmup(call: Callable[[], object], count: int) -> None:
    for _ in range(count):
        value = call()
        del value
        clear_memory()


def benchmark_single_frame(args: argparse.Namespace, pipe: CogVideoXPipeline, embedding: torch.Tensor | None, frames: list[np.ndarray]) -> dict[str, object]:
    warmup(lambda: run_dove_single_frame(pipe, frames[0], args, embedding), args.warmup)
    durations = []
    for frame in frames:
        set_seed(args.seed)
        generated, elapsed = timed(lambda frame=frame: run_dove_single_frame(pipe, frame, args, embedding))
        durations.append(elapsed)
        del generated
        clear_memory()
    return summarize(durations, len(frames), "frame")


def benchmark_sliding(args: argparse.Namespace, pipe: CogVideoXPipeline, embedding: torch.Tensor | None, frames: list[np.ndarray], condition_frames: int) -> dict[str, object]:
    warmup_frames = frames[: min(len(frames), condition_frames + 1)]
    warmup(lambda: run_window(pipe, warmup_frames, None, args, embedding), args.warmup)
    source_history: deque[np.ndarray] = deque(maxlen=condition_frames)
    generated_history: deque[torch.Tensor] = deque(maxlen=condition_frames)
    durations = []
    for frame in frames:
        set_seed(args.seed)
        if args.condition_source == "generated":
            condition = list(generated_history)
            generated, elapsed = timed(lambda condition=condition, frame=frame: run_window(pipe, [frame], condition, args, embedding))
            stitched = generated[len(condition)]
        else:
            context = list(source_history) + [frame]
            generated, elapsed = timed(lambda context=context: run_window(pipe, context, None, args, embedding))
            stitched = generated[len(source_history)]
        durations.append(elapsed)
        source_history.append(frame)
        generated_history.append(stitched.clone())
        del generated
        clear_memory()
    result = summarize(durations, len(frames), "new_frame")
    result["condition_frames"] = condition_frames
    result["condition_source"] = args.condition_source
    return result


def benchmark_independent_chunks(args: argparse.Namespace, pipe: CogVideoXPipeline, embedding: torch.Tensor | None, frames: list[np.ndarray], fps: float) -> dict[str, object]:
    chunk_frames = max(1, round(args.chunk_seconds * fps))
    chunks = [frames[start:start + chunk_frames] for start in range(0, len(frames), chunk_frames)]
    warmup(lambda: run_dove_chunk(pipe, chunks[0], args, embedding), args.warmup)
    durations = []
    for chunk in chunks:
        set_seed(args.seed)
        generated, elapsed = timed(lambda chunk=chunk: run_dove_chunk(pipe, chunk, args, embedding))
        durations.append(elapsed)
        del generated
        clear_memory()
    result = summarize(durations, len(frames), "frame")
    result["chunk_seconds_requested"] = args.chunk_seconds
    result["chunk_frames"] = chunk_frames
    result["chunks"] = len(chunks)
    result["seconds_per_chunk"] = sum(durations) / len(durations)
    result["chunk_call_seconds"] = durations
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    validate_args(args)
    frames, fps = decode_video(Path(args.input_video), args.fps, args.max_frames)
    LOGGER.info("Decoded %d frame(s) at %.6g FPS. Loading model.", len(frames), fps)
    pipe, embedding = load_pipeline(args)
    LOGGER.info("Benchmarking single-frame schedule.")
    single = benchmark_single_frame(args, pipe, embedding, frames)
    LOGGER.info("Benchmarking 8-past/1-new schedule.")
    sliding_8 = benchmark_sliding(args, pipe, embedding, frames, condition_frames=8)
    LOGGER.info("Benchmarking 31-past/1-new schedule.")
    sliding_31 = benchmark_sliding(args, pipe, embedding, frames, condition_frames=31)
    LOGGER.info("Benchmarking independent %.3g-second chunks.", args.chunk_seconds)
    chunks = benchmark_independent_chunks(args, pipe, embedding, frames, fps)

    report = {
        "input_video": str(Path(args.input_video).resolve()),
        "frames": len(frames),
        "fps": fps,
        "model_path": str(Path(args.model_path).resolve()),
        "lora_path": str(Path(args.lora_path).resolve()) if args.lora_path else None,
        "timing_scope": "preprocessing plus DOVE generation; excludes model load, decode, encode, and disk I/O",
        "warmup_calls_per_schedule": args.warmup,
        "single_frame": single,
        "sliding_8_past_1_new": sliding_8,
        "sliding_31_past_1_new": sliding_31,
        "independent_5_second_chunks": chunks,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    LOGGER.info("Wrote benchmark report to %s", output_path)
    for name, result in report.items():
        if isinstance(result, dict) and "total_seconds" in result:
            LOGGER.info("%s: total=%.3fs, per unit=%.3fs", name, result["total_seconds"], result[next(key for key in result if key.startswith("seconds_per_"))])


if __name__ == "__main__":
    main()
