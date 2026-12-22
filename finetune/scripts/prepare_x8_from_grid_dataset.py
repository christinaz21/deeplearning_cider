# Public release: replaced machine-specific paths with portable defaults.
"""Build an x8 (60p) paired dataset from an existing x4 480p DOVE dataset.

HQ videos and 848x480 depth arrays are hardlinked. LQ RGB is an FFmpeg
neighbor downsample of HQ, which samples the center of each 8x8 block
(pixels 4, 12, 20, ...). Depth uses those same indices on ``depth_hr``.

Motion is not written. The saved velocity arrays are already the x4 grid,
and those samples are not the x8 centers.

Example:
  python scripts/prepare_x8_from_grid_dataset.py \
    --source-root ./data/dove_conditioned_480p_grid \
    --output-root ./data/dove_conditioned_480p_grid_x8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm


def neighbor_index(length: int, scale: int) -> np.ndarray:
    """FFmpeg ``scale=flags=neighbor`` centers: floor((i + 0.5) * scale)."""
    if length % scale:
        raise ValueError(f"{length} is not divisible by {scale}")
    return np.floor((np.arange(length // scale) + 0.5) * scale).astype(np.int64)


def read_manifest(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def write_manifest(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def hardlink(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_ino == source.stat().st_ino:
            return
        raise FileExistsError(f"{destination} exists and is not a hardlink of {source}")
    os.link(source, destination)


def probe_size(path: Path) -> tuple[int, int]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
    ]
    width, height = subprocess.check_output(command, text=True).strip().split("x")
    return int(width), int(height)


def read_rgb_frame(path: Path, width: int, height: int) -> np.ndarray:
    command = [
        "ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(command)
    frame = np.frombuffer(raw, dtype=np.uint8)
    expected = height * width * 3
    if frame.size != expected:
        raise ValueError(f"Expected {expected} bytes from {path}, got {frame.size}")
    return frame.reshape(height, width, 3)


def decode_frame_count(path: Path) -> int:
    import decord

    reader = decord.VideoReader(str(path))
    count = len(reader)
    del reader
    return count


def encode_lq(hq: Path, lq: Path, width: int, height: int) -> None:
    lq.parent.mkdir(parents=True, exist_ok=True)
    temporary = lq.with_suffix(".tmp.mkv")
    if temporary.exists():
        temporary.unlink()
    command = [
        "ffmpeg", "-y", "-v", "error", "-i", str(hq), "-map", "0:v:0",
        "-vf", f"scale={width}:{height}:flags=neighbor", "-fps_mode", "passthrough",
        "-an", "-c:v", "ffv1", "-pix_fmt", "rgb24", str(temporary),
    ]
    subprocess.run(command, check=True)
    temporary.replace(lq)


def sample_depth(source: Path, destination: Path, scale: int) -> tuple[int, int, int]:
    array = np.load(source, mmap_mode="r")
    if array.ndim != 4 or array.shape[1] != 1:
        raise ValueError(f"Expected depth [F,1,H,W], got {array.shape}: {source}")
    frames, _, height, width = array.shape
    ys = neighbor_index(height, scale)
    xs = neighbor_index(width, scale)
    sampled = np.array(array[:, :, ys[:, None], xs[None, :]], copy=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.npy")
    if temporary.exists():
        temporary.unlink()
    np.save(temporary, sampled)
    temporary.replace(destination)
    return frames, int(ys.size), int(xs.size)


def prepare_clip(task: tuple[str, str, str, str, int, int, int, bool]) -> str:
    clip_id, hq, lq, depth_hr, depth_out, scale, lq_width, lq_height, overwrite = task
    hq_path, lq_path = Path(hq), Path(lq)
    depth_out_path = Path(depth_out)
    if overwrite or not lq_path.exists():
        encode_lq(hq_path, lq_path, lq_width, lq_height)
    width, height = probe_size(lq_path)
    if (width, height) != (lq_width, lq_height):
        raise ValueError(f"LQ {clip_id} is {width}x{height}, expected {lq_width}x{lq_height}")
    hq_frames, lq_frames = decode_frame_count(hq_path), decode_frame_count(lq_path)
    if hq_frames != lq_frames:
        raise ValueError(f"Frame mismatch for {clip_id}: HQ={hq_frames}, LQ={lq_frames}")
    if overwrite or not depth_out_path.exists():
        depth_frames, depth_h, depth_w = sample_depth(Path(depth_hr), depth_out_path, scale)
    else:
        existing = np.load(depth_out_path, mmap_mode="r")
        depth_frames, _, depth_h, depth_w = existing.shape
    if depth_frames != hq_frames or (depth_h, depth_w) != (lq_height, lq_width):
        raise ValueError(
            f"Depth {clip_id} is {(depth_frames, depth_h, depth_w)}, "
            f"expected {(hq_frames, lq_height, lq_width)}"
        )
    return clip_id


def assert_neighbor_rgb(hq: Path, lq: Path, scale: int) -> None:
    hq_w, hq_h = probe_size(hq)
    lq_w, lq_h = probe_size(lq)
    hq_frame = read_rgb_frame(hq, hq_w, hq_h)
    lq_frame = read_rgb_frame(lq, lq_w, lq_h)
    ys, xs = neighbor_index(hq_h, scale), neighbor_index(hq_w, scale)
    sampled = hq_frame[ys[:, None], xs[None, :]]
    if sampled.shape != lq_frame.shape or not np.array_equal(sampled, lq_frame):
        raise ValueError(f"FFmpeg neighbor downsample does not match center sampling for {hq.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Derive an x8 DOVE dataset from an x4 480p dataset")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stats-frames", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.scale < 2 or args.scale % 2:
        raise ValueError(f"--scale must be an even integer >= 2, got {args.scale}")
    if args.output_root.resolve() == args.source_root.resolve():
        raise ValueError("output-root must be a different directory from source-root")

    split_ids: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        manifest = args.source_root / "splits" / f"{split}_hq.txt"
        ids = [Path(line).stem for line in read_manifest(manifest)]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate clip ids in {manifest}")
        split_ids[split] = ids
    clip_ids = [clip_id for split in ("train", "val", "test") for clip_id in split_ids[split]]
    if len(clip_ids) != len(set(clip_ids)):
        raise ValueError("A clip appears in more than one split")

    sample_hq = args.source_root / "videos" / "HQ" / f"{clip_ids[0]}.mkv"
    hr_width, hr_height = probe_size(sample_hq)
    if hr_width % args.scale or hr_height % args.scale:
        raise ValueError(f"HR {hr_width}x{hr_height} is not divisible by {args.scale}")
    lq_width, lq_height = hr_width // args.scale, hr_height // args.scale

    for clip_id in clip_ids:
        hq = args.source_root / "videos" / "HQ" / f"{clip_id}.mkv"
        depth_hr = args.source_root / "conditions" / "depth_hr" / f"{clip_id}.npy"
        if not hq.is_file() or not depth_hr.is_file():
            raise FileNotFoundError(f"Missing HQ or depth_hr for {clip_id}")
        width, height = probe_size(hq)
        if (width, height) != (hr_width, hr_height):
            raise ValueError(f"{clip_id} is {width}x{height}, expected {hr_width}x{hr_height}")
        hardlink(hq, args.output_root / "videos" / "HQ" / hq.name)
        hardlink(depth_hr, args.output_root / "conditions" / "depth_hr" / depth_hr.name)

    tasks = []
    for clip_id in clip_ids:
        tasks.append((
            clip_id,
            str(args.output_root / "videos" / "HQ" / f"{clip_id}.mkv"),
            str(args.output_root / "videos" / f"LQ-grid-x{args.scale}" / f"{clip_id}.mkv"),
            str(args.output_root / "conditions" / "depth_hr" / f"{clip_id}.npy"),
            str(args.output_root / "conditions" / "depth" / f"{clip_id}.npy"),
            args.scale,
            lq_width,
            lq_height,
            args.overwrite,
        ))

    prepare_clip(tasks[0])
    assert_neighbor_rgb(
        args.output_root / "videos" / "HQ" / f"{clip_ids[0]}.mkv",
        args.output_root / "videos" / f"LQ-grid-x{args.scale}" / f"{clip_ids[0]}.mkv",
        args.scale,
    )
    remaining = tasks[1:]
    workers = max(1, args.workers)
    if workers == 1:
        for task in tqdm(remaining, desc="Clips", unit="clip"):
            prepare_clip(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(prepare_clip, task) for task in remaining]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Clips", unit="clip"):
                future.result()

    depth_values = []
    for clip_id in clip_ids:
        depth = np.load(args.output_root / "conditions" / "depth" / f"{clip_id}.npy", mmap_mode="r")
        indices = np.linspace(0, depth.shape[0] - 1, min(args.stats_frames, depth.shape[0]), dtype=int)
        depth_values.append(np.asarray(depth[indices]).reshape(-1))
    depth_values = np.concatenate(depth_values)
    finite = depth_values[np.isfinite(depth_values)]
    stats = {
        "sr_scale": args.scale,
        "hr_width": hr_width,
        "hr_height": hr_height,
        "lq_width": lq_width,
        "lq_height": lq_height,
        "depth_scale_p99_5": float(np.percentile(finite, 99.5)),
        "motion_scale_abs_p99_5": None,
        "sampled_frames_per_clip": args.stats_frames,
        "source_root": str(args.source_root),
        "motion": "omitted; source motion is the x4 grid and is not the x8 sample lattice",
    }
    (args.output_root / "conditioning_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    lq_dir = f"videos/LQ-grid-x{args.scale}"
    for split, ids in split_ids.items():
        write_manifest(args.output_root / "splits" / f"{split}_hq.txt", [f"videos/HQ/{clip_id}.mkv" for clip_id in ids])
        write_manifest(args.output_root / "splits" / f"{split}_lq.txt", [f"{lq_dir}/{clip_id}.mkv" for clip_id in ids])
        write_manifest(args.output_root / "splits" / f"{split}_depth.txt", [f"conditions/depth/{clip_id}.npy" for clip_id in ids])
        write_manifest(args.output_root / "splits" / f"{split}_depth_hr.txt", [f"conditions/depth_hr/{clip_id}.npy" for clip_id in ids])
    print(
        f"Prepared {len(clip_ids)} clips at {args.output_root}: "
        f"HQ {hr_width}x{hr_height}, LQ {lq_width}x{lq_height}"
    )
    print(f"Recommended --depth_scale {stats['depth_scale_p99_5']:.6g}")
    print("Motion was not exported.")


if __name__ == "__main__":
    main()
