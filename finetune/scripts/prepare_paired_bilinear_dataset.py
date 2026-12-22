"""Create paired x4 LQ clips and train/val/test manifests.

Example:
  python scripts/prepare_paired_bilinear_dataset.py --hq-dir /data/source/HQ --output-root /data/Cyberpunk-DOVE --downsample-mode grid
"""

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def canonical_id(path: Path) -> str:
    """Drop common resolution/degradation suffixes, preserving the clip identity."""
    return re.sub(r"(?i)(?:[_-](?:\d+x\d+|\d+p)(?:[_-](?:area|bilinear|grid|nearest))?)+$", "", path.stem)


def probe(path: Path) -> dict:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate", "-of", "json", str(path)]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"No single video stream in {path}")
    stream = streams[0]
    fps = stream["avg_frame_rate"]
    if fps == "0/0":
        fps = stream["r_frame_rate"]
    num_frames = stream.get("nb_frames")
    return {"width": int(stream["width"]), "height": int(stream["height"]), "fps": fps, "frames": int(num_frames) if num_frames not in (None, "N/A") else None}


def decode_samples(path: Path, expected_frames: int | None = None) -> int:
    """Ensure decord can decode the first, middle, and final frame."""
    try:
        import decord
    except ImportError as exc:
        raise RuntimeError("decord is required to verify generated clips") from exc
    reader = decord.VideoReader(str(path))
    if not len(reader):
        raise ValueError(f"No frames decoded from {path}")
    if expected_frames is not None and len(reader) != expected_frames:
        raise ValueError(f"decord frame mismatch for {path}: {len(reader)} != {expected_frames}")
    reader.get_batch(sorted({0, len(reader) // 2, len(reader) - 1}))
    return len(reader)


def collect(directory: Path) -> dict[str, Path]:
    clips: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        clip_id = canonical_id(path)
        if clip_id in clips:
            raise ValueError(f"Duplicate canonical ID {clip_id}: {clips[clip_id]} and {path}")
        clips[clip_id] = path
    if not clips:
        raise ValueError(f"No videos under {directory}")
    return clips


def groups_for(ids: list[str], group_map: Path | None) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    mapping = {}
    if group_map:
        with group_map.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mapping[row["canonical_id"]] = row["session"]
    for clip_id in ids:
        groups[mapping.get(clip_id, clip_id)].append(clip_id)
    return list(groups.values())


def split_ids(ids: list[str], counts: tuple[int, int, int], seed: int, group_map: Path | None) -> dict[str, list[str]]:
    if sum(counts) != len(ids):
        raise ValueError(f"Split counts {counts} must sum to {len(ids)} clips")
    groups = groups_for(ids, group_map)
    random.Random(seed).shuffle(groups)
    names, result, remaining = ("train", "val", "test"), {"train": [], "val": [], "test": []}, dict(zip(("train", "val", "test"), counts))
    for group in groups:
        candidates = [name for name in names if remaining[name] >= len(group)]
        if not candidates:
            raise ValueError("Session grouping cannot satisfy requested exact split counts; adjust --split or group map")
        name = max(candidates, key=lambda item: remaining[item])
        result[name].extend(sorted(group))
        remaining[name] -= len(group)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an aligned x4 paired DOVE dataset")
    parser.add_argument("--hq-dir", type=Path, required=True, help="Directory containing source HQ videos")
    parser.add_argument(
        "--lq-dir", type=Path,
        help="Existing aligned LQ directory (for example, the grid-based 120p clips). "
             "When omitted, lossless LQ clips are generated from HQ using --downsample-mode.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--split", type=int, nargs=3, default=None, metavar=("TRAIN", "VAL", "TEST"),
        help="Exact TRAIN VAL TEST counts. Default keeps 7 validation and 8 test clips; all others train.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--downsample-mode",
        choices=("bilinear", "grid"),
        default="bilinear",
        help=(
            "Method used to generate x4 LQ clips when --lq-dir is omitted. "
            "'grid' uses center-aligned nearest-neighbor sampling (no pixel blending); "
            "'bilinear' preserves the previous behavior."
        ),
    )
    parser.add_argument("--group-map", type=Path, help="CSV with canonical_id,session to keep gameplay sessions together")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-unpaired", action="store_true",
        help="Skip source clips without a matching canonical ID and report them instead of failing.",
    )
    parser.add_argument("--keep-audio", action="store_true", help="Keep source audio (off by default for DOVE training clips)")
    args = parser.parse_args()

    if shutil.which("ffprobe") is None or (args.lq_dir is None and shutil.which("ffmpeg") is None):
        raise RuntimeError("ffprobe must be on PATH; ffmpeg is also required when --lq-dir is omitted")
    hq_sources = collect(args.hq_dir)
    lq_sources = collect(args.lq_dir) if args.lq_dir else None
    if lq_sources is not None:
        hq_only, lq_only = sorted(hq_sources.keys() - lq_sources.keys()), sorted(lq_sources.keys() - hq_sources.keys())
        if hq_only or lq_only:
            message = f"Unpaired clips: HQ-only={hq_only}, LQ-only={lq_only}"
            if not args.allow_unpaired:
                raise ValueError(message + "; use --allow-unpaired to exclude them")
            print("WARNING: " + message)
        hq_sources = {clip_id: path for clip_id, path in hq_sources.items() if clip_id in lq_sources}

    root = args.output_root
    hq_dir = root / "videos" / "HQ"
    lq_subdir = "LQ-grid-x4" if lq_sources is not None or args.downsample_mode == "grid" else "LQ-bilinear-x4"
    lq_dir = root / "videos" / lq_subdir
    hq_dir.mkdir(parents=True, exist_ok=True)
    lq_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for clip_id, source in hq_sources.items():
        source_info = probe(source)
        if source_info["width"] % 4 or source_info["height"] % 4:
            raise ValueError(f"Source dimensions must be divisible by 4: {source} ({source_info['width']}x{source_info['height']})")
        hq_target = hq_dir / f"{clip_id}{source.suffix.lower()}"
        lq_source = lq_sources[clip_id] if lq_sources is not None else None
        lq_target = lq_dir / f"{clip_id}{lq_source.suffix.lower() if lq_source else '.mkv'}"
        if args.overwrite or not hq_target.exists():
            shutil.copy2(source, hq_target)
        if lq_source is not None and (args.overwrite or not lq_target.exists()):
            shutil.copy2(lq_source, lq_target)
        elif lq_source is None and (args.overwrite or not lq_target.exists()):
            # For an exact x4 reduction, FFmpeg's nearest-neighbor scaler uses
            # the center-aligned sample locations floor((i + 0.5) * 4), i.e.
            # source pixels 2, 6, 10, ... along each axis.  It therefore makes
            # a regular grid sample without blending neighboring pixels.
            scale_flag = "neighbor" if args.downsample_mode == "grid" else "bilinear"
            command = ["ffmpeg", "-y", "-i", str(source), "-map", "0:v:0", "-vf", f"scale={source_info['width'] // 4}:{source_info['height'] // 4}:flags={scale_flag}", "-fps_mode", "passthrough"]
            command += ["-map_metadata", "0"]
            command += ["-an"] if not args.keep_audio else ["-map", "0:a?"]
            command += ["-c:v", "ffv1", "-pix_fmt", "rgb24", str(lq_target)]
            subprocess.run(command, check=True)
        hq_info, lq_info = probe(hq_target), probe(lq_target)
        if hq_info["width"] != 4 * lq_info["width"] or hq_info["height"] != 4 * lq_info["height"]:
            raise ValueError(f"Incorrect x4 geometry for {clip_id}")
        if hq_info["fps"] != lq_info["fps"]:
            raise ValueError(f"FPS mismatch for {clip_id}: HQ={hq_info['fps']}, LQ={lq_info['fps']}")
        # Matroska/FFV1 commonly has nb_frames=N/A. Decord is the loader used by
        # training, so its count is the meaningful frame-alignment check.
        hq_frames = decode_samples(hq_target, hq_info["frames"])
        lq_frames = decode_samples(lq_target, lq_info["frames"])
        if hq_frames != lq_frames:
            raise ValueError(f"Decoded frame-count mismatch for {clip_id}: HQ={hq_frames}, LQ={lq_frames}")
        pairs.append(clip_id)

    split_counts = tuple(args.split) if args.split is not None else (len(pairs) - 15, 7, 8)
    if split_counts[0] < 1:
        raise ValueError(f"Need at least 16 clips for the default split, found {len(pairs)}; pass --split explicitly")
    splits = split_ids(sorted(pairs), split_counts, args.seed, args.group_map)
    split_dir = root / "splits"
    split_dir.mkdir(exist_ok=True)
    for name, ids in splits.items():
        hq_lines = [f"videos/HQ/{clip_id}{hq_sources[clip_id].suffix.lower()}" for clip_id in ids]
        lq_lines = [f"videos/{lq_subdir}/{clip_id}{lq_sources[clip_id].suffix.lower() if lq_sources else '.mkv'}" for clip_id in ids]
        (split_dir / f"{name}_hq.txt").write_text("\n".join(hq_lines) + "\n", encoding="utf-8")
        (split_dir / f"{name}_lq.txt").write_text("\n".join(lq_lines) + "\n", encoding="utf-8")
    print(f"Prepared {len(pairs)} validated pairs at {root}")


if __name__ == "__main__":
    main()
