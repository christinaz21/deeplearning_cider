"""Prepare DOVE data from Cyberpunk RGB MP4 + depth/motion EXR clip folders."""
import argparse
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from prepare_paired_bilinear_dataset import decode_samples, split_ids


def numeric_frames(directory: Path, prefix: str) -> list[Path]:
    frames = list(directory.glob(f"{prefix}_*.exr"))
    def number(path):
        match = re.search(r"_(\d+)$", path.stem)
        if not match:
            raise ValueError(f"Invalid frame name: {path}")
        return int(match.group(1))
    frames.sort(key=number)
    if not frames or [number(path) for path in frames] != list(range(len(frames))):
        raise ValueError(f"Expected contiguous {prefix}_0.exr, {prefix}_1.exr, ... in {directory}")
    return frames


def transcode(source, destination, width, height, flags, overwrite):
    if destination.exists() and not overwrite:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-map", "0:v:0",
                    "-vf", f"scale={width}:{height}:flags={flags}", "-fps_mode", "passthrough",
                    "-an", "-c:v", "ffv1", "-pix_fmt", "rgb24", str(destination)], check=True)


def exr_to_npy(frames, output, channels, width, height, overwrite, filters=None):
    """Save selected EXR GBRA float planes as mmap-friendly float16 arrays.

    Cyberpunk depth is EXR R (plane 2); velocity is EXR R/G (planes 2/0).
    This avoids packing float buffers into an inaccurate uint8 video.
    """
    if output.exists() and not overwrite:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npy")
    if temporary.exists():
        temporary.unlink()
    prefix = frames[0].stem.rsplit("_", 1)[0]
    pattern = str(frames[0].parent / f"{prefix}_%d.exr")
    command = ["ffmpeg", "-v", "error", "-start_number", "0", "-i", pattern,
               "-frames:v", str(len(frames)), "-vf", filters or f"scale={width}:{height}:flags=bilinear",
               "-f", "rawvideo", "-pix_fmt", "gbrapf32le", "-"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Some EXRs make ffmpeg print decode_block errors on stderr. If that pipe
    # fills and nothing reads it, ffmpeg stops forever in the middle of a clip.
    stderr_tail = bytearray()

    def drain_stderr() -> None:
        assert process.stderr is not None
        while True:
            chunk = process.stderr.read(4096)
            if not chunk:
                break
            stderr_tail.extend(chunk)
            if len(stderr_tail) > 8192:
                del stderr_tail[:-8192]

    drainer = threading.Thread(target=drain_stderr, daemon=True)
    drainer.start()
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16,
                                      shape=(len(frames), len(channels), height, width))
    frame_bytes = 4 * height * width * 4
    try:
        for index in tqdm(range(len(frames)), desc=f"  {output.parent.name}/{output.stem}", leave=False, unit="frame"):
            raw = process.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                process.kill()
                drainer.join(timeout=5)
                raise RuntimeError(stderr_tail.decode(errors="replace") or f"ffmpeg ended early at frame {index}")
            gbri = np.frombuffer(raw, dtype="<f4").reshape(4, height, width)
            array[index] = gbri[list(channels)]
    finally:
        process.stdout.close()
        del array
    returncode = process.wait()
    drainer.join()
    if returncode != 0:
        raise RuntimeError(stderr_tail.decode(errors="replace") or f"ffmpeg exited {returncode}")
    temporary.replace(output)


def write_manifest(path, values):
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def is_processed(root, clip_id, frames, width, height, include_motion):
    """A clip is reusable only when every RGB and condition output is complete."""
    hq = root / "videos/HQ" / f"{clip_id}.mkv"
    lq = root / "videos/LQ-grid-x4" / f"{clip_id}.mkv"
    depth = root / "conditions/depth" / f"{clip_id}.npy"
    required = (hq, lq, depth)
    motion = root / "conditions/motion" / f"{clip_id}.npy"
    if include_motion:
        required = required + (motion,)
    if not all(path.exists() for path in required):
        return False
    try:
        depth_array = np.load(depth, mmap_mode="r")
        motion_array = np.load(motion, mmap_mode="r") if include_motion else None
        lq_complete = depth_array.shape == (frames, 1, height, width) and (not include_motion or motion_array.shape == (frames, 2, height, width))
        # Compatibility with arrays produced by the first formatter revision.
        # The dataset applies the same center-aligned grid sampling at load time.
        legacy_hr_complete = depth_array.shape == (frames, 1, height * 4, width * 4) and (not include_motion or motion_array.shape == (frames, 2, height * 4, width * 4))
        return lq_complete or legacy_hr_complete
    except (OSError, ValueError):
        return False


def clip_timestamp_folder(clip_id: str) -> str:
    """``xess_2026-07-31-16-11-39_2560x1440_rgb`` -> ``2026-07-31_16-11-39``."""
    match = re.search(r"(\d{4}-\d{2}-\d{2})-(\d{2}-\d{2}-\d{2})", clip_id)
    if not match:
        raise ValueError(f"Clip id has no timestamp: {clip_id}")
    return f"{match.group(1)}_{match.group(2)}"


def depth_frames_from_archive(archive: Path, scratch: Path) -> list[Path]:
    """Unpack ``depth.zip`` and return contiguous ``depth_*.exr`` paths."""
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    shutil.unpack_archive(archive, scratch)
    matches = list(scratch.rglob("depth_0.exr"))
    if len(matches) != 1:
        raise ValueError(f"Expected one depth_0.exr inside {archive}, found {len(matches)}")
    return numeric_frames(matches[0].parent, "depth")


def locate_depth_frames(source_root: Path, clip_id: str, scratch: Path) -> list[Path]:
    """Find depth frames for one training clip.

    Accepts either the old per-clip layout (``<clip>/depth/depth_*.exr``) or
    the shared-drive layout (``<YYYY-MM-DD_HH-MM-SS>/depth.zip``).
    """
    extracted = source_root / clip_id / "depth"
    if extracted.is_dir() and (extracted / "depth_0.exr").is_file():
        return numeric_frames(extracted, "depth")
    capture = source_root / clip_timestamp_folder(clip_id)
    loose = capture / "depth"
    if loose.is_dir() and (loose / "depth_0.exr").is_file():
        return numeric_frames(loose, "depth")
    archive = capture / "depth.zip"
    if archive.is_file():
        return depth_frames_from_archive(archive, scratch)
    raise FileNotFoundError(
        f"No depth for {clip_id}. Looked for {extracted / 'depth_0.exr'} and {archive}"
    )


def export_hr_depth(args) -> None:
    """Write 848x480 depth arrays beside the existing 120p ones.

    RGB, the low-resolution depth, and the train/val/test split stay as they
    are. New files are ``conditions/depth_hr/<clip>.npy`` and
    ``splits/<split>_depth_hr.txt``. ``--clips-dir`` is the shared-drive folder
    of timestamped captures, each containing ``depth.zip``.
    """
    root = args.output_root
    filters = f"scale={args.hr_width}:{args.hr_height}:flags=bilinear"
    split_ids: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        manifest = root / "splits" / f"{split}_depth.txt"
        if not manifest.is_file():
            raise FileNotFoundError(f"Existing depth manifest is required: {manifest}")
        ids = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                ids.append(Path(line).stem)
        split_ids[split] = ids
    out_dir = root / "conditions/depth_hr"
    scratch_root = root / "_depth_hr_scratch"
    exported = 0
    try:
        for clip_id in tqdm([clip_id for ids in split_ids.values() for clip_id in ids], desc="HR depth", unit="clip"):
            destination = out_dir / f"{clip_id}.npy"
            if destination.exists() and not args.overwrite:
                array = np.load(destination, mmap_mode="r")
                if array.shape[1:] != (1, args.hr_height, args.hr_width):
                    raise ValueError(
                        f"Existing HR depth has shape {array.shape}, expected "
                        f"(1, {args.hr_height}, {args.hr_width}): {destination}"
                    )
                continue
            scratch = scratch_root / clip_id
            depth = locate_depth_frames(args.clips_dir, clip_id, scratch)
            lowres = root / "conditions/depth" / f"{clip_id}.npy"
            if lowres.is_file() and len(depth) != np.load(lowres, mmap_mode="r").shape[0]:
                raise ValueError(f"EXR frame count {len(depth)} does not match {lowres}")
            exr_to_npy(depth, destination, (2,), args.hr_width, args.hr_height, True, filters)
            if scratch.exists():
                shutil.rmtree(scratch)
            exported += 1
    finally:
        if scratch_root.exists() and not any(scratch_root.iterdir()):
            scratch_root.rmdir()
    for split, ids in split_ids.items():
        write_manifest(root / "splits" / f"{split}_depth_hr.txt", [f"conditions/depth_hr/{clip_id}.npy" for clip_id in ids])
    print(f"Wrote HR depth {args.hr_width}x{args.hr_height} for {sum(len(ids) for ids in split_ids.values())} clips ({exported} newly encoded)")
    print("Keep the existing depth_scale. These arrays use the same EXR units as the 120p files.")


def main():
    parser = argparse.ArgumentParser(description="Format Cyberpunk EXR-buffer clip folders for DOVE")
    parser.add_argument("--clips-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--hr-width", type=int, default=848)
    parser.add_argument("--hr-height", type=int, default=480)
    parser.add_argument("--split", type=int, nargs=3, default=None, metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Fail on an incomplete clip instead of skipping it.")
    parser.add_argument("--depth-only", action="store_true", help="Prepare RGB+depth only; do not require or write motion buffers.")
    parser.add_argument("--hr-depth-only", action="store_true", help="Export bilinear 848x480 depth from depth.zip or depth/*.exr next to the existing 120p depth. Does not rewrite RGB.")
    parser.add_argument("--stats-frames", type=int, default=8, help="Frames sampled per prepared clip for normalization statistics.")
    args = parser.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")
    if args.hr_depth_only:
        export_hr_depth(args)
        return
    if args.hr_width % 16 or args.hr_height % 16:
        raise ValueError("HR dimensions must be divisible by 16")
    clips = [path for path in sorted(args.clips_dir.iterdir()) if path.is_dir()]
    if not clips:
        raise ValueError(f"No clip directories under {args.clips_dir}")
    root, prepared = args.output_root, []
    lq_width, lq_height = args.hr_width // 4, args.hr_height // 4
    skipped = []
    for clip in tqdm(clips, desc="Clips", unit="clip"):
        clip_id = clip.name
        try:
            rgb = clip / f"{clip_id}.mp4"
            if not rgb.exists():
                raise ValueError(f"Missing RGB video: {rgb}")
            rgb_frames = decode_samples(rgb)
            if is_processed(root, clip_id, rgb_frames, lq_width, lq_height, not args.depth_only) and not args.overwrite:
                prepared.append(clip_id)
                continue
            depth = numeric_frames(clip / "depth", "depth")
            motion = numeric_frames(clip / "motion_vectors", "velocity") if not args.depth_only else None
            if len(depth) != rgb_frames or (motion is not None and len(motion) != rgb_frames):
                raise ValueError(f"Frame mismatch: RGB={rgb_frames}, depth={len(depth)}, motion={len(motion) if motion is not None else 'disabled'}")
            hq, lq = root / "videos/HQ" / f"{clip_id}.mkv", root / "videos/LQ-grid-x4" / f"{clip_id}.mkv"
            transcode(rgb, hq, args.hr_width, args.hr_height, "bilinear", args.overwrite)
            transcode(hq, lq, lq_width, lq_height, "neighbor", args.overwrite)
            # This branch is reached only for an incomplete clip. Rebuild both
            # condition files atomically; fully complete clips were continued
            # above and are never rewritten on a normal rerun.
            # Match RGB exactly: bilinear 480p intermediate, then x4 grid
            # sampling to LQ. The encoders later downsample 120p to the latent.
            grid_filters = f"scale={args.hr_width}:{args.hr_height}:flags=bilinear,scale={lq_width}:{lq_height}:flags=neighbor"
            exr_to_npy(depth, root / "conditions/depth" / f"{clip_id}.npy", (2,), lq_width, lq_height, True, grid_filters)
            if motion is not None:
                exr_to_npy(motion, root / "conditions/motion" / f"{clip_id}.npy", (2, 0), lq_width, lq_height, True, grid_filters)
            if decode_samples(hq) != rgb_frames or decode_samples(lq) != rgb_frames:
                raise ValueError("RGB output frame mismatch")
            prepared.append(clip_id)
        except (OSError, RuntimeError, ValueError) as error:
            if args.strict:
                raise
            skipped.append((clip_id, str(error)))
            tqdm.write(f"Skipping incomplete clip {clip_id}: {error}")
    counts = tuple(args.split) if args.split else (len(prepared) - 15, 7, 8)
    if sum(counts) != len(prepared) or counts[0] < 1:
        raise ValueError("Split must cover all clips and include training clips")
    split_dir = root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, ids in split_ids(prepared, counts, args.seed, None).items():
        write_manifest(split_dir / f"{split}_hq.txt", [f"videos/HQ/{key}.mkv" for key in ids])
        write_manifest(split_dir / f"{split}_lq.txt", [f"videos/LQ-grid-x4/{key}.mkv" for key in ids])
        write_manifest(split_dir / f"{split}_depth.txt", [f"conditions/depth/{key}.npy" for key in ids])
        if not args.depth_only:
            write_manifest(split_dir / f"{split}_motion.txt", [f"conditions/motion/{key}.npy" for key in ids])
    (root / "skipped_clips.txt").write_text("\n".join(f"{clip_id}\t{reason}" for clip_id, reason in skipped) + ("\n" if skipped else ""), encoding="utf-8")
    # Estimate stable global normalization scales without loading every float.
    depth_values, motion_values = [], []
    for clip_id in prepared:
        depth = np.load(root / "conditions/depth" / f"{clip_id}.npy", mmap_mode="r")
        motion = np.load(root / "conditions/motion" / f"{clip_id}.npy", mmap_mode="r") if not args.depth_only else None
        if depth.shape[-2:] == (args.hr_height, args.hr_width):
            depth = depth[:, :, 2::4, 2::4]
            if motion is not None:
                motion = motion[:, :, 2::4, 2::4]
        indices = np.linspace(0, depth.shape[0] - 1, min(args.stats_frames, depth.shape[0]), dtype=int)
        depth_values.append(np.asarray(depth[indices]).reshape(-1))
        if motion is not None:
            motion_values.append(np.abs(np.asarray(motion[indices])).reshape(-1))
    depth_values = np.concatenate(depth_values)
    stats = {
        "depth_scale_p99_5": float(np.percentile(depth_values[np.isfinite(depth_values)], 99.5)),
        "motion_scale_abs_p99_5": float(np.percentile(np.concatenate(motion_values)[np.isfinite(np.concatenate(motion_values))], 99.5)) if motion_values else None,
        "sampled_frames_per_clip": args.stats_frames,
    }
    (root / "conditioning_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(prepared)} clips: RGB {args.hr_width}x{args.hr_height}, LR {lq_width}x{lq_height}; skipped {len(skipped)}")
    print(f"Recommended --depth_scale {stats['depth_scale_p99_5']:.6g}")
    if stats["motion_scale_abs_p99_5"] is not None:
        print(f"Recommended --motion_scale {stats['motion_scale_abs_p99_5']:.6g}")


if __name__ == "__main__":
    main()
