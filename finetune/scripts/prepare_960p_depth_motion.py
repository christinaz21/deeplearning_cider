# Public release: replaced machine-specific paths with portable defaults.
"""Build 120p depth and nearest velocity for the 120p→960p dataset.

These are the low-resolution maps used by the 60p depth+velocity model,
placed on this dataset's 212x120 grid. Depth is bilinear to 1696x960, then
the same 8x8 centers as the RGB LQ clips. Velocity copies one native pixel:
nearest to 1696x960, then those same centers.

Example archive directory:

  D:\\data\\cyberpunkcompressed
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np


DRIVE_ROOT = (
    r"D:\data\cyberpunkcompressed"
)
POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
HR_WIDTH, HR_HEIGHT = 1696, 960
LQ_WIDTH, LQ_HEIGHT = 212, 120


def clip_folder(stem: str) -> str:
    body = stem.removeprefix("xess_").removesuffix("_2560x1440_rgb")
    parts = body.split("-")
    if len(parts) != 6:
        raise ValueError(f"Unexpected clip id: {stem}")
    return f"{parts[0]}-{parts[1]}-{parts[2]}_{parts[3]}-{parts[4]}-{parts[5]}"


def wsl_unc(path: Path) -> str:
    resolved = path.resolve()
    suffix = resolved.as_posix().removeprefix("/")
    return "\\\\wsl.localhost\\Ubuntu\\" + suffix.replace("/", "\\")


def copy_zip(folder: str, zip_name: str, destination: Path) -> None:
    source = DRIVE_ROOT + "\\" + folder + "\\" + zip_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    command = (
        "$ErrorActionPreference='Stop'; Copy-Item -LiteralPath '"
        + source.replace("'", "''")
        + "' -Destination '"
        + wsl_unc(destination).replace("'", "''")
        + "'"
    )
    last_error = ""
    for attempt in range(1, 4):
        result = subprocess.run(
            [POWERSHELL, "-NoProfile", "-Command", command],
            text=True,
            capture_output=True,
        )
        if result.returncode == 0 and destination.is_file() and destination.stat().st_size >= 1000:
            return
        last_error = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        if destination.exists():
            destination.unlink()
        if attempt < 3:
            subprocess.run(["sleep", str(5 * attempt)], check=False)
    raise RuntimeError(f"Drive copy failed for {folder}/{zip_name}: {last_error}")


def extract_sequence(archive: Path, scratch: Path, prefix: str) -> int:
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    with zipfile.ZipFile(archive) as handle:
        frames = []
        for name in handle.namelist():
            stem = Path(name).stem
            if stem.startswith(prefix + "_"):
                frames.append(int(stem.rsplit("_", 1)[1]))
        frames.sort()
        if frames != list(range(len(frames))):
            expected = set(range(frames[-1] + 1)) if frames else set()
            missing = sorted(expected - set(frames))[:8]
            raise ValueError(
                f"{archive.name} {prefix} frames are not contiguous: "
                f"count={len(frames)} first_missing={missing}"
            )
        handle.extractall(scratch)
    return len(frames)


def encode_planes(
    scratch: Path,
    prefix: str,
    frames: int,
    channels: tuple[int, ...],
    filters: str,
) -> np.ndarray:
    pattern = str(scratch / f"{prefix}_%d.exr")
    command = [
        "ffmpeg", "-v", "error", "-start_number", "0", "-i", pattern,
        "-frames:v", str(frames), "-vf", filters,
        "-f", "rawvideo", "-pix_fmt", "gbrapf32le", "-",
    ]
    raw = subprocess.check_output(command, stderr=subprocess.DEVNULL)
    frame_bytes = 4 * LQ_HEIGHT * LQ_WIDTH * 4
    if len(raw) != frame_bytes * frames:
        raise RuntimeError(f"ffmpeg wrote {len(raw)} bytes, expected {frame_bytes * frames}")
    gbri = np.frombuffer(raw, dtype="<f4").reshape(frames, 4, LQ_HEIGHT, LQ_WIDTH)
    return np.ascontiguousarray(gbri[:, list(channels)]).astype(np.float16)


def save_array(array: np.ndarray, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npy")
    if temporary.exists():
        temporary.unlink()
    np.save(temporary, array)
    temporary.replace(output)


def read_manifest(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def write_manifest(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")


def existing_ok(path: Path, channels: int, frames: int) -> bool:
    if not path.is_file():
        return False
    array = np.load(path, mmap_mode="r")
    return array.shape == (frames, channels, LQ_HEIGHT, LQ_WIDTH)


def hq_frames(path: Path) -> int:
    import decord

    reader = decord.VideoReader(str(path))
    count = len(reader)
    del reader
    return count


def percentile_scale(directory: Path, stats_frames: int, absolute: bool) -> float:
    values = []
    for path in sorted(directory.glob("*.npy")):
        array = np.load(path, mmap_mode="r")
        indices = np.linspace(0, array.shape[0] - 1, min(stats_frames, array.shape[0]), dtype=int)
        sample = np.asarray(array[indices], dtype=np.float32).reshape(-1)
        values.append(np.abs(sample) if absolute else sample)
    stacked = np.concatenate(values)
    finite = stacked[np.isfinite(stacked)]
    return float(np.percentile(finite, 99.5))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 120p depth and nearest velocity for the 960p dataset")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stats-frames", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    output_root = args.output_root
    depth_dir = output_root / "conditions" / "depth"
    motion_dir = output_root / "conditions" / "motion_nn"
    scratch_root = output_root / "_condition_scratch"
    hq_dir = output_root / "videos" / "HQ"
    stems = sorted(path.stem for path in hq_dir.glob("*.mkv"))
    if args.limit:
        stems = stems[: args.limit]
    depth_filters = f"scale={HR_WIDTH}:{HR_HEIGHT}:flags=bilinear,scale={LQ_WIDTH}:{LQ_HEIGHT}:flags=neighbor"
    motion_filters = f"scale={HR_WIDTH}:{HR_HEIGHT}:flags=neighbor,scale={LQ_WIDTH}:{LQ_HEIGHT}:flags=neighbor"
    depth_ready: set[str] = set()
    motion_ready: set[str] = set()
    failed: list[str] = []
    for index, stem in enumerate(stems, start=1):
        hq = hq_dir / f"{stem}.mkv"
        frames = hq_frames(hq)
        depth_out = depth_dir / f"{stem}.npy"
        motion_out = motion_dir / f"{stem}.npy"
        need_depth = not existing_ok(depth_out, 1, frames)
        need_motion = not existing_ok(motion_out, 2, frames)
        if not need_depth and not need_motion:
            depth_ready.add(stem)
            motion_ready.add(stem)
            print(f"[{index}/{len(stems)}] skip {stem}", flush=True)
            continue
        folder = clip_folder(stem)
        clip_scratch = scratch_root / stem
        print(f"[{index}/{len(stems)}] {stem}", flush=True)
        try:
            if need_depth:
                archive = clip_scratch / "depth.zip"
                frames_dir = clip_scratch / "depth_frames"
                copy_zip(folder, "depth.zip", archive)
                depth_frames = extract_sequence(archive, frames_dir, "depth")
                archive.unlink(missing_ok=True)
                if depth_frames != frames:
                    raise ValueError(f"{stem} has {depth_frames} depth frames, HQ has {frames}")
                depth = encode_planes(frames_dir, "depth", depth_frames, (2,), depth_filters)
                shutil.rmtree(frames_dir, ignore_errors=True)
                if depth.shape != (frames, 1, LQ_HEIGHT, LQ_WIDTH):
                    raise ValueError(f"Unexpected depth shape {depth.shape}")
                save_array(depth, depth_out)
            if need_motion:
                archive = clip_scratch / "velocity.zip"
                frames_dir = clip_scratch / "velocity_frames"
                copy_zip(folder, "velocity.zip", archive)
                motion_frames = extract_sequence(archive, frames_dir, "velocity")
                archive.unlink(missing_ok=True)
                if motion_frames != frames:
                    raise ValueError(f"{stem} has {motion_frames} velocity frames, HQ has {frames}")
                motion = encode_planes(frames_dir, "velocity", motion_frames, (2, 0), motion_filters)
                shutil.rmtree(frames_dir, ignore_errors=True)
                if motion.shape != (frames, 2, LQ_HEIGHT, LQ_WIDTH):
                    raise ValueError(f"Unexpected motion shape {motion.shape}")
                save_array(motion, motion_out)
            depth_ready.add(stem)
            motion_ready.add(stem)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
            failed.append(f"{stem}\t{error}")
            print(f"  failed {stem}: {error}", flush=True)
            if depth_out.exists() and not existing_ok(depth_out, 1, frames):
                depth_out.unlink()
            if motion_out.exists() and not existing_ok(motion_out, 2, frames):
                motion_out.unlink()
        finally:
            if clip_scratch.exists():
                shutil.rmtree(clip_scratch, ignore_errors=True)

    ready = depth_ready & motion_ready
    if not ready:
        raise RuntimeError("No clips have both depth and velocity")
    split_dir = output_root / "splits"
    for split in ("train", "val", "test"):
        hq_lines = read_manifest(split_dir / f"{split}_hq.txt")
        lq_lines = read_manifest(split_dir / f"{split}_lq.txt")
        lq_by_stem = {Path(line).stem: line for line in lq_lines}
        kept_hq, kept_lq, depth_lines, motion_lines = [], [], [], []
        for hq_line in hq_lines:
            stem = Path(hq_line).stem
            if stem not in ready:
                continue
            kept_hq.append(hq_line)
            kept_lq.append(lq_by_stem[stem])
            depth_lines.append(f"conditions/depth/{stem}.npy")
            motion_lines.append(f"conditions/motion_nn/{stem}.npy")
        write_manifest(split_dir / f"{split}_hq_motion.txt", kept_hq)
        write_manifest(split_dir / f"{split}_lq_motion.txt", kept_lq)
        write_manifest(split_dir / f"{split}_depth_with_motion.txt", depth_lines)
        write_manifest(split_dir / f"{split}_motion_nn.txt", motion_lines)
    write_manifest(split_dir / "depth_motion_missing.txt", failed)

    depth_scale = percentile_scale(depth_dir, args.stats_frames, absolute=False)
    motion_scale = percentile_scale(motion_dir, args.stats_frames, absolute=True)
    stats_path = output_root / "conditioning_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    stats.update({
        "depth_scale_p99_5": depth_scale,
        "motion_nn_scale_abs_p99_5": motion_scale,
        "depth": "bilinear 1696x960 then 8x8 neighbor centers; same EXR units as the 480p depth",
        "motion_nn": "nearest 1696x960 then 8x8 neighbor centers; values are a fraction of the frame",
        "condition_lq_width": LQ_WIDTH,
        "condition_lq_height": LQ_HEIGHT,
        "condition_clips": len(ready),
    })
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(ready)} / {len(stems)} paired clips. "
        f"depth_scale_p99_5={depth_scale:.6g} motion_nn_scale_abs_p99_5={motion_scale:.6g}"
    )
    if failed:
        print(f"Failed {len(failed)} clips. See splits/depth_motion_missing.txt")


if __name__ == "__main__":
    main()
