# Public release: replaced machine-specific paths with portable defaults.
"""Sample 60p velocity from the Cyberpunk velocity.zip archives.

``--sampling neighbor`` (the default) copies one native pixel: nearest-neighbor
to 848x480, then the same 8x8 centers as the RGB grid. Values stay a fraction
of the frame. Source-pixel buffers, whose magnitudes exceed 1, are divided by
the EXR width and height first.

``--sampling bilinear`` is the older path and can still rebuild ``conditions/motion``.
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


def copy_zip(folder: str, destination: Path) -> None:
    source = DRIVE_ROOT + "\\" + folder + "\\velocity.zip"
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
    raise RuntimeError(f"Drive copy failed for {folder}: {last_error}")


def extract_velocity(archive: Path, scratch: Path) -> int:
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
        frames = []
        for name in names:
            stem = Path(name).stem
            if not stem.startswith("velocity_"):
                continue
            frames.append(int(stem.rsplit("_", 1)[1]))
        frames.sort()
        if frames != list(range(len(frames))):
            expected = set(range(frames[-1] + 1)) if frames else set()
            missing = sorted(expected - set(frames))[:8]
            raise ValueError(
                f"{archive} velocity frames are not contiguous: count={len(frames)} "
                f"first_missing={missing}"
            )
        handle.extractall(scratch)
    return len(frames)


def probe_exr_size(path: Path) -> tuple[int, int]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
    ]
    width, height = subprocess.check_output(command, text=True).strip().split("x")
    return int(width), int(height)


def scale_velocity(
    scratch: Path,
    frames: int,
    width: int,
    height: int,
    sampling: str,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return float32 ``[F,2,H,W]`` and the native EXR size.

    ``neighbor`` copies one source pixel: nearest to 848x480, then the same
    8x8 centers as the RGB grid. ``bilinear`` is the previous mix-then-center path.
    """
    if (width, height) == (848, 480):
        resample = "neighbor" if sampling == "neighbor" else "bilinear"
        filters = f"scale=848:480:flags={resample}"
    elif sampling == "neighbor":
        filters = f"scale=848:480:flags=neighbor,scale={width}:{height}:flags=neighbor"
    elif sampling == "bilinear":
        filters = f"scale=848:480:flags=bilinear,scale={width}:{height}:flags=neighbor"
    else:
        raise ValueError(f"Unknown sampling {sampling}")
    pattern = str(scratch / "velocity_%d.exr")
    native_width, native_height = probe_exr_size(scratch / "velocity_0.exr")
    command = [
        "ffmpeg", "-v", "error", "-start_number", "0", "-i", pattern,
        "-frames:v", str(frames),
        "-vf", filters,
        "-f", "rawvideo", "-pix_fmt", "gbrapf32le", "-",
    ]
    raw = subprocess.check_output(command)
    frame_bytes = 4 * height * width * 4
    expected = frame_bytes * frames
    if len(raw) != expected:
        raise RuntimeError(f"ffmpeg wrote {len(raw)} bytes, expected {expected}")
    gbri = np.frombuffer(raw, dtype="<f4").reshape(frames, 4, height, width)
    # Cyberpunk velocity is EXR R/G, which are planes 2 and 0 of gbrapf32le.
    return np.ascontiguousarray(gbri[:, [2, 0]]), (native_width, native_height)


def as_frame_fraction(raw: np.ndarray, native_size: tuple[int, int], pixel_unit: bool) -> np.ndarray:
    """Store velocity as a fraction of the frame, not source pixels.

    EXR values already below 1 are a fraction of the source frame, which is
    the same fraction of the 848x480 canvas. Larger values are source-pixel
    displacements and are divided by the EXR width and height.
    """
    values = np.array(raw, dtype=np.float32, copy=True)
    if pixel_unit:
        native_width, native_height = native_size
        values[:, 0] /= native_width
        values[:, 1] /= native_height
    return values.astype(np.float16)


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
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def update_stats(
    output_root: Path,
    motion_dir: Path,
    stats_frames: int,
    dirname: str,
    native_size: tuple[int, int] | None,
    pixel_unit: bool,
) -> float:
    values = []
    for path in sorted(motion_dir.glob("*.npy")):
        array = np.load(path, mmap_mode="r")
        indices = np.linspace(0, array.shape[0] - 1, min(stats_frames, array.shape[0]), dtype=int)
        values.append(np.abs(np.asarray(array[indices], dtype=np.float32)).reshape(-1))
    stacked = np.concatenate(values)
    stacked = stacked[np.isfinite(stacked)]
    scale = float(np.percentile(stacked, 99.5))
    stats_path = output_root / "conditioning_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    if dirname == "motion":
        stats["motion_scale_abs_p99_5"] = scale
        stats["motion"] = "x8 center sample of bilinear 848x480 velocity; source is velocity.zip"
    elif dirname == "motion_nn":
        stats["motion_nn_scale_abs_p99_5"] = scale
        stats["motion_nn"] = (
            "nearest sample of the native EXR at the 848x480 centers, then the 8x8 RGB centers; "
            "values are a fraction of the frame"
        )
        stats["motion_nn_pixel_unit"] = pixel_unit
        if native_size is not None:
            stats["motion_nn_native_width"] = native_size[0]
            stats["motion_nn_native_height"] = native_size[1]
    else:
        stats[f"{dirname}_scale_abs_p99_5"] = scale
        stats[dirname] = (
            "nearest sample of the native EXR onto this grid; values are a fraction of the frame"
        )
        stats[f"{dirname}_pixel_unit"] = pixel_unit
        if native_size is not None:
            stats[f"{dirname}_native_width"] = native_size[0]
            stats[f"{dirname}_native_height"] = native_size[1]
    stats["sampled_frames_per_clip"] = stats_frames
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return scale


def write_split_manifests(output_root: Path, ready: set[str], dirname: str) -> None:
    split_dir = output_root / "splits"
    for split in ("train", "val", "test"):
        paired = split_dir / f"{split}_hq_motion.txt"
        hq_lines = read_manifest(paired if paired.is_file() else split_dir / f"{split}_hq.txt")
        lq_name = f"{split}_lq_motion.txt" if paired.is_file() else f"{split}_lq.txt"
        lq_lines = read_manifest(split_dir / lq_name) if (split_dir / lq_name).is_file() else hq_lines
        kept_hq, kept_lq, motion = [], [], []
        lq_by_stem = {Path(line).stem: line for line in lq_lines}
        for hq_line in hq_lines:
            stem = Path(hq_line).stem
            if stem not in ready:
                continue
            kept_hq.append(hq_line)
            kept_lq.append(lq_by_stem.get(stem, hq_line))
            motion.append(f"conditions/{dirname}/{stem}.npy")
        if dirname == "motion":
            write_manifest(split_dir / f"{split}_motion.txt", motion)
            write_manifest(split_dir / f"{split}_hq_motion.txt", kept_hq)
            write_manifest(split_dir / f"{split}_lq_motion.txt", kept_lq)
        else:
            write_manifest(split_dir / f"{split}_{dirname}.txt", motion)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 60p velocity arrays from Drive velocity.zip files")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--x4-motion-dir", type=Path, required=True)
    parser.add_argument("--stats-frames", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dirname", default="motion_nn", help="Condition directory name under conditions/")
    parser.add_argument("--sampling", choices=("neighbor", "bilinear"), default="neighbor")
    parser.add_argument("--width", type=int, default=106)
    parser.add_argument("--height", type=int, default=60)
    args = parser.parse_args()
    output_root = args.output_root
    motion_dir = output_root / "conditions" / args.dirname
    scratch_root = output_root / "_motion_scratch"
    hq_dir = output_root / "videos" / "HQ"
    stems = sorted(path.stem for path in hq_dir.glob("*.mkv"))
    if args.limit:
        stems = stems[: args.limit]
    verified = False
    ready: set[str] = set()
    failed: list[str] = []
    native_size: tuple[int, int] | None = None
    pixel_unit: bool | None = None
    for index, stem in enumerate(stems, start=1):
        destination = motion_dir / f"{stem}.npy"
        reference = args.x4_motion_dir / f"{stem}.npy"
        if destination.is_file():
            array = np.load(destination, mmap_mode="r")
            frame_ok = not reference.is_file() or array.shape[0] == np.load(reference, mmap_mode="r").shape[0]
            if array.shape[1:] == (2, args.height, args.width) and frame_ok:
                ready.add(stem)
                print(f"[{index}/{len(stems)}] skip {stem}", flush=True)
                continue
        folder = clip_folder(stem)
        clip_scratch = scratch_root / stem
        archive = clip_scratch / "velocity.zip"
        frames_dir = clip_scratch / "frames"
        print(f"[{index}/{len(stems)}] {stem}", flush=True)
        try:
            try:
                copy_zip(folder, archive)
                frames = extract_velocity(archive, frames_dir)
                if reference.is_file():
                    expected = int(np.load(reference, mmap_mode="r").shape[0])
                    if frames != expected:
                        raise ValueError(f"{stem} has {frames} velocity frames, x4 motion has {expected}")
                if not verified and reference.is_file() and args.sampling == "bilinear":
                    x4, _ = scale_velocity(frames_dir, frames, 212, 120, args.sampling)
                    saved = np.load(reference)
                    if x4.shape != saved.shape or not np.array_equal(x4.astype(np.float16), saved):
                        raise ValueError(f"{stem} x4 resample does not match the saved velocity array")
                    verified = True
                    print(f"  x4 check matched {stem}", flush=True)
                raw, this_native = scale_velocity(frames_dir, frames, args.width, args.height, args.sampling)
                sample = np.abs(raw[np.linspace(0, frames - 1, min(8, frames), dtype=int)])
                this_p995 = float(np.percentile(sample, 99.5))
                this_pixel_unit = this_p995 > 1.0
                if pixel_unit is None:
                    pixel_unit = this_pixel_unit
                    native_size = this_native
                    print(
                        f"  native {this_native[0]}x{this_native[1]}, "
                        f"p99.5 {this_p995:.6g}, pixel_unit={pixel_unit}",
                        flush=True,
                    )
                elif this_pixel_unit != pixel_unit:
                    raise ValueError(
                        f"{stem} velocity unit disagrees with the first clip "
                        f"(p99.5 {this_p995:.6g}, pixel_unit={this_pixel_unit})"
                    )
                array = as_frame_fraction(raw, this_native, pixel_unit)
                if array.shape != (frames, 2, args.height, args.width):
                    raise ValueError(f"Unexpected motion shape {array.shape}")
                save_array(array, destination)
                ready.add(stem)
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
                failed.append(f"{stem}\t{error}")
                print(f"  failed {stem}: {error}", flush=True)
        finally:
            if clip_scratch.exists():
                shutil.rmtree(clip_scratch, ignore_errors=True)
    if not ready:
        raise RuntimeError("No velocity arrays were written")
    scale = update_stats(output_root, motion_dir, args.stats_frames, args.dirname, native_size, bool(pixel_unit))
    write_split_manifests(output_root, ready, args.dirname)
    missing_name = "motion_missing.txt" if args.dirname == "motion" else f"{args.dirname}_missing.txt"
    (output_root / "splits" / missing_name).write_text(
        ("\n".join(failed) + "\n") if failed else "", encoding="utf-8"
    )
    print(f"Wrote {len(ready)} / {len(stems)} {args.dirname} arrays. scale_abs_p99_5={scale:.6g}")
    if failed:
        print(f"Failed {len(failed)} clips. See splits/{missing_name}")


if __name__ == "__main__":
    main()
