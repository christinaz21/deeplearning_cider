# Public release: replaced machine-specific paths with portable defaults.
"""Build a 120p→960p (x8) RGB paired dataset from native 2560x1440 MP4s.

HQ is bilinear 1696x960 (2x the existing 848x480 grid aspect). LQ is FFmpeg
neighbor sampling of that HQ, which takes the center of each 8x8 block
(pixels 4, 12, 20, ...). Train/val/test stems are copied from an existing
480p DOVE split so comparisons stay on the same clips.

Native sources live on the Google Drive mirror:

  D:\\data\\out\\out

Example:
  python finetune/scripts/prepare_960p_from_native_rgb.py \
    --split-root ./data/dove_conditioned_480p_grid \
    --output-root ./data/dove_conditioned_960p_grid_x8
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
DRIVE_RGB_DIR = (
    r"D:\data\out\out"
)


def read_manifest(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def write_manifest(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")


def wsl_unc(path: Path) -> str:
    resolved = path.resolve()
    suffix = resolved.as_posix().removeprefix("/")
    return "\\\\wsl.localhost\\Ubuntu\\" + suffix.replace("/", "\\")


def copy_native_mp4(stem: str, destination: Path) -> None:
    source = DRIVE_RGB_DIR + "\\" + stem + ".mp4"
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
    raise RuntimeError(f"Drive copy failed for {stem}: {last_error}")


def probe_size(path: Path) -> tuple[int, int]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path),
    ]
    width, height = subprocess.check_output(command, text=True).strip().split("x")
    return int(width), int(height)


def decode_frame_count(path: Path) -> int:
    import decord

    reader = decord.VideoReader(str(path))
    count = len(reader)
    del reader
    return count


def encode_hq(source: Path, destination: Path, width: int, height: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.mkv")
    if temporary.exists():
        temporary.unlink()
    command = [
        "ffmpeg", "-y", "-v", "error", "-i", str(source), "-map", "0:v:0",
        "-vf", f"scale={width}:{height}:flags=bilinear", "-fps_mode", "passthrough",
        "-an", "-c:v", "ffv1", "-pix_fmt", "rgb24", str(temporary),
    ]
    subprocess.run(command, check=True)
    temporary.replace(destination)


def encode_lq(hq: Path, destination: Path, width: int, height: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.mkv")
    if temporary.exists():
        temporary.unlink()
    command = [
        "ffmpeg", "-y", "-v", "error", "-i", str(hq), "-map", "0:v:0",
        "-vf", f"scale={width}:{height}:flags=neighbor", "-fps_mode", "passthrough",
        "-an", "-c:v", "ffv1", "-pix_fmt", "rgb24", str(temporary),
    ]
    subprocess.run(command, check=True)
    temporary.replace(destination)


def neighbor_index(length: int, scale: int):
    import numpy as np

    if length % scale:
        raise ValueError(f"{length} is not divisible by {scale}")
    return np.floor((np.arange(length // scale) + 0.5) * scale).astype(np.int64)


def read_rgb_frame(path: Path, width: int, height: int):
    import numpy as np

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


def assert_neighbor_rgb(hq: Path, lq: Path, scale: int) -> None:
    """Confirm LQ is the xN center lattice. Swscale can differ by 1 on a few pixels."""
    import numpy as np

    hq_w, hq_h = probe_size(hq)
    lq_w, lq_h = probe_size(lq)
    hq_frame = read_rgb_frame(hq, hq_w, hq_h)
    lq_frame = read_rgb_frame(lq, lq_w, lq_h)
    ys, xs = neighbor_index(hq_h, scale), neighbor_index(hq_w, scale)
    sampled = hq_frame[ys[:, None], xs[None, :], :]
    if sampled.shape != lq_frame.shape:
        raise ValueError(f"Neighbor sample shape {sampled.shape} != LQ {lq_frame.shape} for {hq.name}")
    diff = np.abs(sampled.astype(np.int16) - lq_frame.astype(np.int16))
    if int(diff.max()) > 1 or float((diff > 0).any(axis=-1).mean()) > 1e-3:
        raise ValueError(
            f"FFmpeg neighbor downsample does not match center sampling for {hq.name} "
            f"(max_abs={int(diff.max())}, frac={(diff > 0).any(axis=-1).mean():.3g})"
        )


def split_ids(split_root: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        manifest = split_root / "splits" / f"{split}_hq.txt"
        ids = [Path(line).stem for line in read_manifest(manifest)]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate clip ids in {manifest}")
        out[split] = ids
    all_ids = [clip_id for ids in out.values() for clip_id in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("A clip appears in more than one split")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 120p→960p x8 RGB pairs from native Drive MP4s")
    parser.add_argument("--split-root", type=Path, required=True, help="Existing 480p dataset whose splits to reuse")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--hr-width", type=int, default=1696)
    parser.add_argument("--hr-height", type=int, default=960)
    parser.add_argument("--scale", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.scale < 2 or args.scale % 2:
        raise ValueError(f"--scale must be an even integer >= 2, got {args.scale}")
    if args.hr_width % 16 or args.hr_height % 16:
        raise ValueError("HR dimensions must be divisible by 16")
    if args.hr_width % args.scale or args.hr_height % args.scale:
        raise ValueError(f"HR {args.hr_width}x{args.hr_height} is not divisible by {args.scale}")
    if args.output_root.resolve() == args.split_root.resolve():
        raise ValueError("output-root must differ from split-root")

    lq_width, lq_height = args.hr_width // args.scale, args.hr_height // args.scale
    ids_by_split = split_ids(args.split_root)
    clip_ids = [clip_id for ids in ids_by_split.values() for clip_id in ids]
    if args.limit:
        clip_ids = clip_ids[: args.limit]
        keep = set(clip_ids)
        ids_by_split = {split: [c for c in ids if c in keep] for split, ids in ids_by_split.items()}

    hq_dir = args.output_root / "videos" / "HQ"
    lq_dir_name = f"LQ-grid-x{args.scale}"
    lq_dir = args.output_root / "videos" / lq_dir_name
    scratch_root = args.output_root / "_native_rgb_scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)

    ready: list[str] = []
    failed: list[str] = []
    verified = False
    for index, clip_id in enumerate(clip_ids, start=1):
        hq_path = hq_dir / f"{clip_id}.mkv"
        lq_path = lq_dir / f"{clip_id}.mkv"
        print(f"[{index}/{len(clip_ids)}] {clip_id}", flush=True)
        try:
            if (
                not args.overwrite
                and hq_path.is_file()
                and lq_path.is_file()
                and probe_size(hq_path) == (args.hr_width, args.hr_height)
                and probe_size(lq_path) == (lq_width, lq_height)
                and decode_frame_count(hq_path) == decode_frame_count(lq_path)
            ):
                print("  skip existing", flush=True)
                ready.append(clip_id)
                continue
            native = scratch_root / f"{clip_id}.mp4"
            copy_native_mp4(clip_id, native)
            native_w, native_h = probe_size(native)
            if (native_w, native_h) != (2560, 1440):
                raise ValueError(f"Native RGB is {native_w}x{native_h}, expected 2560x1440")
            encode_hq(native, hq_path, args.hr_width, args.hr_height)
            encode_lq(hq_path, lq_path, lq_width, lq_height)
            hq_frames, lq_frames = decode_frame_count(hq_path), decode_frame_count(lq_path)
            if hq_frames != lq_frames:
                raise ValueError(f"Frame mismatch HQ={hq_frames} LQ={lq_frames}")
            if probe_size(hq_path) != (args.hr_width, args.hr_height):
                raise ValueError(f"HQ size mismatch for {clip_id}")
            if probe_size(lq_path) != (lq_width, lq_height):
                raise ValueError(f"LQ size mismatch for {clip_id}")
            if not verified:
                assert_neighbor_rgb(hq_path, lq_path, args.scale)
                verified = True
                print("  neighbor lattice check passed", flush=True)
            ready.append(clip_id)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            failed.append(f"{clip_id}\t{error}")
            print(f"  failed: {error}", flush=True)
            for path in (hq_path, lq_path):
                if path.exists():
                    path.unlink()
        finally:
            native = scratch_root / f"{clip_id}.mp4"
            if native.exists():
                native.unlink()

    ready_set = set(ready)
    for split, ids in ids_by_split.items():
        kept = [clip_id for clip_id in ids if clip_id in ready_set]
        write_manifest(
            args.output_root / "splits" / f"{split}_hq.txt",
            [f"videos/HQ/{clip_id}.mkv" for clip_id in kept],
        )
        write_manifest(
            args.output_root / "splits" / f"{split}_lq.txt",
            [f"videos/{lq_dir_name}/{clip_id}.mkv" for clip_id in kept],
        )
    (args.output_root / "splits" / "rgb_missing.txt").write_text(
        ("\n".join(failed) + "\n") if failed else "", encoding="utf-8"
    )
    stats = {
        "sr_scale": args.scale,
        "hr_width": args.hr_width,
        "hr_height": args.hr_height,
        "lq_width": lq_width,
        "lq_height": lq_height,
        "native_width": 2560,
        "native_height": 1440,
        "source": DRIVE_RGB_DIR,
        "split_root": str(args.split_root),
        "hq": "bilinear downsample of native 2560x1440 MP4",
        "lq": f"ffmpeg neighbor centers of each {args.scale}x{args.scale} HQ block",
        "clips_ready": len(ready),
        "clips_failed": len(failed),
    }
    (args.output_root / "conditioning_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    if scratch_root.exists() and not any(scratch_root.iterdir()):
        scratch_root.rmdir()
    print(
        f"Prepared {len(ready)} / {len(clip_ids)} clips at {args.output_root}: "
        f"HQ {args.hr_width}x{args.hr_height}, LQ {lq_width}x{lq_height}"
    )
    if failed:
        print(f"Failed {len(failed)} clips. See splits/rgb_missing.txt")


if __name__ == "__main__":
    main()
