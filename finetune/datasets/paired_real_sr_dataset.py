"""Deterministic aligned LR/HR video dataset for paired super-resolution."""

import gc
import hashlib
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import decord
import numpy as np
import torch
import torch.nn.functional as F
from accelerate.logging import get_logger
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset

from finetune.constants import LOG_LEVEL, LOG_NAME
from finetune.datasets.utils import load_prompts, load_videos_with_root

if TYPE_CHECKING:
    from finetune.trainer import Trainer


decord.bridge.set_bridge("torch")
logger = get_logger(LOG_NAME, LOG_LEVEL)


class PairedRealSRDataset(Dataset):
    """Load precomputed integer-scale LR/HR pairs without random degradation."""

    scale = 4

    def __init__(
        self,
        data_root: str,
        max_num_frames: int,
        height: int,
        width: int,
        video_column: str,
        lq_video_column: str,
        depth_video_column: str = None,
        motion_video_column: str = None,
        caption_column: str = None,
        device: torch.device = None,
        trainer: "Trainer" = None,
        prompt_cache: str = "prompt_embeddings",
        **_: Any,
    ) -> None:
        super().__init__()
        if lq_video_column is None:
            raise ValueError("PairedRealSRDataset requires --lq_video_column")
        scale = int(getattr(trainer.args, "sr_scale", self.scale))
        if scale < 2 or scale % 2:
            raise ValueError(f"--sr_scale must be an even integer >= 2, got {scale}")
        self.scale = scale
        if height % self.scale or width % self.scale:
            raise ValueError(f"Training resolution {height}x{width} must be divisible by {self.scale}")

        root = Path(data_root)
        self.hq_videos = load_videos_with_root(Path(video_column), root)
        self.lq_videos = load_videos_with_root(Path(lq_video_column), root)
        self.use_depth = (
            trainer.args.use_depth_conditioning
            or trainer.args.use_depth_residual
            or getattr(trainer.args, "use_depth_cross_attn", False)
        )
        self.use_motion = trainer.args.use_motion_conditioning
        self.depth_videos = self._load_condition_manifest(depth_video_column, root, "depth", self.use_depth)
        self.motion_videos = self._load_condition_manifest(motion_video_column, root, "motion", self.use_motion)
        if len(self.hq_videos) != len(self.lq_videos):
            raise ValueError(f"HQ/LQ manifest length mismatch: {len(self.hq_videos)} != {len(self.lq_videos)}")
        if not self.hq_videos:
            raise ValueError("Paired video manifests are empty")
        for hq_path, lq_path in zip(self.hq_videos, self.lq_videos):
            if not hq_path.is_file() or not lq_path.is_file():
                raise ValueError(f"Missing paired video: HQ={hq_path}, LQ={lq_path}")

        self.prompts = [""] * len(self.hq_videos) if caption_column is None else load_prompts(Path(caption_column))
        if len(self.prompts) != len(self.hq_videos):
            raise ValueError("Caption manifest length must match the paired video manifests")

        self.max_num_frames = max_num_frames
        self.height = height
        self.width = width
        self.lq_height = height // self.scale
        self.lq_width = width // self.scale
        self.trainer = trainer
        self.encode_video = trainer.encode_video
        self.encode_text = trainer.encode_text
        self.is_cache = trainer.args.is_cache
        self.is_latent = trainer.args.is_latent
        self.prompt_cache = prompt_cache
        empty_path = root / "cache" / prompt_cache / "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors"
        self.empty_prompt = load_file(empty_path)["prompt_embedding"] if trainer.args.empty_prompt and empty_path.exists() else None

        # Fail before training if a pair is not decodable or no longer has the exact x4 geometry.
        # Close each reader immediately; leaving 193×3 Decord handles open hits WSL's FD limit.
        for index, (hq_path, lq_path) in enumerate(zip(self.hq_videos, self.lq_videos)):
            n_frames, lq_h, lq_w = self._validate_pair(hq_path, lq_path)
            for name, paths in (("depth", self.depth_videos), ("motion", self.motion_videos)):
                if paths is not None:
                    self._validate_condition(paths[index], name, n_frames, lq_h, lq_w)
        gc.collect()

    def __len__(self) -> int:
        return len(self.hq_videos)

    @staticmethod
    def _reader(path: Path) -> decord.VideoReader:
        return decord.VideoReader(path.as_posix())

    def _load_condition_manifest(self, manifest: str | None, root: Path, name: str, enabled: bool):
        if not enabled:
            return None
        if manifest is None:
            raise ValueError(f"--{name}_video_column is required when {name} conditioning is enabled")
        manifest_path = Path(manifest)
        paths = [root / line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(paths) != len(self.hq_videos):
            raise ValueError(f"{name} manifest length mismatch: {len(paths)} != {len(self.hq_videos)}")
        invalid_path = next((path for path in paths if not path.is_file() or path.suffix != ".npy"), None)
        if invalid_path is not None:
            raise ValueError(f"{name} condition must be an existing .npy file: {invalid_path}")
        return paths

    def _validate_pair(self, hq_path: Path, lq_path: Path) -> tuple[int, int, int]:
        hq = lq = None
        try:
            hq, lq = self._reader(hq_path), self._reader(lq_path)
            if len(hq) != len(lq):
                raise ValueError(f"Frame-count mismatch: {hq_path} ({len(hq)}) vs {lq_path} ({len(lq)})")
            hq_h, hq_w = hq[0].shape[:2]
            lq_h, lq_w = lq[0].shape[:2]
            n_frames = len(hq)
            if (hq_h, hq_w) != (lq_h * self.scale, lq_w * self.scale):
                raise ValueError(f"Not x{self.scale} aligned: HQ {hq_w}x{hq_h}, LQ {lq_w}x{lq_h}: {hq_path}")
            if n_frames < self.max_num_frames:
                raise ValueError(f"Pair has {n_frames} frames but needs {self.max_num_frames}: {hq_path}")
            if lq_h < self.lq_height or lq_w < self.lq_width:
                raise ValueError(f"LQ frame {lq_w}x{lq_h} is smaller than crop {self.lq_width}x{self.lq_height}: {lq_path}")
            return n_frames, lq_h, lq_w
        finally:
            del hq, lq

    def _validate_condition(
        self, condition_path: Path, name: str, n_frames: int, lq_h: int, lq_w: int
    ) -> None:
        condition = np.load(condition_path, mmap_mode="r")  # [F, C, H, W]
        required_channels = 1 if name == "depth" else 2
        if condition.ndim != 4 or condition.shape[1] != required_channels:
            raise ValueError(f"Expected {name} .npy shape [F,{required_channels},H,W], got {condition.shape}: {condition_path}")
        if n_frames != condition.shape[0]:
            raise ValueError(f"{name} frame-count mismatch: {condition_path} ({condition.shape[0]}) vs LQ ({n_frames})")
        lq_shape = (lq_h, lq_w)
        hq_shape = (lq_h * self.scale, lq_w * self.scale)
        if tuple(condition.shape[-2:]) not in (lq_shape, hq_shape):
            raise ValueError(
                f"{name} must be LQ-grid {lq_shape} or legacy HR {hq_shape}; "
                f"got {tuple(condition.shape[-2:])}: {condition_path}"
            )
        del condition

    def _load_crop(self, hq_path: Path, lq_path: Path, depth_path: Path | None = None, motion_path: Path | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, tuple[int, int]]:
        return self._load_crops(hq_path, lq_path, depth_path, motion_path, 1)[0]

    def _load_crops(self, hq_path: Path, lq_path: Path, depth_path: Path | None, motion_path: Path | None, n_crops: int) -> list:
        """Decode one clip window once and cut ``n_crops`` independent random spatial crops from it.

        Decoding 25 frames of 4K ffv1 costs ~4.5 s of CPU, far more than the crop itself, so at 4K the dataloader (not the GPU) sets the step time.
        ``n_crops=1`` is exactly the old behaviour.
        """
        hq = lq = None
        try:
            hq, lq = self._reader(hq_path), self._reader(lq_path)
            # Geometry is checked at construction, but retain the invariant at the decoding boundary.
            if len(hq) != len(lq):
                raise RuntimeError(f"Frame count changed while reading {hq_path}")
            start = random.randint(0, len(hq) - self.max_num_frames)
            indices = list(range(start, start + self.max_num_frames))
            # Clone so tensors do not keep the decoder alive after the readers are closed.
            hq_all = hq.get_batch(indices).clone()
            lq_all = lq.get_batch(indices).clone()
        finally:
            del hq, lq
        lq_h, lq_w = lq_all.shape[1:3]
        lq_full = lq_all.permute(0, 3, 1, 2).float()  # whole LR frames, for --lr_latent_proj
        align = 8 // self.scale if (self.scale < 8 and 8 % self.scale == 0) else 1  # x4: the crop must start on a latent-grid (2x2 LR block) boundary
        keep_hr_depth = bool(getattr(self.trainer.args, "depth_at_hr", False))
        keep_hr_motion = bool(getattr(self.trainer.args, "motion_at_hr", False))
        depth_arr = np.load(depth_path, mmap_mode="r") if depth_path is not None else None
        motion_arr = np.load(motion_path, mmap_mode="r") if motion_path is not None else None

        def load_condition(condition, channels: int, keep_hr: bool, path, top, left, top_hq, left_hq) -> torch.Tensor | None:
            if condition is None:
                return None
            spatial = tuple(condition.shape[-2:])
            if spatial == (lq_h, lq_w):
                if keep_hr:
                    raise ValueError(
                        f"High-resolution conditioning requires {(lq_h * self.scale, lq_w * self.scale)}, "
                        f"got {spatial}: {path}"
                    )
                frames = condition[indices, :channels, top:top + self.lq_height, left:left + self.lq_width]
            else:
                # Legacy full-resolution arrays are grid-downsampled here.
                # FFmpeg's neighbor scaler samples center-aligned locations
                # scale/2, 3*scale/2, ...; this is not PyTorch nearest.
                frames = condition[indices, :channels, top_hq:top_hq + self.height, left_hq:left_hq + self.width]
                if not keep_hr:
                    frames = frames[:, :, self.scale // 2::self.scale, self.scale // 2::self.scale]
            return torch.from_numpy(np.array(frames, dtype=np.float32, copy=True))

        out = []
        for _ in range(n_crops):
            top = random.randint(0, (lq_h - self.lq_height) // align) * align
            left = random.randint(0, (lq_w - self.lq_width) // align) * align
            top_hq, left_hq = top * self.scale, left * self.scale
            lq_frames = lq_all[:, top:top + self.lq_height, left:left + self.lq_width, :]
            hq_frames = hq_all[:, top_hq:top_hq + self.height, left_hq:left_hq + self.width, :]
            if hq_frames.shape[1:3] != (self.height, self.width):
                raise RuntimeError(f"Invalid HQ crop from {hq_path}")
            # motion_at_hr keeps the 480p crop. Otherwise a full-frame array is
            # center-sampled onto the low-resolution grid.
            out.append((
                hq_frames.permute(0, 3, 1, 2).float(),
                lq_frames.permute(0, 3, 1, 2).float(),
                load_condition(depth_arr, 1, keep_hr_depth, depth_path, top, left, top_hq, left_hq),
                load_condition(motion_arr, 2, keep_hr_motion, motion_path, top, left, top_hq, left_hq),
                lq_full,
                (top, left),
            ))
        return out

    def _prompt_embedding(self, prompt: str) -> torch.Tensor:
        cache_dir = self.trainer.args.data_root / "cache" / self.prompt_cache
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{hashlib.sha256(prompt.encode()).hexdigest()}.safetensors"
        if self.empty_prompt is not None:
            return self.empty_prompt
        if path.exists():
            return load_file(path)["prompt_embedding"]
        embedding = self.encode_text(prompt)[0].to("cpu")
        if self.is_cache:
            save_file({"prompt_embedding": embedding}, path)
            logger.info(f"Saved prompt embedding to {path}", main_process_only=False)
        return embedding

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if isinstance(index, list):
            return index
        prompt = "" if random.random() < self.trainer.args.empty_ratio else self.prompts[index]
        depth_path = self.depth_videos[index] if self.depth_videos is not None else None
        motion_path = self.motion_videos[index] if self.motion_videos is not None else None
        # CROPS_PER_DECODE>1: decode the 4K window once and serve several random crops of it from a per-worker pool (default 1 = old behaviour)
        n = int(os.environ.get("CROPS_PER_DECODE", "8" if self.scale >= 16 else "1"))  # x16 = 4K data: default pooled (x8 960p keeps the old per-sample decode)
        pool = self.__dict__.setdefault("_crop_pool", [])
        if not pool:
            pool.extend(self._load_crops(self.hq_videos[index], self.lq_videos[index], depth_path, motion_path, n))
        hq, lq, depth, motion, lq_full, lq_box = pool.pop()
        lq = F.interpolate(lq, size=(self.height, self.width), mode="bilinear", align_corners=False)
        hq = hq / 255.0 * 2.0 - 1.0
        lq = lq / 255.0 * 2.0 - 1.0
        # [F, C, H, W] -> [C, F, H, W]
        hq, lq = hq.permute(1, 0, 2, 3).contiguous(), lq.permute(1, 0, 2, 3).contiguous()
        # EXR depth and motion stay float until this point. Fixed scales are
        # shared by every clip, so normalization is dataset-consistent.
        if depth is not None:
            depth = (depth / self.trainer.args.depth_scale).clamp(0, 1).permute(1, 0, 2, 3).contiguous()
        if motion is not None:
            motion = (motion / self.trainer.args.motion_scale).clamp(-1, 1).permute(1, 0, 2, 3).contiguous()
        encoded_hq_video = encoded_lq_video = None
        if self.is_latent:
            encoded_hq_video = self.encode_video(hq.unsqueeze(0)).to("cpu")
            encoded_lq_video = self.encode_video(lq.unsqueeze(0)).to("cpu")
        sample = {
            "prompt": prompt,
            "hq_video": hq,
            "lq_video": lq,
            "depth": depth,
            "motion": motion,
            "prompt_embedding": self._prompt_embedding(prompt),
            "encoded_hq_video": encoded_hq_video,
            "encoded_lq_video": encoded_lq_video,
            "video_metadata": {"num_frames": hq.shape[1], "height": hq.shape[2], "width": hq.shape[3]},
            "encoded_video_metadata": None,
        }
        if getattr(self.trainer.args, "lr_latent_proj", None):
            # [C,F,h,w] in [-1,1] plus the crop's top-left in LR pixels
            sample["lr_full"] = (lq_full / 255.0 * 2.0 - 1.0).permute(1, 0, 2, 3).contiguous()
            sample["lr_box"] = lq_box
        return sample
