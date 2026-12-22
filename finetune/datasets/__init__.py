from .bucket_sampler import BucketSampler
from .real_sr_dataset import RealSRDataset
from .real_sr_image_video_dataset import RealSRImageVideoDataset
from .paired_real_sr_dataset import PairedRealSRDataset


__all__ = [
    "RealSRDataset",
    "BucketSampler",
    "RealSRImageVideoDataset",
    "PairedRealSRDataset",
]


# This package shadows HuggingFace `datasets` (finetune/ is on sys.path). accelerate's multi-process dataloader prep does
# `from datasets import IterableDataset` for an isinstance check, so provide a stand-in (nothing here is an HF dataset).
class IterableDataset:  # noqa: D101
    pass
