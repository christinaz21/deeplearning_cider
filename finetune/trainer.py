import hashlib
import json
import os
import logging
import math
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyiqa
import numpy as np

import diffusers
import torch
from torchvision import transforms
import transformers
import wandb
from accelerate.accelerator import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    gather_object,
    set_seed,
    broadcast,
)
from diffusers.optimization import get_scheduler
from diffusers.pipelines import DiffusionPipeline
from diffusers.utils.export_utils import export_to_video
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from finetune.constants import LOG_LEVEL, LOG_NAME
from finetune.datasets import PairedRealSRDataset, RealSRDataset, RealSRImageVideoDataset
from finetune.datasets.utils import (
    load_images,
    load_prompts,
    load_videos,
    load_videos_with_root,
    preprocess_image_with_resize,
    preprocess_video_with_resize,
    preprocess_video_match,
    crop_padded_video,
    save_and_reload_video
)
from finetune.schemas import Args, Components, State
from finetune.utils import (
    cast_training_params,
    free_memory,
    get_intermediate_ckpt_path,
    get_latest_ckpt_path_to_resume_from,
    get_memory_statistics,
    get_optimizer,
    string_to_filename,
    unload_model,
    unwrap_model,
    evaluate_video_metrics,
)
from finetune.utils.metric_utils import EdgeDetectionModel
from finetune.utils.RAFT.raft_bi import RAFT_bi

logger = get_logger(LOG_NAME, LOG_LEVEL)

_DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,  # FP16 is Only Support for CogVideoX-2B
    "bf16": torch.bfloat16,
}


def make_side_by_side_video(
    lr_frames: List[Image.Image],
    sr_frames: List[Image.Image],
    gt_frames: List[Image.Image] | None = None,
) -> List[Image.Image]:
    """Create synchronized LR | SR [| GT] frames for validation logging."""
    comparison_frames = []
    frame_groups = zip(lr_frames, sr_frames, gt_frames) if gt_frames is not None else (
        (lr_frame, sr_frame, None) for lr_frame, sr_frame in zip(lr_frames, sr_frames)
    )
    for lr_frame, sr_frame, gt_frame in frame_groups:
        sr_frame = sr_frame.convert("RGB")
        lr_frame = lr_frame.convert("RGB").resize(sr_frame.size, Image.Resampling.BICUBIC)
        if gt_frame is not None:
            gt_frame = gt_frame.convert("RGB").resize(sr_frame.size, Image.Resampling.BICUBIC)

        panel_count = 3 if gt_frame is not None else 2
        comparison = Image.new("RGB", (sr_frame.width * panel_count, sr_frame.height))
        comparison.paste(lr_frame, (0, 0))
        comparison.paste(sr_frame, (sr_frame.width, 0))
        if gt_frame is not None:
            comparison.paste(gt_frame, (sr_frame.width * 2, 0))
        comparison_frames.append(comparison)
    return comparison_frames


def make_validation_chunks(num_frames: int, chunk_len: int, overlap: int) -> List[Tuple[int, int]]:
    """Return overlapping temporal ranges that cover every validation frame."""
    if chunk_len <= 0 or chunk_len >= num_frames:
        return [(0, num_frames)]
    if overlap < 0:
        raise ValueError("validation_overlap_t must be non-negative")
    if overlap >= chunk_len:
        raise ValueError("validation_overlap_t must be smaller than validation_chunk_len")

    starts = list(range(0, num_frames - chunk_len + 1, chunk_len - overlap))
    final_start = num_frames - chunk_len
    if starts[-1] != final_start:
        starts.append(final_start)
    return [(start, start + chunk_len) for start in starts]


def pad_validation_chunk(chunk: torch.Tensor) -> torch.Tensor:
    """Pad a raw-validation chunk to CogVideoX's 8n+1 temporal convention."""
    padding = (1 - chunk.shape[0]) % 8
    if padding == 0:
        return chunk
    return torch.cat([chunk, chunk[-1:].repeat(padding, 1, 1, 1)], dim=0)


def crop_validation_chunk(chunk, num_frames: int):
    """Remove the per-chunk temporal padding after inference."""
    return chunk[:, :num_frames] if isinstance(chunk, torch.Tensor) else chunk[:num_frames]


def merge_validation_chunks(chunks, ranges: List[Tuple[int, int]], num_frames: int):
    """Stitch chunks by cutting each overlap at its temporal midpoint."""
    merged = []
    for index, (chunk, (start, end)) in enumerate(zip(chunks, ranges)):
        keep_start = start if index == 0 else (ranges[index - 1][1] + start) // 2
        keep_end = end if index == len(ranges) - 1 else (end + ranges[index + 1][0]) // 2
        local_start, local_end = keep_start - start, keep_end - start
        if isinstance(chunk, torch.Tensor):
            merged.append(chunk[:, local_start:local_end])
        else:
            merged.extend(chunk[local_start:local_end])

    if merged and isinstance(merged[0], torch.Tensor):
        result = torch.cat(merged, dim=1)
    else:
        result = merged
    if len(result) != num_frames and not isinstance(result, torch.Tensor):
        raise RuntimeError(f"Chunk stitching produced {len(result)} frames; expected {num_frames}")
    if isinstance(result, torch.Tensor) and result.shape[1] != num_frames:
        raise RuntimeError(f"Chunk stitching produced {result.shape[1]} frames; expected {num_frames}")
    return result



def _unwrap_or_none(accelerator, module):
    # conditioners are DDP-wrapped by accelerator.prepare on multi-GPU; the processor installer needs the bare module
    return None if module is None else unwrap_model(accelerator, module)

class Trainer:
    # If set, should be a list of components to unload (refer to `Components``)
    UNLOAD_LIST: List[str] = None

    def __init__(self, args: Args) -> None:
        self.args = args
        self.state = State(
            weight_dtype=self.__get_training_dtype(),
            train_frames=self.args.train_resolution[0],
            train_height=self.args.train_resolution[1],
            train_width=self.args.train_resolution[2],
        )

        self.components: Components = self.load_components()
        self.accelerator: Accelerator = None
        self.dataset: Dataset = None
        self.data_loader: DataLoader = None

        self.optimizer = None
        self.lr_scheduler = None

        self._init_distributed()
        self._init_logging()
        self._init_directories()

        self.state.using_deepspeed = self.accelerator.state.deepspeed_plugin is not None

    def _init_distributed(self):
        logging_dir = Path(self.args.output_dir, "logs")
        project_config = ProjectConfiguration(
            project_dir=self.args.output_dir, logging_dir=logging_dir
        )
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        if sys.platform == "win32":
            # Native Windows PyTorch builds do not provide NCCL or libuv.
            distributed_backend = "gloo"
            init_method = "env://?use_libuv=0"
        else:
            distributed_backend = "nccl"
            init_method = None
        init_process_group_kwargs = InitProcessGroupKwargs(
            backend=distributed_backend,
            timeout=timedelta(seconds=self.args.nccl_timeout),
            init_method=init_method,
        )
        mixed_precision = "no" if torch.backends.mps.is_available() else self.args.mixed_precision
        report_to = None if self.args.report_to.lower() == "none" else self.args.report_to

        accelerator = Accelerator(
            project_config=project_config,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            log_with=report_to,
            kwargs_handlers=[ddp_kwargs, init_process_group_kwargs],
        )

        # Disable AMP for MPS.
        if torch.backends.mps.is_available():
            accelerator.native_amp = False

        self.accelerator = accelerator
        
        ds_config = getattr(self.accelerator.state.deepspeed_plugin, "deepspeed_config", None)
        if ds_config is not None:
            if "optimizer" in ds_config:
                # TODO: only support adamw
                if self.args.optimizer == "adamw":
                    ds_config["optimizer"] = {
                        "type": "AdamW",
                        "params": {
                            "lr": self.args.learning_rate,
                            "betas": (self.args.beta1, self.args.beta2),
                            "eps": self.args.epsilon,
                            "weight_decay": self.args.weight_decay,
                            "torch_adam": True,
                            "adam_w_mode": True
                        }
                    }
                else:
                    raise ValueError(f"Unsupported optimizer: {self.args.optimizer}")
            if "scheduler" in ds_config:
                # TODO: only supprot constant_with_warmup和decay_with_warmup
                if self.args.lr_scheduler == "constant_with_warmup":
                    ds_config["scheduler"] = {
                        "type": "WarmupLR",
                        "params": {
                            "warmup_min_lr": 0.0, # diffusers constant_with_warmup
                            "warmup_max_lr": self.args.learning_rate,
                            "warmup_type": self.args.lr_warmup_type,
                            "warmup_num_steps": self.args.lr_warmup_steps,
                        }
                    }
                elif self.args.lr_scheduler == "decay_with_warmup":
                    ds_config["scheduler"] = {
                        "type": "WarmupDecayLR",
                        "params": {
                            "warmup_min_lr": 0.0,
                            "warmup_max_lr": self.args.learning_rate,
                            "warmup_type": self.args.lr_warmup_type,
                            "warmup_num_steps": self.args.lr_warmup_steps,
                            "total_num_steps": "auto",
                        }
                    }
                else:
                    raise ValueError(f"Unsupported scheduler: {self.args.lr_scheduler}")
            if "gradient_clipping" in ds_config:
                ds_config["gradient_clipping"] = self.args.max_grad_norm

        if self.args.seed is not None:
            set_seed(self.args.seed)

    def _init_logging(self) -> None:
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=LOG_LEVEL,
        )
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

        logger.info("Initialized Trainer")
        logger.info(f"Accelerator state: \n{self.accelerator.state}", main_process_only=False)

    def _init_directories(self) -> None:
        if self.accelerator.is_main_process:
            self.args.output_dir = Path(self.args.output_dir)
            self.args.output_dir.mkdir(parents=True, exist_ok=True)

    def check_setting(self) -> None:
        # Check for unload_list
        if self.UNLOAD_LIST is None:
            logger.warning(
                "\033[91mNo unload_list specified for this Trainer. All components will be loaded to GPU during training.\033[0m"
            )
        else:
            for name in self.UNLOAD_LIST:
                if name not in self.components.model_fields:
                    raise ValueError(f"Invalid component name in unload_list: {name}")

    def prepare_models(self) -> None:
        logger.info("Initializing models")

        if self.components.vae is not None:
            if self.args.enable_slicing:
                self.components.vae.enable_slicing()
            if self.args.enable_tiling:
                self.components.vae.enable_tiling()

        self.state.transformer_config = self.components.transformer.config

    def prepare_dataset(self) -> None:
        logger.info("Initializing dataset and dataloader")

        if self.args.model_type == "i2v":
            self.dataset = I2VDatasetWithResize(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        elif self.args.model_type == "t2v":
            self.dataset = T2VDatasetWithResize(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        elif self.args.model_type == "sr":
            self.dataset = SRDataset(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        elif self.args.lq_video_column is not None:
            # A paired manifest is authoritative: do not apply the synthetic degradation path.
            self.dataset = PairedRealSRDataset(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        elif self.args.model_type == "real-sr":
            self.dataset = RealSRDataset(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        elif self.args.model_type == "real-sr-image-video":
            self.dataset = RealSRImageVideoDataset(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        else:
            raise ValueError(f"Invalid model type: {self.args.model_type}")

        # Prepare VAE and text encoder for encoding
        self.components.vae.requires_grad_(False)
        self.components.text_encoder.requires_grad_(False)
        self.components.vae = self.components.vae.to(
            self.accelerator.device, dtype=self.state.weight_dtype
        )
        self.components.text_encoder = self.components.text_encoder.to(
            self.accelerator.device, dtype=self.state.weight_dtype
        )

        # Precompute latent for video and prompt embedding
        if self.args.is_latent or self.args.is_prompt_latent:
            logger.info("Precomputing latent for video and prompt embedding ...")
            tmp_data_loader = torch.utils.data.DataLoader(
                self.dataset,
                collate_fn=self.collate_fn,
                batch_size=1,
                num_workers=0,
                pin_memory=self.args.pin_memory,
            )
            tmp_data_loader = self.accelerator.prepare_data_loader(tmp_data_loader)
            for _ in tmp_data_loader:
                ...
            self.accelerator.wait_for_everyone()
            logger.info("Precomputing latent for video and prompt embedding ... Done")
            unload_model(self.components.vae)
            unload_model(self.components.text_encoder)
            free_memory()
        else:
            logger.info("Precomputing latent for video and prompt embedding is not required")

        self.data_loader = torch.utils.data.DataLoader(
            self.dataset,
            collate_fn=self.collate_fn,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
            shuffle=True,
        )

    def prepare_trainable_parameters(self):
        logger.info("Initializing trainable parameters")

        # For mixed precision training we cast all non-trainable weights to half-precision
        # as these weights are only used for inference, keeping weights in full precision is not required.
        weight_dtype = self.state.weight_dtype

        if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
            # due to pytorch#99272, MPS does not yet support bfloat16.
            raise ValueError(
                "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
            )

        # For LoRA, we freeze all the parameters
        # For SFT, we train all the parameters in transformer model
        for attr_name, component in vars(self.components).items():
            if hasattr(component, "requires_grad_"):
                if self.args.training_type == "sft" and attr_name == "transformer":
                    component.requires_grad_(True)
                else:
                    component.requires_grad_(False)

        if self.args.training_type == "lora":
            transformer_lora_config = LoraConfig(
                r=self.args.rank,
                lora_alpha=self.args.lora_alpha,
                init_lora_weights=True,
                target_modules=self.args.target_modules,
            )
            self.components.transformer.add_adapter(transformer_lora_config)
            if self.args.init_lora_from is not None:
                init_dir = self.args.init_lora_from
                weights_path = init_dir / "pytorch_lora_weights.safetensors"
                if not weights_path.is_file():
                    raise FileNotFoundError(f"LoRA weights not found: {weights_path}")
                logger.info(f"Initializing transformer LoRA from {init_dir} without restoring optimizer state")
                lora_state_dict = self.components.pipeline_cls.lora_state_dict(init_dir)
                transformer_state_dict = {
                    k.replace("transformer.", ""): v
                    for k, v in lora_state_dict.items() if k.startswith("transformer.")
                }
                incompatible_keys = set_peft_model_state_dict(
                    self.components.transformer, transformer_state_dict, adapter_name="default"
                )
                unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None) if incompatible_keys is not None else None
                if unexpected_keys:
                    logger.warning(f"Unexpected LoRA keys while initializing: {unexpected_keys}")
            if self.args.temporal_patch_one:
                from finetune.models.dove.temporal_patch import PATCH_IO_FILE, load_patch_io, set_patch_io_trainable
                if self.args.init_lora_from is not None and (self.args.init_lora_from / PATCH_IO_FILE).is_file():
                    load_patch_io(self.components.transformer, self.args.init_lora_from)
                set_patch_io_trainable(self.components.transformer, True)
            self.__prepare_saving_loading_hooks(transformer_lora_config)
        elif self.args.training_type == "sft":
            from finetune.models.dove.sft_utils import merge_lora_into_transformer
            if self.args.init_lora_from is not None:
                merged = merge_lora_into_transformer(self.components.transformer, self.args.init_lora_from)
                logger.info(f"Full fine-tune: merged {merged} LoRA pairs from {self.args.init_lora_from} into the base weights")
            if self.args.temporal_patch_one:
                from finetune.models.dove.temporal_patch import PATCH_IO_FILE, load_patch_io
                if self.args.init_lora_from is not None and (self.args.init_lora_from / PATCH_IO_FILE).is_file():
                    load_patch_io(self.components.transformer, self.args.init_lora_from)
            self.components.transformer.requires_grad_(True)
            self.__prepare_saving_loading_hooks(None)

        if self.components.depth_residual is not None:
            self.components.depth_residual.requires_grad_(True)
            if self.args.init_depth_residual_from is not None:
                init_path = self.args.init_depth_residual_from
                if init_path.is_dir():
                    init_path = init_path / "depth_residual.pt"
                if not init_path.is_file():
                    raise FileNotFoundError(f"Depth residual weights not found: {init_path}")
                from finetune.models.dove.depth_residual import load_depth_residual
                logger.info(f"Initializing depth residual from {init_path}")
                load_depth_residual(self.components.depth_residual, init_path)

        if self.components.depth_cross_attn is not None:
            self.components.depth_cross_attn.requires_grad_(True)
            if self.args.init_depth_cross_attn_from is not None:
                init_path = self.args.init_depth_cross_attn_from
                if init_path.is_dir():
                    init_path = init_path / "depth_cross_attn.pt"
                if not init_path.is_file():
                    raise FileNotFoundError(f"Depth cross-attn weights not found: {init_path}")
                from finetune.models.dove.depth_cross_attn import load_depth_cross_attn
                logger.info(f"Initializing depth cross-attn from {init_path}")
                load_depth_cross_attn(self.components.depth_cross_attn, init_path)

        if self.components.motion_cross_attn is not None:
            self.components.motion_cross_attn.requires_grad_(True)
            if self.args.init_motion_cross_attn_from is not None:
                init_path = self.args.init_motion_cross_attn_from
                if init_path.is_dir():
                    init_path = init_path / "motion_cross_attn.pt"
                if not init_path.is_file():
                    raise FileNotFoundError(f"Motion cross-attn weights not found: {init_path}")
                from finetune.models.dove.motion_cross_attn import load_motion_cross_attn
                logger.info(f"Initializing motion cross-attn from {init_path}")
                load_motion_cross_attn(self.components.motion_cross_attn, init_path)

        if self.components.history_cross_attn is not None:
            self.components.history_cross_attn.requires_grad_(True)
            if self.args.init_history_cross_attn_from is not None:
                init_path = self.args.init_history_cross_attn_from
                if init_path.is_dir():
                    init_path = init_path / "history_cross_attn.pt"
                if not init_path.is_file():
                    raise FileNotFoundError(f"History cross-attn weights not found: {init_path}")
                from finetune.models.dove.history_cross_attn import load_history_cross_attn
                logger.info(f"Initializing history cross-attn from {init_path}")
                load_history_cross_attn(self.components.history_cross_attn, init_path)

        # Load components needed for training to GPU (except transformer), and cast them to the specified data type
        ignore_list = ["transformer", "depth_residual", "depth_cross_attn", "motion_cross_attn", "history_cross_attn"] + self.UNLOAD_LIST
        self.__move_components_to_device(dtype=weight_dtype, ignore_list=ignore_list)
        if self.components.depth_residual is not None:
            self.components.depth_residual.to(self.accelerator.device, dtype=torch.float32)
        if self.components.depth_cross_attn is not None:
            self.components.depth_cross_attn.to(self.accelerator.device, dtype=torch.float32)
        if self.components.motion_cross_attn is not None:
            self.components.motion_cross_attn.to(self.accelerator.device, dtype=torch.float32)
        if self.components.history_cross_attn is not None:
            self.components.history_cross_attn.to(self.accelerator.device, dtype=torch.float32)

        if self.args.gradient_checkpointing:
            self.components.transformer.enable_gradient_checkpointing()

    @staticmethod
    def _history_diagnostics(module: torch.nn.Module) -> Dict[str, float]:
        """Gradient norms of the history module's parts (call after backward, before clipping) and memory attention mass."""

        def norm(params) -> float:
            grads = [p.grad.detach().float().norm() for p in params if p.grad is not None]
            return torch.stack(grads).norm().item() if grads else 0.0

        out: Dict[str, float] = {}
        total = [p for p in module.parameters() if p.requires_grad]
        out["grad/hist_total"] = norm(total)
        groups = {"adapter_up": "up", "adapter_down": "down", "norms": "norms", "bias": "bias_raw"}
        for label, attr in groups.items():
            part = getattr(module, attr, None)
            if part is None:
                continue
            params = [part] if isinstance(part, torch.nn.Parameter) else list(part.parameters())
            out[f"grad/hist_{label}"] = norm(params)
        up = getattr(module, "up", None)
        if up is not None:
            per_layer = [norm(list(m.parameters())) for m in up]
            for name, part in zip(("early", "mid", "late"), torch.tensor(per_layer).chunk(3)):
                out[f"grad/hist_up_{name}"] = part.mean().item()
            out["weight/hist_up_norm"] = torch.stack([m.weight.detach().float().norm() for m in up]).mean().item()
        if hasattr(module, "bias_raw"):
            out["weight/hist_bias_mean"] = (module.bias_scale * module.bias_raw.detach().float()).mean().item()
        if hasattr(module, "pop_mass_stats"):
            out.update(module.pop_mass_stats())
        return out

    def prepare_optimizer(self) -> None:
        logger.info("Initializing optimizer and lr scheduler")

        # Make sure the trainable params are in float32
        trainable_modules = [self.components.transformer]
        if self.components.depth_residual is not None:
            trainable_modules.append(self.components.depth_residual)
        if self.components.depth_cross_attn is not None:
            trainable_modules.append(self.components.depth_cross_attn)
        if self.components.motion_cross_attn is not None:
            trainable_modules.append(self.components.motion_cross_attn)
        if self.components.history_cross_attn is not None:
            trainable_modules.append(self.components.history_cross_attn)
        cast_training_params(trainable_modules, dtype=torch.float32)

        # For LoRA, we only want to train the LoRA weights
        # For SFT, we want to train all the parameters
        trainable_parameters = [
            parameter for module in trainable_modules
            for parameter in module.parameters() if parameter.requires_grad
        ]

        self.save_trainable_param_status()

        history_ids = set()
        if self.components.history_cross_attn is not None and self.args.history_lr_mult != 1.0:
            history_ids = {id(p) for p in self.components.history_cross_attn.parameters() if p.requires_grad}
        params_to_optimize = [{
            "params": [p for p in trainable_parameters if id(p) not in history_ids],
            "lr": self.args.learning_rate,
        }]
        if history_ids:
            params_to_optimize.append({
                "params": [p for p in trainable_parameters if id(p) in history_ids],
                "lr": self.args.learning_rate * self.args.history_lr_mult,
            })
            logger.info(
                f"History module: {len(history_ids)} tensors at lr {self.args.learning_rate * self.args.history_lr_mult:g} "
                f"({self.args.history_lr_mult:g}x)"
            )
        cond_mult = float(os.environ.get("COND_LR_MULT", "1"))
        if cond_mult != 1.0:  # depth/motion conditioners (incl. their per-layer gates) at a higher lr
            cond_ids = {id(p) for m in (self.components.depth_cross_attn, self.components.motion_cross_attn) if m is not None
                        for p in m.parameters() if p.requires_grad}
            params_to_optimize[0]["params"] = [p for p in params_to_optimize[0]["params"] if id(p) not in cond_ids]
            params_to_optimize.append({"params": [p for p in trainable_parameters if id(p) in cond_ids], "lr": self.args.learning_rate * cond_mult})
            logger.info(f"Depth/motion conditioners: {len(cond_ids)} tensors at lr {self.args.learning_rate * cond_mult:g} ({cond_mult:g}x)")
        self.state.num_trainable_parameters = sum(p.numel() for p in trainable_parameters)

        use_deepspeed_opt = (
            self.accelerator.state.deepspeed_plugin is not None
            and "optimizer" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        optimizer = get_optimizer(
            params_to_optimize=params_to_optimize,
            optimizer_name=self.args.optimizer,
            learning_rate=self.args.learning_rate,
            beta1=self.args.beta1,
            beta2=self.args.beta2,
            beta3=self.args.beta3,
            epsilon=self.args.epsilon,
            weight_decay=self.args.weight_decay,
            use_deepspeed=use_deepspeed_opt,
        )

        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.args.train_steps is None:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
            self.state.overwrote_max_train_steps = True

        use_deepspeed_lr_scheduler = (
            self.accelerator.state.deepspeed_plugin is not None
            and "scheduler" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        total_training_steps = self.args.train_steps * self.accelerator.num_processes
        num_warmup_steps = self.args.lr_warmup_steps * self.accelerator.num_processes

        if use_deepspeed_lr_scheduler:
            from accelerate.utils import DummyScheduler

            lr_scheduler = DummyScheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                total_num_steps=total_training_steps,
                num_warmup_steps=num_warmup_steps,
            )
        else:
            lr_scheduler = get_scheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_training_steps,
                num_cycles=self.args.lr_num_cycles,
                power=self.args.lr_power,
            )

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def prepare_for_training(self) -> None:
        if getattr(self.args, "tae_dists_weight", 0.0) > 0 and not hasattr(self, "dists_loss"):
            self.dists_loss = pyiqa.create_metric('dists', device=self.accelerator.device, as_loss=True)
        if getattr(self.args, "lpips_extra_weight", 0.0) > 0 and not hasattr(self, "lpips_loss"):
            self.lpips_loss = pyiqa.create_metric('lpips', device=self.accelerator.device, as_loss=True)
        if self.args.use_perceptual_loss:
            if self.args.ea_dists_weight > 0:
                self.edge_detection_model = EdgeDetectionModel().to(self.accelerator.device)
                self.dists_loss = pyiqa.create_metric('dists', device=self.accelerator.device, as_loss=True)
            elif self.args.dists_weight > 0:
                self.dists_loss = pyiqa.create_metric('dists', device=self.accelerator.device, as_loss=True)
            elif self.args.ea_lpips_weight > 0:
                self.edge_detection_model = EdgeDetectionModel().to(self.accelerator.device)
                self.lpips_loss = pyiqa.create_metric('lpips', device=self.accelerator.device, as_loss=True)
            elif self.args.lpips_weight > 0:
                self.lpips_loss = pyiqa.create_metric('lpips', device=self.accelerator.device, as_loss=True)
        
        if self.args.use_optical_flow:
            self.raft = RAFT_bi("./utils/RAFT/raft-things.pth", device=self.accelerator.device)

        prepared_modules = [self.components.transformer, self.optimizer, self.data_loader, self.lr_scheduler]
        extra = []
        if self.components.depth_residual is not None:
            extra.append(("depth_residual", self.components.depth_residual))
        if self.components.depth_cross_attn is not None:
            extra.append(("depth_cross_attn", self.components.depth_cross_attn))
        if self.components.motion_cross_attn is not None:
            extra.append(("motion_cross_attn", self.components.motion_cross_attn))
        if self.components.history_cross_attn is not None:
            extra.append(("history_cross_attn", self.components.history_cross_attn))
        if self.args.causal_attention and not extra:
            from finetune.models.dove.depth_cross_attn import install_depth_cross_attn_processors
            install_depth_cross_attn_processors(
                unwrap_model(self.accelerator, self.components.transformer), causal=True
            )
        if extra:
            prepared_modules = (
                [self.components.transformer]
                + [m for _, m in extra]
                + [self.optimizer, self.data_loader, self.lr_scheduler]
            )
            prepared = self.accelerator.prepare(*prepared_modules)
            self.components.transformer = prepared[0]
            for i, (name, _) in enumerate(extra):
                setattr(self.components, name, prepared[1 + i])
            self.optimizer, self.data_loader, self.lr_scheduler = prepared[1 + len(extra) :]
            if (
                self.components.depth_cross_attn is not None
                or self.components.motion_cross_attn is not None
                or self.components.history_cross_attn is not None
            ):
                from finetune.models.dove.depth_cross_attn import install_depth_cross_attn_processors
                install_depth_cross_attn_processors(
                    unwrap_model(self.accelerator, self.components.transformer),
                    _unwrap_or_none(self.accelerator, self.components.depth_cross_attn),
                    _unwrap_or_none(self.accelerator, self.components.motion_cross_attn),
                    causal=self.args.causal_attention,
                    history_conditioner=_unwrap_or_none(self.accelerator, self.components.history_cross_attn),
                )
        else:
            prepared = self.accelerator.prepare(*prepared_modules)
            self.components.transformer, self.optimizer, self.data_loader, self.lr_scheduler = prepared

        # We need to recalculate our total training steps as the size of the training dataloader may have changed.
        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.state.overwrote_max_train_steps:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
        # Afterwards we recalculate our number of training epochs
        self.args.train_epochs = math.ceil(self.args.train_steps / num_update_steps_per_epoch)
        self.state.num_update_steps_per_epoch = num_update_steps_per_epoch

    def prepare_for_validation(self):
        validation_root = self.args.validation_dir
        validation_videos = load_videos_with_root(
            validation_root / self.args.validation_videos, validation_root
        )
        if self.args.eval_metric_list != '':
            eval_metric_list = [m.strip().lower() for m in self.args.eval_metric_list.split(',')]
            self.eval_metric_list = {}
            for name in eval_metric_list:
                try:
                    self.eval_metric_list[name] = pyiqa.create_metric(name).to(self.accelerator.device).eval()
                except Exception as e:
                    print(f"Failed to initialize metric '{name}': {e}")
        else:
            self.eval_metric_list = None

        if self.args.validation_ref_videos is not None:
            validation_ref_videos = load_videos_with_root(
                validation_root / self.args.validation_ref_videos, validation_root
            )
        else:
            validation_ref_videos = [None] * len(validation_videos)

        def condition_paths(manifest, name, enabled):
            if not enabled:
                return [None] * len(validation_videos)
            if manifest is None:
                raise ValueError(f"validation_{name}_videos is required when {name} conditioning is enabled")
            paths = [validation_root / line.strip() for line in (validation_root / manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(paths) != len(validation_videos) or any(not path.is_file() for path in paths):
                raise ValueError(f"Validation {name} manifest must contain one existing file per validation video")
            return paths
        validation_depth_conditions = condition_paths(
            self.args.validation_depth_videos,
            "depth",
            self.args.use_depth_conditioning
            or self.args.use_depth_residual
            or self.args.use_depth_cross_attn,
        )
        validation_motion_conditions = condition_paths(self.args.validation_motion_videos, "motion", self.args.use_motion_conditioning)

        if self.args.validation_images is not None:
            validation_images = load_images(self.args.validation_dir / self.args.validation_images)
        else:
            validation_images = [None] * len(validation_videos)

        if self.args.validation_prompts is not None:
            validation_prompts = load_prompts(self.args.validation_dir / self.args.validation_prompts)
        else:
            validation_prompts = [''] * len(validation_videos)

        self.state.validation_prompts = validation_prompts
        self.state.validation_images = validation_images
        self.state.validation_videos = validation_videos
        self.state.validation_ref_videos = validation_ref_videos
        self.state.validation_depth_conditions = validation_depth_conditions
        self.state.validation_motion_conditions = validation_motion_conditions

    def prepare_trackers(self) -> None:
        logger.info("Initializing trackers")
        exp_name = self.args.output_dir.name
        tracker_name = self.args.tracker_name or "finetrainers-experiment"
        # TensorBoard's hparams API only accepts scalar values.  The parsed CLI
        # configuration also contains Paths, tuples, lists, and None values, so
        # serialize non-scalars before handing it to Accelerate's trackers.
        tracker_config = {}
        for key, value in self.args.model_dump(mode="json").items():
            if isinstance(value, (int, float, str, bool)):
                tracker_config[key] = value
            else:
                tracker_config[key] = json.dumps(value, sort_keys=True)

        self.accelerator.init_trackers(tracker_name, config=tracker_config, init_kwargs={
            "wandb": {
                "name": exp_name,
            }
        })

    def train(self) -> None:
        logger.info("Starting training")

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory before training start: {json.dumps(memory_statistics, indent=4)}")

        self.state.total_batch_size_count = (
            self.args.batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )
        info = {
            "trainable parameters": self.state.num_trainable_parameters,
            "total samples": len(self.dataset),
            "train epochs": self.args.train_epochs,
            "train steps": self.args.train_steps,
            "batches per device": self.args.batch_size,
            "total batches observed per epoch": len(self.data_loader),
            "train batch size total count": self.state.total_batch_size_count,
            "gradient accumulation steps": self.args.gradient_accumulation_steps,
        }
        logger.info(f"Training configuration: {json.dumps(info, indent=4)}")

        global_step = 0
        first_epoch = 0
        initial_global_step = 0
        last_validation_step = None

        # Potentially load in the weights and states from a previous save
        (
            resume_from_checkpoint_path,
            initial_global_step,
            global_step,
            first_epoch,
        ) = get_latest_ckpt_path_to_resume_from(
            resume_from_checkpoint=self.args.resume_from_checkpoint,
            num_update_steps_per_epoch=self.state.num_update_steps_per_epoch,
        )
        if resume_from_checkpoint_path is not None:
            self.accelerator.load_state(resume_from_checkpoint_path)

        progress_bar = tqdm(
            range(0, self.args.train_steps),
            initial=initial_global_step,
            desc="Training steps",
            disable=not self.accelerator.is_local_main_process,
        )

        accelerator = self.accelerator
        generator = torch.Generator(device=accelerator.device)
        if self.args.seed is not None:
            generator = generator.manual_seed(self.args.seed)
        self.state.generator = generator

        self.save_args_and_state()

        free_memory()

        # Establish a step-0 (or resumed-step) conditioned baseline before the
        # first optimizer update. This also catches validation/data alignment
        # errors before spending training time.
        if self.args.do_validation and self.args.validate_at_start:
            logger.info(f"Running initial validation at step {global_step}")
            self.validate(global_step)
            last_validation_step = global_step

        for epoch in range(first_epoch, self.args.train_epochs):
            logger.debug(f"Starting epoch ({epoch + 1}/{self.args.train_epochs})")

            self.components.transformer.train()
            models_to_accumulate = [self.components.transformer]

            _pf = os.environ.get("PROFILE_MB")   # "start:count" micro-batches to profile (kernel table + per-microbatch timing -> PROFILE_OUT)
            _pf0, _pfn = (map(int, _pf.split(":")) if _pf else (-1, 0))
            _prof, _t_prev = None, time.time()
            for step, batch in enumerate(self.data_loader):
                logger.debug(f"Starting step {step + 1}")
                logs = {}
                if _pf:
                    torch.cuda.synchronize(); _t_data = time.time() - _t_prev; _t_mb = time.time()
                    if step == _pf0:
                        from torch.profiler import profile, ProfilerActivity
                        _prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False); _prof.__enter__()

                if self.args.is_image_video_mix:
                    mode = 'image' if global_step % (self.args.image_step + self.args.video_step) < self.args.image_step else 'video'

                hist_module = self.components.history_cross_attn
                hist_every = int(getattr(self.args, "history_stats_every", 0) or 0)
                hist_stats = hist_module is not None and hist_every > 0 and global_step % hist_every == 0
                if hasattr(hist_module, "stats_enabled"):
                    hist_module.stats_enabled = hist_stats
                hist_logs = {}

                with accelerator.accumulate(models_to_accumulate):
                    # These weighting schemes use a uniform timestep sampling and instead post-weight the loss
                    if self.args.is_image_video_mix:
                        result = self.compute_loss(batch, mode)
                    else:
                        result = self.compute_loss(batch)

                    if isinstance(result, tuple):
                        loss, loss_dict = result
                    else:
                        loss = result
                        loss_dict = {'loss': loss.detach().item()}
                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        if hist_stats:
                            hist_logs = self._history_diagnostics(hist_module)
                        if accelerator.distributed_type == DistributedType.DEEPSPEED:
                            grad_norm = self.components.transformer.get_global_grad_norm()
                            # In some cases the grad norm may not return a float
                            if torch.is_tensor(grad_norm):
                                grad_norm = grad_norm.item()
                        else:
                            parameters = [p for model in models_to_accumulate for p in model.parameters() if p.requires_grad]
                            grad_norm = accelerator.clip_grad_norm_(parameters, self.args.max_grad_norm)
                            if torch.is_tensor(grad_norm):
                                grad_norm = grad_norm.item()

                        logs["grad_norm"] = grad_norm

                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                # Checks if the accelerator has performed an optimization step behind the scenes
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    self.__maybe_save_checkpoint(global_step)

                if _pf:
                    torch.cuda.synchronize()
                    print(f"[profile] mb {step}: data_wait {_t_data:.2f}s compute {time.time() - _t_mb:.2f}s peak_alloc {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                    if _prof is not None and step == _pf0 + _pfn - 1:
                        _prof.__exit__(None, None, None)
                        out = os.environ.get("PROFILE_OUT", "profile_kernels.txt")
                        open(out, "w").write(_prof.key_averages().table(sort_by="cuda_time_total", row_limit=40, max_name_column_width=90))
                        print(f"[profile] wrote {out}", flush=True)
                        _prof = None
                    _t_prev = time.time()
                logs.update(loss_dict) 
                if hist_logs:
                    if "grad_norm" in logs and logs["grad_norm"]:
                        hist_logs["grad/hist_share"] = hist_logs["grad/hist_total"] / max(float(logs["grad_norm"]), 1e-12)
                    logger.info("history stats @%d: %s", global_step, json.dumps({k: round(v, 6) for k, v in hist_logs.items()}))
                    logs_out = {**logs, **hist_logs}
                else:
                    logs_out = logs
                logs["lr"] = self.lr_scheduler.get_last_lr()[0]
                progress_bar.set_postfix(logs)

                # Maybe run validation
                should_run_validation = (
                    # `global_step` changes only after a synchronized optimizer
                    # update.  Without this guard, gradient accumulation leaves
                    # it at zero for the first micro-batches, and 0 % N == 0
                    # triggers repeated validation before training starts.
                    accelerator.sync_gradients
                    and global_step > 0
                    and self.args.do_validation
                    and global_step % self.args.validation_steps == 0
                )

                if global_step % self.args.stastic_frequency == 0:
                    memory_statistics = get_memory_statistics()
                    logger.info(
                        f"Memory after iteration {global_step} (frequency: {self.args.stastic_frequency}): {json.dumps(memory_statistics, indent=4)}"
                    )

                if should_run_validation:
                    del loss
                    free_memory()
                    self.validate(global_step)
                    last_validation_step = global_step

                accelerator.log(logs_out, step=global_step)

                if global_step >= self.args.train_steps:
                    break

        accelerator.wait_for_everyone()
        self.__maybe_save_checkpoint(global_step, must_save=True)
        if self.args.do_validation and last_validation_step != global_step:
            free_memory()
            self.validate(global_step)

        del self.components
        free_memory()
        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after training end: {json.dumps(memory_statistics, indent=4)}")

        accelerator.end_training()

    @staticmethod
    def _make_validation_chunks(num_frames: int, chunk_len: int, overlap_t: int) -> List[Tuple[int, int]]:
        if chunk_len == 0 or chunk_len >= num_frames:
            return [(0, num_frames)]
        if chunk_len <= overlap_t:
            raise ValueError("validation_chunk_len must be greater than validation_overlap_t")

        stride = chunk_len - overlap_t
        starts = list(range(0, num_frames - overlap_t, stride))
        if starts[-1] + chunk_len < num_frames:
            starts.append(num_frames - chunk_len)
        chunks = [(start, min(start + chunk_len, num_frames)) for start in starts]
        if len(chunks) >= 2 and chunks[-1][1] - chunks[-1][0] < chunk_len:
            chunks[-2] = (chunks[-2][0], chunks[-1][1])
            chunks.pop()
        return chunks

    def _validation_step_with_temporal_chunks(
        self,
        eval_data: Dict[str, Any],
        pipe: DiffusionPipeline,
    ) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        """Run validation on overlapping temporal chunks and stitch their video frames."""
        video = eval_data["video_tensor"]
        chunk_len = self.args.validation_chunk_len
        chunks = self._make_validation_chunks(
            video.shape[0], chunk_len, self.args.validation_overlap_t
        )
        if len(chunks) == 1:
            return self.validation_step(eval_data, pipe)

        generated_frames = []
        for index, (start, end) in enumerate(chunks):
            chunk_data = dict(eval_data)
            chunk_data["video_tensor"] = video[start:end]
            if eval_data["ref_video"] is not None:
                chunk_data["ref_video"] = eval_data["ref_video"][start:end]
            chunk_artifacts = self.validation_step(chunk_data, pipe)
            if len(chunk_artifacts) != 1 or chunk_artifacts[0][0] != "video":
                raise ValueError("Chunked validation requires validation_step to return one video artifact")

            frames = chunk_artifacts[0][1]
            left_overlap = 0 if index == 0 else chunks[index - 1][1] - start
            right_overlap = 0 if index == len(chunks) - 1 else end - chunks[index + 1][0]
            left_trim = (left_overlap + 1) // 2
            right_trim = right_overlap // 2
            generated_frames.extend(frames[left_trim:len(frames) - right_trim if right_trim else None])

        return [("video", generated_frames)]

    def validate(self, step: int) -> None:
        logger.info("Starting validation")

        accelerator = self.accelerator
        num_validation_samples = len(self.state.validation_prompts)

        if num_validation_samples == 0:
            logger.warning("No validation samples found. Skipping validation.")
            return

        self.components.transformer.eval()
        torch.set_grad_enabled(False)

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory before validation start: {json.dumps(memory_statistics, indent=4)}")

        #####  Initialize pipeline  #####
        pipe = self.initialize_pipeline()

        if self.state.using_deepspeed:
            # Can't using model_cpu_offload in deepspeed,
            # so we need to move all components in pipe to device
            # pipe.to(self.accelerator.device, dtype=self.state.weight_dtype)
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=["transformer"]
            )
        else:
            # if not using deepspeed, use model_cpu_offload to further reduce memory usage
            # Or use pipe.enable_sequential_cpu_offload() to further reduce memory usage
            pipe.enable_model_cpu_offload(device=self.accelerator.device)

            # Convert all model weights to training dtype
            # Note, this will change LoRA weights in self.components.transformer to training dtype, rather than keep them in fp32
            pipe = pipe.to(dtype=self.state.weight_dtype)

        #################################

        all_processes_artifacts = []
        all_processes_metrics = []

        for i in range(num_validation_samples):
            if self.state.using_deepspeed and self.accelerator.deepspeed_plugin.zero_stage != 3:
                # Skip current validation on all processes but one
                if i % accelerator.num_processes != accelerator.process_index:
                    continue

            prompt = self.state.validation_prompts[i]
            image = self.state.validation_images[i]
            video = self.state.validation_videos[i]
            ref_video = self.state.validation_ref_videos[i]
            depth_condition = self.state.validation_depth_conditions[i]
            motion_condition = self.state.validation_motion_conditions[i]
            name_file = Path(video).stem

            if image is not None:
                image = preprocess_image_with_resize(
                    image, self.state.train_height, self.state.train_width
                )
                # Convert image tensor (C, H, W) to PIL images
                image = image.to(torch.uint8)
                image = image.permute(1, 2, 0).cpu().numpy()
                image = Image.fromarray(image)

            if video is not None:
                if self.args.raw_test:
                    video = preprocess_video_match(video, is_match=True)
                else:
                    video = preprocess_video_with_resize(
                        video, self.state.train_frames, self.state.train_height, self.state.train_width
                    )
                if self.args.validation_max_frames > 0:
                    video = video[:self.args.validation_max_frames]
                # Convert video tensor (F, C, H, W) to list of PIL images
                video_pil = video.round().clamp(0, 255).to(torch.uint8)
                video_pil = [Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()) for frame in video_pil]

            if ref_video is not None:
                if self.args.raw_test:
                    ref_video = preprocess_video_match(ref_video)
                else:
                    ref_video = preprocess_video_with_resize(
                        ref_video, self.state.train_frames, self.state.train_height, self.state.train_width
                    )
                if self.args.validation_max_frames > 0:
                    ref_video = ref_video[:self.args.validation_max_frames]

            logger.info(
                f"Validation progress [{i + 1}/{num_validation_samples}] on rank "
                f"{accelerator.process_index}: starting {name_file} (prompt={prompt!r})",
                main_process_only=False,
            )
            chunk_ranges = (
                make_validation_chunks(
                    video.shape[0], self.args.validation_chunk_len, self.args.validation_overlap_t
                )
                if self.args.raw_test and video is not None
                else [(0, video.shape[0] if video is not None else 0)]
            )
            if len(chunk_ranges) > 1:
                logger.info(
                    f"Validating {name_file} in {len(chunk_ranges)} temporal chunks "
                    f"(length={self.args.validation_chunk_len}, overlap={self.args.validation_overlap_t})"
                )
                chunk_artifacts = []
                for chunk_start, chunk_end in chunk_ranges:
                    video_chunk = video[chunk_start:chunk_end]
                    result = self.validation_step(
                        {
                            "prompt": prompt,
                            "image": image,
                            "video": video_pil[chunk_start:chunk_end],
                            "video_tensor": pad_validation_chunk(video_chunk),
                            "ref_video": ref_video[chunk_start:chunk_end] if ref_video is not None else None,
                        },
                        pipe,
                    )
                    chunk_artifacts.append(crop_validation_chunk(result[0][1], video_chunk.shape[0]))
                validation_artifacts = [
                    (result[0][0], merge_validation_chunks(chunk_artifacts, chunk_ranges, video.shape[0]))
                ]
            else:
                validation_artifacts = self.validation_step(
                    {"prompt": prompt, "image": image, "video": video_pil, "video_tensor": video, "ref_video": ref_video,
                     "depth_condition": depth_condition, "motion_condition": motion_condition}, pipe
                )
            
            logger.info(
                f"Validation progress [{i + 1}/{num_validation_samples}] on rank "
                f"{accelerator.process_index}: generated {name_file}",
                main_process_only=False,
            )

            if (
                self.state.using_deepspeed
                and self.accelerator.deepspeed_plugin.zero_stage == 3
                and not accelerator.is_main_process
            ):
                continue

            if isinstance(validation_artifacts[0][1], torch.Tensor):
                # For Tensor Output
                validation_artifacts_tensor = validation_artifacts[0][1].to(torch.float32)
                # [F, C, H, W] // 0, 1
                validation_artifacts_tensor = validation_artifacts_tensor.permute(1, 0, 2, 3).contiguous()
                target_f, _, target_h, target_w = ref_video.shape
                validation_artifacts_tensor = validation_artifacts_tensor[:target_f, :, :target_h, :target_w]

                _video_tensor = (validation_artifacts_tensor * 255).clamp(0, 255).to(torch.uint8)
                # Convert each frame: [C, H, W] -> [H, W, C] -> numpy -> PIL
                pil_frames = [Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()) for frame in _video_tensor]
                validation_artifacts = [("video", pil_frames)]
            else:
                # For PIL List Output
                validation_artifacts = [("video", crop_padded_video(validation_artifacts[0][1], ref_video))]
                # [F, C, H, W] // 0, 1 (pyiqa 要求)
                transform = transforms.ToTensor()
                validation_artifacts_tensor = torch.stack([transform(frame) for frame in validation_artifacts[0][1]], dim=0).to(torch.float32)

            # Enlarge the LR and GT frames to the SR output size and keep all
            # frames synchronized for a direct qualitative comparison in W&B.
            # Build PIL GT before normalizing ref_video to [0, 1] for metrics.
            ref_video_pil = None
            if video_pil is not None:
                gt_pil = None
                if ref_video is not None:
                    gt_uint8 = ref_video.round().clamp(0, 255).to(torch.uint8)
                    ref_video_pil = [
                        Image.fromarray(frame.permute(1, 2, 0).cpu().numpy())
                        for frame in gt_uint8
                    ]
                    gt_pil = ref_video_pil
                comparison_video = make_side_by_side_video(
                    video_pil, validation_artifacts[0][1], gt_pil
                )
                validation_artifacts.append(("comparison_video", comparison_video))
            elif ref_video is not None:
                gt_uint8 = ref_video.round().clamp(0, 255).to(torch.uint8)
                ref_video_pil = [
                    Image.fromarray(frame.permute(1, 2, 0).cpu().numpy())
                    for frame in gt_uint8
                ]

            if ref_video is not None:
                ref_video = ref_video.to(torch.float32).clamp(0, 255) / 255.0
            
            if self.eval_metric_list is not None:
                results_dict = evaluate_video_metrics(
                    pred_video=validation_artifacts_tensor,
                    ref_video=ref_video,
                    models=self.eval_metric_list,
                    device=self.accelerator.device,
                    name=name_file,
                )
                all_processes_metrics.append(results_dict)
                logger.info(
                    f"Validation progress [{i + 1}/{num_validation_samples}] on rank "
                    f"{accelerator.process_index}: scored {name_file}: {results_dict}",
                    main_process_only=False,
                )

            prompt_filename = string_to_filename(prompt)[:25]
            # Calculate hash of reversed prompt as a unique identifier
            reversed_prompt = prompt[::-1]
            hash_suffix = hashlib.md5(reversed_prompt.encode()).hexdigest()[:5]

            artifacts = {
                "image": {"type": "image", "value": image},
                "video": {"type": "video", "value": video_pil},
                "reference": {"type": "video", "value": ref_video_pil},
            }
            for i, (artifact_type, artifact_value) in enumerate(validation_artifacts):
                artifacts.update(
                    {f"artifact_{i}": {"type": artifact_type, "value": artifact_value}}
                )
            logger.debug(
                f"Validation artifacts on process {accelerator.process_index}: {list(artifacts.keys())}",
                main_process_only=False,
            )

            for key, value in list(artifacts.items()):
                artifact_type = value["type"]
                artifact_value = value["value"]
                if artifact_type not in ["image", "video", "comparison_video"] or artifact_value is None:
                    continue

                extension = "png" if artifact_type == "image" else "mp4"
                base_path = self.args.output_dir / "validation_res" / f'Step-{step}'
                subfolder = "validation" if key.startswith("artifact_") else (
                    "reference" if key == "reference" else "origin"
                )
                save_path = base_path / subfolder
                save_path.mkdir(parents=True, exist_ok=True)
                filename = f"{accelerator.process_index}-{key}-{name_file}-{prompt_filename}-{hash_suffix}.{extension}"
                filename = str(save_path / filename)

                if artifact_type == "image":
                    logger.debug(f"Saving image to {filename}")
                    artifact_value.save(filename)
                    artifact_value = wandb.Image(filename)
                elif artifact_type in ["video", "comparison_video"]:
                    logger.debug(f"Saving video to {filename}")
                    export_to_video(artifact_value, filename, fps=self.args.gen_fps)
                    if artifact_type == "comparison_video":
                        caption = f"LR | SR output | GT — {prompt}" if ref_video is not None else f"LR | SR output — {prompt}"
                    else:
                        caption = prompt
                    artifact_value = wandb.Video(filename, caption=caption)

                all_processes_artifacts.append(artifact_value)

        all_artifacts = gather_object(all_processes_artifacts)
        all_metrics = gather_object(all_processes_metrics)

        if accelerator.is_main_process:
            if self.eval_metric_list is not None:
                metric_names = all_metrics[0].keys()
                averaged_metrics = {
                    name: round(np.mean([m[name] for m in all_metrics]), 4) for name in metric_names
                }
                metrics_logs = {}
                for k, v in averaged_metrics.items():
                    metrics_logs[k] = v
                logger.info(f"Validation metrics: {json.dumps(metrics_logs, indent=4)}")
                accelerator.log(metrics_logs, step=step)
            
            tracker_key = "validation"
            for tracker in accelerator.trackers:
                if tracker.name == "wandb":
                    image_artifacts = [
                        artifact for artifact in all_artifacts if isinstance(artifact, wandb.Image)
                    ]
                    video_artifacts = [
                        artifact for artifact in all_artifacts if isinstance(artifact, wandb.Video)
                    ]
                    tracker.log(
                        {
                            tracker_key: {"images": image_artifacts, "videos": video_artifacts},
                        },
                        step=step,
                    )

        ##########  Clean up  ##########
        if self.state.using_deepspeed:
            del pipe
            # Unload models except those needed for training
            self.__move_components_to_cpu(unload_list=self.UNLOAD_LIST)
        else:
            pipe.remove_all_hooks()
            del pipe
            # Load models except those not needed for training
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=self.UNLOAD_LIST
            )
            self.components.transformer.to(self.accelerator.device, dtype=self.state.weight_dtype)

            # Change trainable weights back to fp32 to keep with dtype after prepare the model
            cast_training_params([self.components.transformer], dtype=torch.float32)

        free_memory()
        accelerator.wait_for_everyone()
        ################################

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after validation end: {json.dumps(memory_statistics, indent=4)}")
        torch.cuda.reset_peak_memory_stats(accelerator.device)

        torch.set_grad_enabled(True)
        self.components.transformer.train()

    def fit(self):
        self.check_setting()
        self.prepare_models()
        self.prepare_dataset()
        self.prepare_trainable_parameters()
        self.prepare_optimizer()
        self.prepare_for_training()
        if self.args.do_validation:
            self.prepare_for_validation()
        self.prepare_trackers()
        self.train()

    def collate_fn(self, examples: List[Dict[str, Any]]):
        raise NotImplementedError

    def load_components(self) -> Components:
        raise NotImplementedError

    def initialize_pipeline(self) -> DiffusionPipeline:
        raise NotImplementedError

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        # shape of input video: [B, C, F, H, W], where B = 1
        # shape of output video: [B, C', F', H', W'], where B = 1
        raise NotImplementedError

    def encode_text(self, text: str) -> torch.Tensor:
        # shape of output text: [batch size, sequence length, embedding dimension]
        raise NotImplementedError

    def compute_loss(self, batch) -> torch.Tensor:
        raise NotImplementedError

    def validation_step(self) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        raise NotImplementedError

    def __get_training_dtype(self) -> torch.dtype:
        if self.args.mixed_precision == "no":
            return _DTYPE_MAP["fp32"]
        elif self.args.mixed_precision == "fp16":
            return _DTYPE_MAP["fp16"]
        elif self.args.mixed_precision == "bf16":
            return _DTYPE_MAP["bf16"]
        else:
            raise ValueError(f"Invalid mixed precision: {self.args.mixed_precision}")

    def __move_components_to_device(self, dtype, ignore_list: List[str] = []):
        ignore_list = set(ignore_list)
        components = self.components.model_dump()
        for name, component in components.items():
            if not isinstance(component, type) and hasattr(component, "to"):
                if name not in ignore_list:
                    setattr(
                        self.components, name, component.to(self.accelerator.device, dtype=dtype)
                    )

    def __move_components_to_cpu(self, unload_list: List[str] = []):
        unload_list = set(unload_list)
        components = self.components.model_dump()
        for name, component in components.items():
            if not isinstance(component, type) and hasattr(component, "to"):
                if name in unload_list:
                    setattr(self.components, name, component.to("cpu"))

    def __prepare_saving_loading_hooks(self, transformer_lora_config):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if self.accelerator.is_main_process:
                transformer_lora_layers_to_save = None
                depth_residual_to_save = None
                depth_cross_attn_to_save = None
                motion_cross_attn_to_save = None
                history_cross_attn_to_save = None
                for model in models:
                    unwrapped = unwrap_model(self.accelerator, model)
                    if isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.transformer)),
                    ):
                        if self.args.training_type == "sft":
                            from finetune.models.dove.sft_utils import SFT_FILE, sft_state_dict
                            torch.save(sft_state_dict(unwrapped), Path(output_dir) / SFT_FILE)
                        else:
                            transformer_lora_layers_to_save = get_peft_model_state_dict(unwrapped)
                        if self.args.temporal_patch_one:
                            from finetune.models.dove.temporal_patch import PATCH_IO_FILE, patch_io_state_dict
                            torch.save(patch_io_state_dict(unwrapped), Path(output_dir) / PATCH_IO_FILE)
                    elif self.components.depth_residual is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.depth_residual)),
                    ):
                        depth_residual_to_save = unwrapped.state_dict()
                    elif self.components.depth_cross_attn is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.depth_cross_attn)),
                    ):
                        depth_cross_attn_to_save = unwrapped.state_dict()
                    elif self.components.motion_cross_attn is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.motion_cross_attn)),
                    ):
                        motion_cross_attn_to_save = unwrapped.state_dict()
                    elif self.components.history_cross_attn is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.history_cross_attn)),
                    ):
                        history_cross_attn_to_save = unwrapped
                    else:
                        raise ValueError(f"Unexpected save model: {model.__class__}")

                    # make sure to pop weight so that corresponding model is not saved again
                    if weights:
                        weights.pop()

                if transformer_lora_layers_to_save is not None:
                    self.components.pipeline_cls.save_lora_weights(
                        output_dir,
                        transformer_lora_layers=transformer_lora_layers_to_save,
                    )
                if depth_residual_to_save is not None:
                    torch.save(depth_residual_to_save, Path(output_dir) / "depth_residual.pt")
                if depth_cross_attn_to_save is not None:
                    torch.save(depth_cross_attn_to_save, Path(output_dir) / "depth_cross_attn.pt")
                if motion_cross_attn_to_save is not None:
                    torch.save(motion_cross_attn_to_save, Path(output_dir) / "motion_cross_attn.pt")
                if history_cross_attn_to_save is not None:
                    from finetune.models.dove.history_cross_attn import save_history_cross_attn
                    save_history_cross_attn(history_cross_attn_to_save, output_dir)

        def load_model_hook(models, input_dir):
            if not self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                while len(models) > 0:
                    model = models.pop()
                    unwrapped = unwrap_model(self.accelerator, model)
                    if isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.transformer)),
                    ):
                        transformer_ = unwrapped
                    elif self.components.depth_residual is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.depth_residual)),
                    ):
                        residual_path = Path(input_dir) / "depth_residual.pt"
                        if residual_path.is_file():
                            from finetune.models.dove.depth_residual import load_depth_residual
                            load_depth_residual(unwrapped, residual_path)
                        continue
                    elif self.components.depth_cross_attn is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.depth_cross_attn)),
                    ):
                        cross_path = Path(input_dir) / "depth_cross_attn.pt"
                        if cross_path.is_file():
                            from finetune.models.dove.depth_cross_attn import load_depth_cross_attn
                            load_depth_cross_attn(unwrapped, cross_path)
                        continue
                    elif self.components.motion_cross_attn is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.motion_cross_attn)),
                    ):
                        motion_path = Path(input_dir) / "motion_cross_attn.pt"
                        if motion_path.is_file():
                            from finetune.models.dove.motion_cross_attn import load_motion_cross_attn
                            load_motion_cross_attn(unwrapped, motion_path)
                        continue
                    elif self.components.history_cross_attn is not None and isinstance(
                        unwrapped,
                        type(unwrap_model(self.accelerator, self.components.history_cross_attn)),
                    ):
                        history_path = Path(input_dir) / "history_cross_attn.pt"
                        if history_path.is_file():
                            from finetune.models.dove.history_cross_attn import load_history_cross_attn
                            load_history_cross_attn(unwrapped, history_path)
                        continue
                    else:
                        raise ValueError(
                            f"Unexpected save model: {unwrapped.__class__}"
                        )
            else:
                transformer_ = unwrap_model(
                    self.accelerator, self.components.transformer
                ).__class__.from_pretrained(self.args.model_path, subfolder="transformer")
                transformer_.add_adapter(transformer_lora_config)

            if self.args.temporal_patch_one and (Path(input_dir) / "patch_io.pt").is_file():
                from finetune.models.dove.temporal_patch import load_patch_io
                load_patch_io(transformer_, input_dir)
            lora_state_dict = self.components.pipeline_cls.lora_state_dict(input_dir)
            transformer_state_dict = {
                f'{k.replace("transformer.", "")}': v
                for k, v in lora_state_dict.items()
                if k.startswith("transformer.")
            }
            incompatible_keys = set_peft_model_state_dict(
                transformer_, transformer_state_dict, adapter_name="default"
            )
            if incompatible_keys is not None:
                # check only for unexpected keys
                unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                if unexpected_keys:
                    logger.warning(
                        f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                        f" {unexpected_keys}. "
                    )
            residual_path = Path(input_dir) / "depth_residual.pt"
            if self.components.depth_residual is not None and residual_path.is_file():
                from finetune.models.dove.depth_residual import load_depth_residual
                load_depth_residual(
                    unwrap_model(self.accelerator, self.components.depth_residual),
                    residual_path,
                )
            cross_path = Path(input_dir) / "depth_cross_attn.pt"
            if self.components.depth_cross_attn is not None and cross_path.is_file():
                from finetune.models.dove.depth_cross_attn import load_depth_cross_attn
                load_depth_cross_attn(
                    unwrap_model(self.accelerator, self.components.depth_cross_attn),
                    cross_path,
                )
            motion_path = Path(input_dir) / "motion_cross_attn.pt"
            if self.components.motion_cross_attn is not None and motion_path.is_file():
                from finetune.models.dove.motion_cross_attn import load_motion_cross_attn
                load_motion_cross_attn(
                    unwrap_model(self.accelerator, self.components.motion_cross_attn),
                    motion_path,
                )
            if (
                self.components.depth_cross_attn is not None
                or self.components.motion_cross_attn is not None
                or self.components.history_cross_attn is not None
            ):
                from finetune.models.dove.depth_cross_attn import install_depth_cross_attn_processors
                install_depth_cross_attn_processors(
                    unwrap_model(self.accelerator, self.components.transformer),
                    _unwrap_or_none(self.accelerator, self.components.depth_cross_attn),
                    _unwrap_or_none(self.accelerator, self.components.motion_cross_attn),
                    causal=self.args.causal_attention,
                    history_conditioner=_unwrap_or_none(self.accelerator, self.components.history_cross_attn),
                )

        self.accelerator.register_save_state_pre_hook(save_model_hook)
        self.accelerator.register_load_state_pre_hook(load_model_hook)

    def __maybe_save_checkpoint(self, global_step: int, must_save: bool = False):
        if (
            self.accelerator.distributed_type == DistributedType.DEEPSPEED
            or self.accelerator.is_main_process
        ):
            if must_save or global_step % self.args.checkpointing_steps == 0:
                # for training
                save_path = get_intermediate_ckpt_path(
                    checkpointing_limit=self.args.checkpointing_limit,
                    step=global_step,
                    output_dir=self.args.output_dir,
                )
                self.accelerator.save_state(save_path, safe_serialization=True)

    def save_args_and_state(self):
        output_path = Path(self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        save_dict = {
            "args": {k: str(v) for k, v in vars(self.args).items()},
            "state": {k: str(v) for k, v in vars(self.state).items()},
        }
        import yaml
        with open(output_path / "args.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(save_dict, f, sort_keys=False)

        ds_config = getattr(self.accelerator.state.deepspeed_plugin, "deepspeed_config", None)
        if ds_config is not None:
            config_path = output_path / "deepspeed_config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(ds_config, f, indent=2)

    def save_trainable_param_status(self):
        param_status = {}

        for name, param in self.components.transformer.named_parameters():
            param_status[f"transformer.{name}"] = "trainable" if param.requires_grad else "frozen"
        if self.components.depth_residual is not None:
            for name, param in self.components.depth_residual.named_parameters():
                param_status[f"depth_residual.{name}"] = (
                    "trainable" if param.requires_grad else "frozen"
                )
        if self.components.depth_cross_attn is not None:
            for name, param in self.components.depth_cross_attn.named_parameters():
                param_status[f"depth_cross_attn.{name}"] = (
                    "trainable" if param.requires_grad else "frozen"
                )
        if self.components.history_cross_attn is not None:
            for name, param in self.components.history_cross_attn.named_parameters():
                param_status[f"history_cross_attn.{name}"] = (
                    "trainable" if param.requires_grad else "frozen"
                )
        if self.components.motion_cross_attn is not None:
            for name, param in self.components.motion_cross_attn.named_parameters():
                param_status[f"motion_cross_attn.{name}"] = (
                    "trainable" if param.requires_grad else "frozen"
                )
        output_path = Path(self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        save_path = output_path / "trainable_params.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(param_status, f, indent=2)

        print(f"Saved parameter trainability info to {save_path}")
