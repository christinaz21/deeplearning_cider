from typing import Any

from pydantic import BaseModel


class Components(BaseModel):
    # pipeline cls
    pipeline_cls: Any = None

    # Tokenizers
    tokenizer: Any = None
    tokenizer_2: Any = None
    tokenizer_3: Any = None

    # Text encoders
    text_encoder: Any = None
    text_encoder_2: Any = None
    text_encoder_3: Any = None

    # Autoencoder
    vae: Any = None

    # Denoiser
    transformer: Any = None
    unet: Any = None

    # Optional trainable depth residual encoder (latent-space conditioning)
    depth_residual: Any = None

    # Optional trainable depth cross-attn conditioner (DiT attention-space)
    depth_cross_attn: Any = None

    # Optional trainable low-resolution motion cross-attn conditioner
    motion_cross_attn: Any = None

    # Optional trainable history cross-attn conditioner (past low-res frames)
    history_cross_attn: Any = None

    # Scheduler
    scheduler: Any = None
