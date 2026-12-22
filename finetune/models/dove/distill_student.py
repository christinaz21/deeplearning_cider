"""Pruned student for distilling the causal-band DOVE DiT (CogVideoX 5B, one-step) into ~10% of its weights.

The student is an ordinary ``CogVideoXTransformer3DModel`` (same attention processors, causal band, frame K/V cache),
only narrower and shallower:

* depth: ``layers`` of the teacher's 42 blocks, evenly spaced (first and last kept),
* width: hidden ``heads * 64`` (default 24 heads = 1536, FFN stays 4x), the *same* kept heads/channels in every layer so
  the shared depth/motion conditioners (one K/V projection for all layers) stay consistent,
* the timestep is always ``sr_noise_step``, so the adaLN modulation (shift/scale/gate per block, ~19M params per block in
  the teacher) is a constant. It is folded into one learned vector per norm (``ConstModulation``).

Every kept tensor is a slice of the (LoRA-merged) teacher, so training starts from a pruned-but-related network and
distillation only has to heal it. Hidden states of a student block are exactly the kept channels of the teacher block
it came from, which gives a free, projection-less feature-matching loss (``Student.teacher_layers``).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import CogVideoXTransformer3DModel

from .depth_cross_attn import (
    DepthCrossAttnConditioner,
    install_depth_cross_attn_processors,
    load_depth_cross_attn,
    _sinusoidal_grid,
)
from .motion_cross_attn import MotionCrossAttnConditioner, build_motion_cross_attn, load_motion_cross_attn
from .sft_utils import merge_lora_into_transformer
from .temporal_patch import PATCH_IO_FILE, convert_to_patch_size_t_1, load_patch_io

STUDENT_CONFIG_FILE = "student_config.json"


@dataclass
class StudentConfig:
    layers: int = 16
    heads: int = 24
    head_dim: int = 64
    sr_noise_step: int = 399
    # Conditioner settings (must equal the teacher's).
    depth_cross_hidden: int = 32
    depth_cross_window: int = 1
    depth_cross_subpatch: int = 1
    sr_scale: int = 8
    motion_at_hr: bool = False
    use_depth: bool = True  # False = motion-only (datasets without depth, e.g. Wukong): no depth conditioner anywhere
    # Text-free student: the empty prompt and the timestep are constant, so the text stream is replaced by learned
    # per-layer text K/V (initialised from the teacher's). No text projections / FFN / output rows are computed.
    const_text: bool = True
    text_len: int = 226
    # Filled by build_student: teacher block index of every student block.
    teacher_layers: list[int] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_file(path: str | Path) -> "StudentConfig":
        return StudentConfig(**json.loads(Path(path).read_text()))


class ConstModulation(nn.Module):
    """Stands in for the adaLN ``Linear(temb) -> shift/scale/gate`` when the timestep never changes."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = nn.Parameter(value.detach().clone().float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1)


# --------------------------------------------------------------------------------------------------------------------
# Teacher
# --------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def load_teacher(
    model_path: str | Path,
    checkpoint_dir: str | Path,
    *,
    sr_scale: int = 8,
    depth_cross_hidden: int = 32,
    depth_cross_window: int = 1,
    depth_cross_subpatch: int = 1,
    motion_at_hr: bool = False,
    causal: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    use_depth: bool = True,
):
    """Base DiT + merged LoRA + patch IO + trained conditioners, processors installed. Returns (dit, depth, motion)."""
    checkpoint_dir = Path(checkpoint_dir)
    dit = CogVideoXTransformer3DModel.from_pretrained(str(model_path), subfolder="transformer", torch_dtype=dtype)
    convert_to_patch_size_t_1(dit)
    merge_lora_into_transformer(dit, checkpoint_dir)
    load_patch_io(dit, checkpoint_dir / PATCH_IO_FILE)
    cfg = dit.config
    inner = cfg.num_attention_heads * cfg.attention_head_dim
    depth = None
    if use_depth:
        depth = DepthCrossAttnConditioner(
            inner_dim=inner, num_layers=cfg.num_layers, hidden_channels=depth_cross_hidden, scale_init=0.0,
            window_radius=depth_cross_window, subpatch=depth_cross_subpatch, causal=causal,
        )
        load_depth_cross_attn(depth, checkpoint_dir / "depth_cross_attn.pt")
    motion = build_motion_cross_attn(
        dit, subpatch=depth_cross_subpatch, scale_init=0.0, window_radius=depth_cross_window,
        hidden_channels=depth_cross_hidden, sr_scale=sr_scale, motion_at_hr=motion_at_hr, causal=causal,
    )
    load_motion_cross_attn(motion, checkpoint_dir / "motion_cross_attn.pt")
    if depth is not None:
        depth.to(dtype=dtype).eval().requires_grad_(False)
    motion.to(dtype=dtype).eval().requires_grad_(False)
    dit.eval().requires_grad_(False)
    install_depth_cross_attn_processors(dit, depth, motion, causal=causal)
    return dit, depth, motion


# --------------------------------------------------------------------------------------------------------------------
# Text-free mode
# --------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def compute_text_kv(transformer: CogVideoXTransformer3DModel, prompt: torch.Tensor, sr_noise_step: int):
    """Per-layer text K (post ``norm_k``, un-rotated) and V ``[1,H,T,D]`` of the text stream for a fixed prompt/timestep.

    Text tokens only attend to text, so this stream never depends on the video. Works for the teacher and for a student
    that still has its text path.
    """
    dtype = next(transformer.parameters()).dtype
    temb = transformer.time_embedding(transformer.time_proj(torch.full((1,), sr_noise_step)).to(dtype), None)
    act = torch.nn.functional.silu(temb)
    enc = transformer.patch_embed.text_proj(prompt.to(dtype).reshape(1, prompt.shape[-2], -1))
    out = []
    for block in transformer.transformer_blocks:
        a = block.attn1
        heads = a.heads
        _, _, _, e_shift, e_scale, e_gate = block.norm1.linear(act).chunk(6, dim=1)
        x = block.norm1.norm(enc) * (1 + e_scale)[:, None] + e_shift[:, None]
        q, k, v = (f(x).view(1, -1, heads, a.to_q.out_features // heads).transpose(1, 2)
                   for f in (a.to_q, a.to_k, a.to_v))
        q, k = a.norm_q(q), a.norm_k(k)
        out.append((k.clone(), v.clone()))
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.transpose(1, 2).reshape(1, -1, a.to_q.out_features)
        enc = enc + e_gate[:, None] * a.to_out[1](a.to_out[0](o))
        _, _, _, e_shift2, e_scale2, e_gate2 = block.norm2.linear(act).chunk(6, dim=1)
        y = block.norm2.norm(enc) * (1 + e_scale2)[:, None] + e_shift2[:, None]
        enc = enc + e_gate2[:, None] * block.ff(y)
    return out


def _text_free_block_forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb=None, attention_kwargs=None):
    """CogVideoXBlock.forward on the video stream only (text K/V come from ``attn1.text_k/text_v``)."""
    attention_kwargs = attention_kwargs or {}
    shift, scale, gate = self.norm1.linear(self.norm1.silu(temb)).chunk(6, dim=1)[:3]
    norm_h = self.norm1.norm(hidden_states) * (1 + scale)[:, None] + shift[:, None]
    attn_h, _ = self.attn1(
        hidden_states=norm_h, encoder_hidden_states=encoder_hidden_states, image_rotary_emb=image_rotary_emb,
        **attention_kwargs,
    )
    hidden_states = hidden_states + gate[:, None] * attn_h
    shift, scale, gate = self.norm2.linear(self.norm2.silu(temb)).chunk(6, dim=1)[:3]
    norm_h = self.norm2.norm(hidden_states) * (1 + scale)[:, None] + shift[:, None]
    hidden_states = hidden_states + gate[:, None] * self.ff(norm_h)
    return hidden_states, encoder_hidden_states


def enable_const_text(student: CogVideoXTransformer3DModel, text_kv) -> None:
    """Switch ``student`` to text-free mode. ``text_kv``: per-block ``(k, v)`` ``[1,H,T,D]`` (trainable parameters)."""
    import types

    if len(text_kv) != len(student.transformer_blocks):
        raise ValueError("one (K, V) per block expected")
    for block, (k, v) in zip(student.transformer_blocks, text_kv):
        block.attn1.text_k = nn.Parameter(k.detach().clone().float())
        block.attn1.text_v = nn.Parameter(v.detach().clone().float())
        block.forward = types.MethodType(_text_free_block_forward, block)
    original = student.forward

    def forward(hidden_states, encoder_hidden_states, *args, **kwargs):
        # The text stream is gone: pass no text tokens, whatever the caller supplies.
        return original(hidden_states, encoder_hidden_states[:, :0], *args, **kwargs)

    student.forward = forward
    student.const_text = True


# --------------------------------------------------------------------------------------------------------------------
# Pruning
# --------------------------------------------------------------------------------------------------------------------

def _top(score: torch.Tensor, k: int) -> torch.Tensor:
    return torch.sort(torch.topk(score, k).indices).values


def _col_norm2(w: torch.Tensor) -> torch.Tensor:  # importance of the input channels of a [out, in] weight
    return w.float().pow(2).sum(0)


def _row_norm2(w: torch.Tensor) -> torch.Tensor:
    return w.float().pow(2).sum(1)


def _normalized(x: torch.Tensor) -> torch.Tensor:
    return x / x.mean().clamp_min(1e-12)


@torch.no_grad()
def select_indices(teacher: CogVideoXTransformer3DModel, cfg: StudentConfig) -> dict:
    """Which layers / residual channels / heads to keep, from weight magnitudes (no data needed)."""
    t = teacher.config
    n_t = t.num_layers
    dim_t = t.num_attention_heads * t.attention_head_dim
    dim_s = cfg.heads * cfg.head_dim
    layers = sorted({round(i * (n_t - 1) / (cfg.layers - 1)) for i in range(cfg.layers)}) if cfg.layers > 1 else [n_t // 2]
    if len(layers) != cfg.layers:
        raise ValueError(f"Could not pick {cfg.layers} distinct layers out of {n_t}")
    # Pruned-student recovery (tools/prune_layers.py): keep exactly STUDENT_KEEP_LAYERS (teacher block ids), but score the channels/heads
    # over STUDENT_SCORE_LAYERS (the ORIGINAL student's layers) so hidden/head indices equal the ones the unpruned student was trained with.
    keep_env, score_env = os.environ.get("STUDENT_KEEP_LAYERS"), os.environ.get("STUDENT_SCORE_LAYERS")
    if keep_env:
        layers = sorted(int(x) for x in keep_env.split(",") if x)
        if len(layers) != cfg.layers:
            raise ValueError(f"STUDENT_KEEP_LAYERS has {len(layers)} ids but STUDENT_LAYERS={cfg.layers}")
    score_layers = sorted(int(x) for x in score_env.split(",") if x) if score_env else layers
    blocks = teacher.transformer_blocks

    hid = torch.zeros(dim_t)
    head_score = torch.zeros(t.num_attention_heads)
    for i in score_layers:
        b = blocks[i]
        a = b.attn1
        hid += _normalized(_col_norm2(a.to_q.weight) + _col_norm2(a.to_k.weight) + _col_norm2(a.to_v.weight))
        hid += _normalized(_col_norm2(b.ff.net[0].proj.weight))
        hid += _normalized(_row_norm2(a.to_out[0].weight)) + _normalized(_row_norm2(b.ff.net[2].weight))
        hd = t.attention_head_dim
        qkv = sum(_row_norm2(w).view(-1, hd).sum(1) for w in (a.to_q.weight, a.to_k.weight, a.to_v.weight))
        out = a.to_out[0].weight.float().pow(2).sum(0).view(-1, hd).sum(1)
        head_score += _normalized(qkv * out)
    hid += _normalized(_row_norm2(teacher.patch_embed.proj.weight))
    hid += _normalized(_col_norm2(teacher.proj_out.weight))
    return {
        "layers": layers,
        "hidden": _top(hid, dim_s),
        "heads": _top(head_score, cfg.heads),
    }


def _head_cols(heads: torch.Tensor, head_dim: int) -> torch.Tensor:
    return (heads[:, None] * head_dim + torch.arange(head_dim)[None]).flatten()


@torch.no_grad()
def build_student(teacher: CogVideoXTransformer3DModel, cfg: StudentConfig, dtype: torch.dtype = torch.float32):
    """Slice ``teacher`` into a student DiT. Returns ``(student, idx)``; ``idx`` has the kept layer/channel/head ids."""
    t = teacher.config
    idx = select_indices(teacher, cfg)
    cfg.teacher_layers = list(idx["layers"])
    hid, heads = idx["hidden"], idx["heads"]
    hcols = _head_cols(heads, t.attention_head_dim)
    dim_s = cfg.heads * cfg.head_dim
    ff_s = 4 * dim_s

    student = CogVideoXTransformer3DModel(
        num_attention_heads=cfg.heads, attention_head_dim=cfg.head_dim, in_channels=t.in_channels,
        out_channels=t.out_channels, flip_sin_to_cos=t.flip_sin_to_cos, freq_shift=t.freq_shift,
        time_embed_dim=t.time_embed_dim, ofs_embed_dim=None, text_embed_dim=t.text_embed_dim,
        num_layers=cfg.layers, dropout=t.dropout, attention_bias=t.attention_bias, sample_width=t.sample_width,
        sample_height=t.sample_height, sample_frames=t.sample_frames, patch_size=t.patch_size, patch_size_t=1,
        temporal_compression_ratio=t.temporal_compression_ratio, max_text_seq_length=t.max_text_seq_length,
        activation_fn=t.activation_fn, timestep_activation_fn=t.timestep_activation_fn,
        norm_elementwise_affine=t.norm_elementwise_affine, norm_eps=t.norm_eps,
        spatial_interpolation_scale=t.spatial_interpolation_scale,
        temporal_interpolation_scale=t.temporal_interpolation_scale,
        use_rotary_positional_embeddings=t.use_rotary_positional_embeddings,
        use_learned_positional_embeddings=t.use_learned_positional_embeddings, patch_bias=t.patch_bias,
    ).to(dtype)

    def put(dst: nn.Parameter, src: torch.Tensor) -> None:
        if dst.shape != src.shape:
            raise ValueError(f"shape {tuple(dst.shape)} != {tuple(src.shape)}")
        dst.copy_(src.to(dst.dtype))

    # Constant temb for the fixed timestep: modulation values are linear(silu(temb)).
    temb = teacher.time_embedding(teacher.time_proj(torch.full((1,), cfg.sr_noise_step)).to(next(teacher.parameters()).dtype))
    act = torch.nn.functional.silu(temb.float())

    def modulation(linear: nn.Linear, chunks: int) -> torch.Tensor:
        out = act @ linear.weight.float().T + linear.bias.float()
        return out.view(chunks, -1)[:, hid].reshape(-1)

    put(student.patch_embed.proj.weight, teacher.patch_embed.proj.weight[hid])
    if teacher.patch_embed.proj.bias is not None:
        put(student.patch_embed.proj.bias, teacher.patch_embed.proj.bias[hid])
    put(student.patch_embed.text_proj.weight, teacher.patch_embed.text_proj.weight[hid])
    put(student.patch_embed.text_proj.bias, teacher.patch_embed.text_proj.bias[hid])
    put(student.norm_final.weight, teacher.norm_final.weight[hid])
    put(student.norm_final.bias, teacher.norm_final.bias[hid])
    put(student.norm_out.norm.weight, teacher.norm_out.norm.weight[hid])
    put(student.norm_out.norm.bias, teacher.norm_out.norm.bias[hid])
    student.norm_out.linear = ConstModulation(modulation(teacher.norm_out.linear, 2))
    put(student.proj_out.weight, teacher.proj_out.weight[:, hid])
    put(student.proj_out.bias, teacher.proj_out.bias)

    for s_blk, k in zip(student.transformer_blocks, idx["layers"]):
        tb = teacher.transformer_blocks[k]
        for name in ("norm1", "norm2"):
            s_n, t_n = getattr(s_blk, name), getattr(tb, name)
            put(s_n.norm.weight, t_n.norm.weight[hid])
            put(s_n.norm.bias, t_n.norm.bias[hid])
            s_n.linear = ConstModulation(modulation(t_n.linear, 6))
        sa, ta = s_blk.attn1, tb.attn1
        for name in ("to_q", "to_k", "to_v"):
            put(getattr(sa, name).weight, getattr(ta, name).weight[hcols][:, hid])
            put(getattr(sa, name).bias, getattr(ta, name).bias[hcols])
        put(sa.to_out[0].weight, ta.to_out[0].weight[hid][:, hcols])
        put(sa.to_out[0].bias, ta.to_out[0].bias[hid])
        put(sa.norm_q.weight, ta.norm_q.weight)
        put(sa.norm_q.bias, ta.norm_q.bias)
        put(sa.norm_k.weight, ta.norm_k.weight)
        put(sa.norm_k.bias, ta.norm_k.bias)
        w1, w2 = tb.ff.net[0].proj, tb.ff.net[2]
        ff = _top(_row_norm2(w1.weight) * _col_norm2(w2.weight), ff_s)
        put(s_blk.ff.net[0].proj.weight, w1.weight[ff][:, hid])
        put(s_blk.ff.net[0].proj.bias, w1.bias[ff])
        put(s_blk.ff.net[2].weight, w2.weight[hid][:, ff])
        put(s_blk.ff.net[2].bias, w2.bias[hid])
    return student, idx


@torch.no_grad()
def build_student_conditioners(teacher_depth, teacher_motion, student: CogVideoXTransformer3DModel, cfg: StudentConfig, idx: dict):
    """Depth/motion conditioners for the student, sliced from the teacher's (shared K/V, per-layer scale)."""
    hid, hcols = idx["hidden"], _head_cols(idx["heads"], 64)
    dim_s = cfg.heads * cfg.head_dim
    depth = None
    if cfg.use_depth:
        depth = DepthCrossAttnConditioner(
            inner_dim=dim_s, num_layers=cfg.layers, hidden_channels=cfg.depth_cross_hidden, scale_init=0.0,
            window_radius=cfg.depth_cross_window, subpatch=cfg.depth_cross_subpatch, causal=True,
        )
    motion = build_motion_cross_attn(
        student, subpatch=cfg.depth_cross_subpatch, scale_init=0.0, window_radius=cfg.depth_cross_window,
        hidden_channels=cfg.depth_cross_hidden, sr_scale=cfg.sr_scale, motion_at_hr=cfg.motion_at_hr, causal=True,
    )
    layers = torch.tensor(idx["layers"])
    teacher_inner = teacher_depth.inner_dim if teacher_depth is not None else teacher_motion.inner_dim
    for s, t in ((depth, teacher_depth), (motion, teacher_motion)):
        if s is None:
            continue
        ts = {k: v.float() for k, v in t.state_dict().items()}
        state = {}
        for key, tensor in s.state_dict().items():
            src = ts[key]
            if key == "scale_raw":
                src = src[layers]
            elif key == "encoder.proj.weight":
                src = src[hid]
            elif key == "encoder.proj.bias":
                src = src[hid]
            elif key in ("to_k.weight", "to_v.weight"):
                src = src[hcols][:, hid]
            elif key == "to_out.weight":
                src = src[hid][:, hcols]
            elif key == "to_out.bias":
                src = src[hid]
            elif key == "encoder.global_embed":
                src = src[..., hid]
            if src.shape != tensor.shape:
                raise ValueError(f"conditioner {key}: {tuple(src.shape)} != {tuple(tensor.shape)}")
            state[key] = src.clone()
        s.load_state_dict(state)
        s.encoder.pos_dim = teacher_inner
        s.encoder.pos_select = hid.clone()
    return depth, motion


def build_student_bundle(teacher, teacher_depth, teacher_motion, cfg: StudentConfig, prompt: torch.Tensor | None = None):
    student, idx = build_student(teacher, cfg)
    if cfg.const_text:
        if prompt is None:
            raise ValueError("const_text needs the (empty) prompt embedding to precompute the text K/V")
        cfg.text_len = int(prompt.shape[-2])
        heads = idx["heads"]
        kv = compute_text_kv(teacher, prompt, cfg.sr_noise_step)
        enable_const_text(student, [(kv[k][0][:, heads], kv[k][1][:, heads]) for k in idx["layers"]])
    depth, motion = build_student_conditioners(teacher_depth, teacher_motion, student, cfg, idx)
    install_depth_cross_attn_processors(student, depth, motion, causal=True)
    return student, depth, motion, idx


def count_params(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules if m is not None for p in m.parameters())


# --------------------------------------------------------------------------------------------------------------------
# Re-creating a trained student for inference
# --------------------------------------------------------------------------------------------------------------------

def student_skeleton(teacher_config, cfg: StudentConfig) -> tuple[CogVideoXTransformer3DModel, DepthCrossAttnConditioner, MotionCrossAttnConditioner]:
    """Empty student (right shapes, ConstModulation in place) from the teacher's config + a StudentConfig."""

    class _Stub:  # build_student only reads these from a teacher
        pass

    t = teacher_config
    dim_s = cfg.heads * cfg.head_dim
    student = CogVideoXTransformer3DModel(
        num_attention_heads=cfg.heads, attention_head_dim=cfg.head_dim, in_channels=t["in_channels"],
        out_channels=t["out_channels"], flip_sin_to_cos=t["flip_sin_to_cos"], freq_shift=t["freq_shift"],
        time_embed_dim=t["time_embed_dim"], ofs_embed_dim=None, text_embed_dim=t["text_embed_dim"],
        num_layers=cfg.layers, dropout=t["dropout"], attention_bias=t["attention_bias"], sample_width=t["sample_width"],
        sample_height=t["sample_height"], sample_frames=t["sample_frames"], patch_size=t["patch_size"], patch_size_t=1,
        temporal_compression_ratio=t["temporal_compression_ratio"], max_text_seq_length=t["max_text_seq_length"],
        activation_fn=t["activation_fn"], timestep_activation_fn=t["timestep_activation_fn"],
        norm_elementwise_affine=t["norm_elementwise_affine"], norm_eps=t["norm_eps"],
        spatial_interpolation_scale=t["spatial_interpolation_scale"],
        temporal_interpolation_scale=t["temporal_interpolation_scale"],
        use_rotary_positional_embeddings=t["use_rotary_positional_embeddings"],
        use_learned_positional_embeddings=t["use_learned_positional_embeddings"], patch_bias=t["patch_bias"],
    )
    student.norm_out.linear = ConstModulation(torch.zeros(2 * dim_s))
    for blk in student.transformer_blocks:
        blk.norm1.linear = ConstModulation(torch.zeros(6 * dim_s))
        blk.norm2.linear = ConstModulation(torch.zeros(6 * dim_s))
    if cfg.const_text:
        zeros = torch.zeros(1, cfg.heads, cfg.text_len, cfg.head_dim)
        enable_const_text(student, [(zeros, zeros)] * cfg.layers)
    depth = None
    if cfg.use_depth:
        depth = DepthCrossAttnConditioner(
            inner_dim=dim_s, num_layers=cfg.layers, hidden_channels=cfg.depth_cross_hidden, scale_init=0.0,
            window_radius=cfg.depth_cross_window, subpatch=cfg.depth_cross_subpatch, causal=True,
        )
    motion = build_motion_cross_attn(
        student, subpatch=cfg.depth_cross_subpatch, scale_init=0.0, window_radius=cfg.depth_cross_window,
        hidden_channels=cfg.depth_cross_hidden, sr_scale=cfg.sr_scale, motion_at_hr=cfg.motion_at_hr, causal=True,
    )
    return student, depth, motion
