"""History as memory-augmented self-attention (one softmax over the current frame and the past frames).

The DiT sees one token grid (the frame being generated). Each block's self-attention keys/values are
extended with keys/values of the previous ``history_frames`` low-res frames:

    O_t = Attention(Q_t, [K_M; K_t], [V_M; V_t])

* Memory tokens are the DiT's own patch embedding of each past LR latent (the same token space the
  current frame starts in), average-pooled ``pool`` x ``pool`` for fewer keys.
* Per layer, the tokens go through a LayerNorm (learned affine, initialised by ``init_norms_from_modulation`` to the
  block's own timestep-modulated ``norm1``) and a zero-initialised low-rank residual
  adapter, then through that layer's own ``to_k`` / ``to_v`` (LoRA included), ``norm_k`` and RoPE. The
  current frame sits at temporal position ``history_frames`` and slot ``j`` (oldest first) at ``j``, so a
  query sees history at the relative offsets it saw explicit context tokens.
* A learned bias per (layer, head) is added to the memory logits and starts low, so the pretrained
  attention is barely disturbed at the start. Missing slots get a large negative bias. The bias rides in an
  extra key dimension (queries carry a 1 there), so no attention mask is materialised and fused kernels stay usable.

Checkpoints store the hyperparameters next to the weights (``history_cross_attn.pt``, ``kind="memory"``).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb

from .history_cross_attn import _cell_centers, rotary_for_positions

_PAD = 8  # extra head-dim columns: 1 carries the logit bias, the rest are zero (keeps the dim a multiple of 8)
_MISSING = -1.0e4  # logit bias of an absent history slot


class HistoryMemoryKV(nn.Module):
    kind = "memory"

    def __init__(
        self,
        inner_dim: int,
        num_layers: int,
        head_dim: int = 64,
        history_frames: int = 8,
        pool: int = 2,
        patch_size: int = 2,
        adapter_rank: int = 32,
        bias_init: float = -3.0,
        bias_scale: float = 8.0,
        layer_start: int = 0,
        layer_end: int = -1,
    ) -> None:
        super().__init__()
        if inner_dim % head_dim:
            raise ValueError(f"inner_dim {inner_dim} is not a multiple of head_dim {head_dim}")
        if pool < 1 or history_frames < 1:
            raise ValueError(f"pool and history_frames must be >= 1, got {pool}, {history_frames}")
        self.config = dict(
            kind=self.kind, inner_dim=int(inner_dim), num_layers=int(num_layers), head_dim=int(head_dim),
            history_frames=int(history_frames), pool=int(pool), patch_size=int(patch_size),
            adapter_rank=int(adapter_rank), bias_init=float(bias_init), bias_scale=float(bias_scale),
            layer_start=int(layer_start), layer_end=int(layer_end),
        )
        # Memory is injected only into blocks layer_start <= i < layer_end (layer_end < 0: through the last block).
        self.layer_start = int(layer_start)
        self.layer_end = int(num_layers) if layer_end < 0 else min(int(layer_end), int(num_layers))
        if not 0 <= self.layer_start < self.layer_end:
            raise ValueError(f"Empty memory layer range [{layer_start}, {layer_end}) for {num_layers} layers")
        self.inner_dim, self.num_layers, self.head_dim = int(inner_dim), int(num_layers), int(head_dim)
        self.heads = self.inner_dim // self.head_dim
        self.history_frames, self.pool, self.patch_size = int(history_frames), int(pool), int(patch_size)
        self.bias_scale = float(bias_scale)
        self.norms = nn.ModuleList([nn.LayerNorm(inner_dim) for _ in range(num_layers)])
        self.adapter_rank = int(adapter_rank)
        if self.adapter_rank > 0:
            self.down = nn.ModuleList([nn.Linear(inner_dim, adapter_rank, bias=False) for _ in range(num_layers)])
            self.up = nn.ModuleList([nn.Linear(adapter_rank, inner_dim, bias=False) for _ in range(num_layers)])
            for down, up in zip(self.down, self.up):
                nn.init.normal_(down.weight, std=1.0 / math.sqrt(inner_dim))
                nn.init.zeros_(up.weight)
        self.bias_raw = nn.Parameter(torch.full((num_layers, self.heads), float(bias_init) / self.bias_scale))
        # Training diagnostics, off unless the trainer switches it on for a logging step.
        self.stats_enabled = False
        self.stats_queries = 128
        self._mass: dict[int, torch.Tensor] = {}

    def pop_mass_stats(self) -> dict[str, float]:
        """Memory attention mass of the last forward (mean over sampled queries), per layer thirds and overall."""
        if not self._mass:
            return {}
        layers = sorted(self._mass)
        per_layer = torch.stack([self._mass[i] for i in layers]).float()  # [L, H]
        self._mass = {}
        thirds = per_layer.chunk(3)
        out = {"mem/mass": per_layer.mean().item(), "mem/mass_max_head": per_layer.max().item()}
        for name, part in zip(("early", "mid", "late"), thirds):
            out[f"mem/mass_{name}"] = part.mean().item()
        return out

    @torch.no_grad()
    def init_norms_from_modulation(self, transformer: nn.Module, timestep: int) -> None:
        """Start each layer's memory LayerNorm as that block's ``norm1`` at ``timestep``.

        A block normalises its video tokens as ``(LN(x) * w + b) * (1 + scale) + shift``, where ``scale`` / ``shift`` come
        from the timestep embedding (``|scale|`` averages 3-4 in the middle blocks at t=399). DOVE always runs at one fixed
        timestep, so that is one affine map per layer: copying it into the memory LayerNorm makes the memory tokens enter
        ``to_k`` / ``to_v`` exactly as a context frame's tokens do at block 0, instead of ~4x too small and unshifted.
        """
        ref = transformer.time_embedding.linear_1.weight
        t = torch.tensor([int(timestep)], device=ref.device)
        emb = transformer.time_embedding(transformer.time_proj(t).to(ref.dtype))
        for i, block in enumerate(transformer.transformer_blocks):
            norm1 = block.norm1
            shift, scale = norm1.linear(norm1.silu(emb)).float().chunk(6, dim=1)[:2]
            shift, scale = shift[0], scale[0]
            ln = norm1.norm
            w = ln.weight.float() if ln.weight is not None else torch.ones_like(scale)
            b = ln.bias.float() if ln.bias is not None else torch.zeros_like(shift)
            target = self.norms[i]
            target.eps = ln.eps
            target.weight.copy_((w * (1 + scale)).to(target.weight))
            target.bias.copy_((b * (1 + scale) + shift).to(target.bias))

    # ---- tokens, once per forward pass ----------------------------------------------------------------

    def encode_frames(self, patch_embed: nn.Module, frame_latents: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """``[N,C,h,w]`` latents -> pooled patch-embedded tokens ``[N, ph*pw, D]`` and the pooled grid."""
        weight = patch_embed.proj.weight
        x = frame_latents.to(device=weight.device, dtype=weight.dtype).unsqueeze(1)  # [N,1,C,h,w]
        no_text = x.new_zeros(x.shape[0], 0, patch_embed.text_proj.in_features)
        tokens = patch_embed(no_text, x)  # [N, gh*gw, D]
        gh, gw = frame_latents.shape[-2] // self.patch_size, frame_latents.shape[-1] // self.patch_size
        if self.pool > 1:
            grid = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, gh, gw)
            grid = F.avg_pool2d(grid, self.pool, stride=self.pool, ceil_mode=True, count_include_pad=False)
            tokens = grid.flatten(2).transpose(1, 2)
            gh, gw = grid.shape[-2], grid.shape[-1]
        return tokens, (gh, gw)

    def attention_kwargs(
        self, frame_latents: torch.Tensor, index: torch.Tensor, dtype: torch.dtype | None = None,
        patch_embed: nn.Module | None = None,
    ) -> dict[str, Any]:
        """Memory for a batch of samples.

        ``frame_latents`` is ``[N,C,h,w]`` (every distinct past frame once) and ``index`` is ``[B,S]``: for each
        sample, which of those frames sit in history slots ``0..S-1`` (oldest first), or ``-1`` for a missing slot.
        """
        if patch_embed is None:
            raise ValueError("HistoryMemoryKV needs the transformer's patch_embed")
        batch, slots = index.shape
        if slots != self.history_frames:
            raise ValueError(f"Expected {self.history_frames} history slots, got {slots}")
        tokens, (gh, gw) = self.encode_frames(patch_embed, frame_latents)
        device = tokens.device
        rope = rotary_for_positions(
            self.head_dim, torch.arange(slots, device=device, dtype=torch.float32),
            _cell_centers(frame_latents.shape[-2] // self.patch_size, self.pool, device),
            _cell_centers(frame_latents.shape[-1] // self.patch_size, self.pool, device),
        )
        return {"history_tokens": tokens, "history_index": index.to(device), "history_rope": rope}

    # ---- per layer -------------------------------------------------------------------------------------

    def memory_kv(
        self, layer_idx: int, attn: Any, tokens: torch.Tensor, index: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Keys/values ``[B,H,Nm,hd]`` and per-key logit bias ``[B,H,Nm]`` for one layer, or None if no slot exists."""
        if not self.layer_start <= layer_idx < self.layer_end:
            return None
        batch, slots = index.shape
        per_frame = tokens.shape[1]
        valid = index >= 0
        if batch == 1:
            if not bool(valid.any()):
                return None
        norm = self.norms[layer_idx]
        x = norm(tokens.to(device=norm.weight.device, dtype=norm.weight.dtype))
        if self.adapter_rank > 0:
            x = x + self.up[layer_idx](F.silu(self.down[layer_idx](x)))
        x = x.to(dtype)
        k, v = attn.to_k(x), attn.to_v(x)  # [N,Np,D]
        safe = index.clamp(min=0)

        def gather(projected: torch.Tensor) -> torch.Tensor:
            out = projected[safe].reshape(batch, slots * per_frame, self.heads, self.head_dim)
            return out.transpose(1, 2)

        k, v = gather(k), gather(v)
        slot_valid = valid[:, :, None].expand(batch, slots, per_frame).reshape(batch, slots * per_frame)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        k = apply_rotary_emb(k, tuple(t.to(k.device) for t in rope))
        bias = (self.bias_scale * self.bias_raw[layer_idx]).to(k.dtype)[None, :, None].expand(batch, -1, slots * per_frame)
        if batch == 1:
            keep = slot_valid[0].nonzero(as_tuple=True)[0]
            return k[:, :, keep], v[:, :, keep], bias[:, :, keep]
        penalty = torch.where(slot_valid, 0.0, _MISSING).to(k.dtype)[:, None, :]
        return k, v, bias + penalty

    def attend_with_memory(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        memory: tuple[torch.Tensor, torch.Tensor, torch.Tensor], attention_mask: torch.Tensor | None = None,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        """Joint attention of ``query`` (all joint tokens) over ``[memory; key]``. Returns ``[B,H,Nq,hd]``."""
        if attention_mask is not None:
            raise ValueError("Memory attention does not support an attention mask")
        mem_k, mem_v, mem_bias = memory
        head_dim = query.shape[-1]
        scale = 1.0 / math.sqrt(head_dim)
        batch, heads, count, _ = query.shape
        if self.stats_enabled and layer_idx is not None:
            self._record_mass(layer_idx, query, key, memory, scale)
        ones = query.new_ones(batch, heads, count, 1)
        pad = query.new_zeros(batch, heads, count, _PAD - 1)
        q = torch.cat([query, ones, pad], dim=-1)

        def augment_keys(tensor: torch.Tensor, bias_col: torch.Tensor) -> torch.Tensor:
            zeros = tensor.new_zeros(*tensor.shape[:-1], _PAD - 1)
            return torch.cat([tensor, bias_col.unsqueeze(-1).to(tensor.dtype), zeros], dim=-1)

        mem_col = mem_bias / scale  # the kernel multiplies q.k by `scale`, so this column adds exactly mem_bias
        k_all = torch.cat([augment_keys(mem_k, mem_col), augment_keys(key, key.new_zeros(*key.shape[:-1]))], dim=2)
        v_all = torch.cat([mem_v, value], dim=2)
        v_all = torch.cat([v_all, v_all.new_zeros(*v_all.shape[:-1], _PAD)], dim=-1)
        out = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0, is_causal=False, scale=scale)
        return out[..., :head_dim]

    @torch.no_grad()
    def _record_mass(self, layer_idx: int, query: torch.Tensor, key: torch.Tensor, memory, scale: float) -> None:
        """Softmax mass on memory keys for a random subset of queries, per head ``[H]`` (stored, overwrites on recompute)."""
        mem_k, _, mem_bias = memory
        count = query.shape[2]
        pick = torch.randperm(count, device=query.device)[: self.stats_queries]
        q = query[:, :, pick].float()
        logit_mem = torch.einsum("bhqd,bhkd->bhqk", q, mem_k.float()) * scale + mem_bias.float()[:, :, None, :]
        logit_cur = torch.einsum("bhqd,bhkd->bhqk", q, key.float()) * scale
        lse_mem, lse_cur = torch.logsumexp(logit_mem, dim=-1), torch.logsumexp(logit_cur, dim=-1)
        mass = torch.sigmoid(lse_mem - lse_cur)  # [B,H,Q]
        self._mass[layer_idx] = mass.mean(dim=(0, 2))
