"""Unit checks for memory-augmented self-attention (finetune/models/dove/history_memory.py)."""
import math
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn as nn
from diffusers.models.embeddings import CogVideoXPatchEmbed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove.history_cross_attn import (  # noqa: E402
    HISTORY_FILE, build_history_cross_attn_from_checkpoint, save_history_cross_attn,
)
from finetune.models.dove.history_memory import HistoryMemoryKV  # noqa: E402

torch.manual_seed(0)
D, HD, L, S, C = 128, 32, 2, 4, 16
H = D // HD
mod = HistoryMemoryKV(D, L, head_dim=HD, history_frames=S, pool=2, patch_size=2, adapter_rank=8, bias_init=-1.0)
for u in mod.up:  # make the adapters non-trivial
    nn.init.normal_(u.weight, std=0.05)
mod.bias_raw.data.normal_(-0.2, 0.1)
attn = types.SimpleNamespace(to_k=nn.Linear(D, D, bias=False), to_v=nn.Linear(D, D, bias=False), norm_k=nn.LayerNorm(HD))
pe = CogVideoXPatchEmbed(patch_size=2, patch_size_t=1, in_channels=C, embed_dim=D, text_embed_dim=24,
                         bias=False, sample_width=8, sample_height=8, sample_frames=9, use_positional_embeddings=False,
                         use_learned_positional_embeddings=False)

# 1. patch embedding of one frame == manual patchify then proj in (C, pt, p, p) order
lat = torch.randn(3, C, 8, 8)
tok, (gh, gw) = mod.encode_frames(pe, lat.clone())
mod_nopool = HistoryMemoryKV(D, L, head_dim=HD, history_frames=S, pool=1, patch_size=2)
raw, _ = mod_nopool.encode_frames(pe, lat.clone())
manual = lat.reshape(3, C, 4, 2, 4, 2).permute(0, 2, 4, 1, 3, 5).reshape(3, 16, C * 4)
assert torch.allclose(raw, pe.proj(manual), atol=1e-5), "patch embedding order mismatch"
assert (gh, gw) == (2, 2) and tok.shape == (3, 4, D), tok.shape
print("patch embedding path matches manual patchify; pooled grid", (gh, gw))

# 2. attention with memory == explicit softmax with logit bias
Bq, Nq = 1, 20
q, k, v = (torch.randn(Bq, H, Nq, HD) for _ in range(3))
kw = mod.attention_kwargs(lat, torch.tensor([[-1, 0, 1, 2]]), patch_embed=pe)
mem = mod.memory_kv(1, attn, kw["history_tokens"], kw["history_index"], kw["history_rope"], dtype=torch.float32)
mk, mv, mb = mem
assert mk.shape[2] == 3 * 4, "the missing slot is dropped at batch 1"
got = mod.attend_with_memory(q, k, v, mem)
kk, vv = torch.cat([mk, k], 2), torch.cat([mv, v], 2)
logits = q @ kk.transpose(-1, -2) / math.sqrt(HD)
logits[..., : mk.shape[2]] += mb[:, :, None, :]
ref = logits.softmax(-1) @ vv
print("bias trick vs explicit softmax: max err", (got - ref).abs().max().item())
assert torch.allclose(got, ref, atol=1e-5)

# 3. batch>1: a masked slot equals dropping it
idx2 = torch.tensor([[-1, 0, 1, 2], [0, 1, 2, -1]])
mem2 = mod.memory_kv(1, attn, kw["history_tokens"], idx2, kw["history_rope"], dtype=torch.float32)
got2 = mod.attend_with_memory(q.expand(2, -1, -1, -1), k.expand(2, -1, -1, -1), v.expand(2, -1, -1, -1), mem2)
solo = mod.attend_with_memory(q, k, v, mod.memory_kv(1, attn, kw["history_tokens"], idx2[:1], kw["history_rope"], dtype=torch.float32))
print("masked slot vs dropped slot: max err", (got2[:1] - solo).abs().max().item())
assert torch.allclose(got2[:1], solo, atol=1e-4)

# 4. no valid slot -> None (plain attention)
assert mod.memory_kv(0, attn, kw["history_tokens"], torch.full((1, S), -1), kw["history_rope"], dtype=torch.float32) is None
# 5. a very negative bias recovers plain attention
mod.bias_raw.data.fill_(-1000.0)
mem_off = mod.memory_kv(0, attn, kw["history_tokens"], kw["history_index"].clamp(min=0), kw["history_rope"], dtype=torch.float32)
plain = torch.nn.functional.scaled_dot_product_attention(q, k, v)
assert torch.allclose(mod.attend_with_memory(q, k, v, mem_off), plain, atol=1e-5)
print("bias -> -inf gives plain self-attention")

# 6. checkpoint round trip, kind dispatch
with tempfile.TemporaryDirectory() as d:
    save_history_cross_attn(mod, d)
    back = build_history_cross_attn_from_checkpoint(Path(d) / HISTORY_FILE)
    assert isinstance(back, HistoryMemoryKV) and all(torch.equal(a, b) for a, b in zip(mod.state_dict().values(), back.state_dict().values()))
print("checkpoint round trip ok")
