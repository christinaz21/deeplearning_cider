"""Check HistoryMemoryKV.init_norms_from_modulation: after it, each layer's memory LayerNorm maps a block's input tokens
to exactly what that block's norm1 hands to self-attention (timestep-modulated). Runs on CPU with a tiny random model."""
import sys
from pathlib import Path

import torch
from diffusers import CogVideoXTransformer3DModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove.history_memory import HistoryMemoryKV  # noqa: E402

torch.manual_seed(0)
T = 399
model = CogVideoXTransformer3DModel(
    num_attention_heads=2, attention_head_dim=32, in_channels=16, out_channels=16, num_layers=3, time_embed_dim=64,
    text_embed_dim=24, patch_size=2, patch_size_t=1, sample_width=8, sample_height=8, sample_frames=1,
    use_rotary_positional_embeddings=True, use_learned_positional_embeddings=False,
).eval()
with torch.no_grad():  # random norm1 (zero-init in diffusers would hide the bug) and a non-trivial LayerNorm affine
    for block in model.transformer_blocks:
        block.norm1.linear.weight.normal_(0, 0.5)
        block.norm1.linear.bias.normal_(0, 0.5)
        block.norm1.norm.weight.normal_(1, 0.3)
        block.norm1.norm.bias.normal_(0, 0.3)

block_in, attn_in = {}, {}
for i, block in enumerate(model.transformer_blocks):
    block.register_forward_pre_hook(lambda m, a, kw, i=i: block_in.__setitem__(i, kw["hidden_states"].clone()), with_kwargs=True)
    proc = block.attn1.processor

    def wrapped(attn, hidden_states, encoder_hidden_states, *a, _p=proc, _i=i, **kw):
        attn_in[_i] = hidden_states.clone()
        return _p(attn, hidden_states, encoder_hidden_states, *a, **kw)

    block.attn1.processor = wrapped

latent = torch.randn(1, 1, 16, 8, 8)
with torch.no_grad():
    model(hidden_states=latent, encoder_hidden_states=torch.randn(1, 5, 24), timestep=torch.tensor([T]), return_dict=False)

mem = HistoryMemoryKV(64, 3, head_dim=32, history_frames=1, pool=1, patch_size=2, adapter_rank=0)
with torch.no_grad():
    tok, _ = mem.encode_frames(model.patch_embed, latent[0])
    print("memory tokens == block-0 input:", (tok - block_in[0]).abs().max().item())
    before = (mem.norms[0](block_in[0]) - attn_in[0]).abs().max().item()
    mem.init_norms_from_modulation(model, T)
    for i in range(3):
        err = (mem.norms[i](block_in[i]) - attn_in[i]).abs().max().item()
        print(f"layer {i}: memory norm vs block norm1 output, max err {err:.2e}")
        assert err < 1e-4, err
print(f"(before the init, layer 0 error was {before:.2f})")
print("ok")
