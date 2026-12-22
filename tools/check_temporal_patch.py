"""Check ``convert_to_patch_size_t_1``: the new layers reproduce the old ones on frame-repeated input.

    python tools/check_temporal_patch.py --model-path pretrained_models/DOVE
"""

import argparse
import sys
from pathlib import Path

import torch
from diffusers import CogVideoXTransformer3DModel

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from finetune.models.dove.temporal_patch import convert_to_patch_size_t_1, load_patch_io, patch_io_state_dict  # noqa: E402


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()
    model = CogVideoXTransformer3DModel.from_pretrained(args.model_path, subfolder="transformer", torch_dtype=torch.float32)
    p, c, pt = model.config.patch_size, model.config.in_channels, model.config.patch_size_t
    torch.manual_seed(0)
    x = torch.randn(1, 3, c, 8, 8)  # three latent frames
    text = torch.zeros(1, 2, model.config.text_embed_dim)

    def tokens(m, latent):
        return m.patch_embed(text, latent)[:, 2:]

    repeated = x.repeat_interleave(pt, dim=1)  # [1, 3*pt, C, h, w]: each frame twice
    old_tokens = tokens(model, repeated)
    old_head = model.proj_out(torch.randn(1, 5, model.config.num_attention_heads * model.config.attention_head_dim))
    hidden = torch.randn(1, 5, model.config.num_attention_heads * model.config.attention_head_dim)
    old_out = model.proj_out(hidden)
    convert_to_patch_size_t_1(model)
    new_tokens = tokens(model, x)
    err = (new_tokens - old_tokens).abs().max().item()
    print(f"patch_embed: {tuple(old_tokens.shape)} -> {tuple(new_tokens.shape)}, max abs err {err:.2e}")
    assert err < 1e-4, "patch_embed is not function preserving"
    new_out = model.proj_out(hidden)
    old_out = old_out.view(1, 5, -1, pt, p * p).mean(dim=3).reshape(1, 5, -1)
    err = (new_out - old_out).abs().max().item()
    print(f"proj_out: mean over the {pt} slots, max abs err {err:.2e}")
    assert err < 1e-4, "proj_out is not the slot average"
    assert model.config.patch_size_t == 1 and model.patch_embed.patch_size_t == 1
    torch.save(patch_io_state_dict(model), "/tmp/patch_io_check.pt")
    load_patch_io(model, "/tmp/patch_io_check.pt")
    print("save/load round trip ok")


if __name__ == "__main__":
    main()
