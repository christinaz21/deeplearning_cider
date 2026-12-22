"""Unit checks for the history cross-attention branch.

    python tools/check_history_cross_attn.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers.models.embeddings import get_3d_rotary_pos_embed

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from finetune.models.dove.history_cross_attn import (  # noqa: E402
    HistoryCrossAttnConditioner,
    build_history_cross_attn_from_checkpoint,
    current_frame_rotary,
    rotary_for_positions,
    save_history_cross_attn,
)


def main() -> None:
    torch.manual_seed(0)
    head_dim, gh, gw, frames = 64, 6, 10, 9
    cos, sin = get_3d_rotary_pos_embed(
        embed_dim=head_dim, crops_coords=None, grid_size=(gh, gw), temporal_size=frames,
        grid_type="slice", max_size=(60, 120),
    )
    per_frame = gh * gw
    # The current frame at temporal position 8 matches frame 8 of the stock table.
    c, s = current_frame_rotary(head_dim, gh, gw, 8, torch.device("cpu"))
    assert torch.allclose(c, cos[8 * per_frame:9 * per_frame], atol=1e-6) and torch.allclose(s, sin[8 * per_frame:9 * per_frame], atol=1e-6)
    # History slots 0..7 at integer positions match frames 0..7.
    c, s = rotary_for_positions(head_dim, torch.arange(8.0), torch.arange(gh).float(), torch.arange(gw).float())
    assert torch.allclose(c, cos[:8 * per_frame], atol=1e-6) and torch.allclose(s, sin[:8 * per_frame], atol=1e-6)
    print("rotary tables match the stock CogVideoX 1.5 table")

    inner, layers, heads = 192, 3, 3
    module = HistoryCrossAttnConditioner(inner, layers, head_dim=64, in_channels=4, hidden_channels=8, history_frames=4, pool=2).eval()
    with torch.no_grad():
        module.null_k.normal_(); module.null_v.normal_()
        module.to_out.weight.normal_(std=0.05)
    attn = SimpleNamespace(norm_k=torch.nn.LayerNorm(64))
    frames_lat = torch.randn(6, 4, 8, 12)  # latent h=8, w=12 -> patch grid 4x6 -> pooled 2x3
    q = torch.randn(2, heads, 4 * 6, 64)
    rope = current_frame_rotary(64, 4, 6, 4, torch.device("cpu"))

    def run(frame_latents, index):
        kw = module.attention_kwargs(frame_latents, index)
        return module.history_attend(0, q, attn, kw["history_k"], kw["history_v"], kw["history_mask"], kw["history_rope"])

    index = torch.tensor([[0, 1, 2, 3], [-1, -1, 4, 5]])
    with torch.no_grad():
        out = run(frames_lat, index)
        assert out.shape == (2, 24, inner), out.shape
        # Missing slots are ignored: changing the frames behind them changes nothing.
        other = frames_lat.clone(); other[0:2] = torch.randn_like(other[0:2])
        again = run(other, torch.tensor([[0, 1, 2, 3], [-1, -1, 4, 5]]))
        assert torch.allclose(out[1], again[1], atol=1e-5), "masked slots leaked"
        assert not torch.allclose(out[0], again[0], atol=1e-5), "valid slots ignored"
        # No history at all: output depends only on the null key, not on the (unused) frames.
        none = torch.full((2, 4), -1)
        a, b = run(frames_lat, none), run(torch.randn_like(frames_lat), none)
        assert torch.allclose(a, b, atol=1e-5)
    print("shapes, masking, null-only fallback ok")

    save_history_cross_attn(module, "/tmp")
    clone = build_history_cross_attn_from_checkpoint("/tmp")
    assert all(torch.equal(a, b) for a, b in zip(module.state_dict().values(), clone.state_dict().values()))
    print("checkpoint round trip ok")


if __name__ == "__main__":
    main()
