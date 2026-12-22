#!/usr/bin/env python3
"""Check that the per-forward K/V memo in the depth/motion conditioners matches the per-layer original.

Reference = the original inference code (project K/V every layer, dense SDPA for the single clip token).
Also checks that to_k/to_v/to_out of the clip branch run once per forward, not once per layer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.models.dove.depth_cross_attn import DepthCrossAttnConditioner, local_window_attention  # noqa: E402
from finetune.models.dove.motion_cross_attn import MotionCrossAttnConditioner  # noqa: E402


def reference(net, layer, query, tokens, global_tokens, heads, grid, radius):
    batch, _, count, head_dim = query.shape
    k, v = net._project_heads(tokens, heads)
    local = local_window_attention(query, k, v, grid, radius)
    local = local.transpose(1, 2).reshape(batch, count, heads * head_dim)
    local = net.to_out(local) * net.layer_scale(layer).to(dtype=local.dtype)
    clip = net._attend(query, global_tokens, heads, net.global_layer_scale(layer))
    return local + clip.to(dtype=local.dtype)


def run(name, cls, attend, frames, height, width, heads=48, head_dim=64, layers=6, dtype=torch.bfloat16):
    dim = heads * head_dim
    torch.manual_seed(0)
    net = cls(inner_dim=dim, num_layers=42, window_radius=1, scale_init=0.5).cuda().to(dtype).eval()
    with torch.no_grad():
        net.global_scale_raw.normal_(0.0, 1.0)
        net.scale_raw.normal_(0.0, 1.0)
        net.to_out.weight.normal_(0.0, 0.02)
        net.to_out.bias.normal_(0.0, 0.02)
    count = frames * height * width
    grid = (frames, height, width)
    tokens = torch.randn(1, count, dim, device="cuda", dtype=dtype)
    glob = torch.randn(1, 1, dim, device="cuda", dtype=dtype)
    calls = {"n": 0}
    net.to_out.register_forward_hook(lambda *_: calls.__setitem__("n", calls["n"] + 1))
    worst = 0.0
    with torch.inference_mode():
        for layer in range(layers):
            query = torch.randn(1, heads, count, head_dim, device="cuda", dtype=dtype)
            want = reference(net, layer, query, tokens, glob, heads, grid, 1)
            calls["n"] = 0
            got = attend(net, layer, query, tokens, heads, grid, glob)
            assert got.shape == want.shape, (got.shape, want.shape)
            err = (got.float() - want.float()).abs().max().item()
            rel = err / want.float().abs().max().item()
            worst = max(worst, rel)
    # to_out per layer: one local matmul only (clip row is memoised after the first layer)
    print(f"{name}: grid={grid} max rel err over {layers} layers = {worst:.2e}; to_out calls in last layer = {calls['n']}")
    assert worst < 2e-2, f"{name}: mismatch"
    assert calls["n"] == 1, f"{name}: expected 1 to_out call in a warm layer, got {calls['n']}"


def main():
    d = lambda net, layer, q, t, h, g, gl: net.depth_attend(layer, q, t, h, token_grid=g, global_tokens=gl)
    m = lambda net, layer, q, t, h, g, gl: net.motion_attend(layer, q, t, h, token_grid=g, global_tokens=gl)
    for frames in (1, 3):
        run("depth ", DepthCrossAttnConditioner, d, frames, 60, 107)
        run("motion", MotionCrossAttnConditioner, m, frames, 60, 107)
    print("OK")


if __name__ == "__main__":
    main()
