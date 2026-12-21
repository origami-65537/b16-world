# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shape/structure checks for b16.dit (no weights needed)."""
import b16.dit as dit_mod
import b16.rope as rope_mod
import pytest
import torch
from b16 import flags
from b16.dit import CausalVideoDiT, DiTConfig, KVCache, causal_frame_mask, rope_real, rope_table


def _tiny(**kw):
    cfg = DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=2, freq_dim=64,
                    text_dim=64, text_len=8, **kw)
    return CausalVideoDiT(cfg), cfg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only Triton path")
def test_rope_triton_fallback_warns(monkeypatch):
    monkeypatch.setenv("B16_ROPE_TRITON", "1")
    flags._reset_for_tests()

    def broken(*args):
        raise RuntimeError("synthetic kernel failure")

    monkeypatch.setattr(rope_mod, "_HAS_TRITON", True)
    monkeypatch.setattr(rope_mod, "_rope_triton", broken)
    x = torch.randn(1, 4, 2, 8, device="cuda").contiguous()
    cos = torch.randn(4, 4, device="cuda")
    sin = torch.randn(4, 4, device="cuda")
    with pytest.warns(RuntimeWarning, match="falling back to eager RoPE"):
        out = rope_real(x, cos, sin)
    assert out.shape == x.shape
    flags._reset_for_tests()


def test_param_count_1p3b():
    with torch.device("meta"):
        model = CausalVideoDiT()
    params = sum(p.numel() for p in model.parameters())
    # Wan2.1-1.3B-class backbone: ~1.3e9 parameters
    assert 1.1e9 < params < 1.8e9, params  # ~1.7B with per-block cam layers


def test_forward_shapes():
    model, cfg = _tiny()
    latents = torch.randn(1, 36, 4, 8, 8)
    context = torch.randn(1, 8, 64)
    t = torch.tensor([500.0])
    out = model(latents, context, t)
    assert out.shape == (1, 16, 4, 8, 8)


def test_camera_path_runs():
    model, cfg = _tiny()
    latents = torch.randn(1, 36, 4, 8, 8)
    camera = torch.randn(1, 384, 4, 8, 8)  # 384 feats per latent cell
    out = model(latents, torch.randn(1, 8, 64), torch.tensor([250.0]), camera=camera)
    assert out.shape == (1, 16, 4, 8, 8)


def test_kv_cache_prepended():
    model, cfg = _tiny()
    # tokens per frame = (8/2)*(8/2) = 16; cache 2 frames = 32 tokens
    kv = KVCache(cfg.num_layers, 1, 2, 16, cfg.num_heads, cfg.dim // cfg.num_heads,
                 dtype=torch.float32)
    latents = torch.randn(1, 36, 4, 8, 8)
    out = model(latents, torch.randn(1, 8, 64), torch.tensor([500.0]), kv=kv)
    assert out.shape == (1, 16, 4, 8, 8)


def test_causal_frame_mask():
    # kv: 2 sink frames + frames 10..13 (current chunk), 3 tokens per frame
    mask = causal_frame_mask([10, 11, 12, 13], [0, 1, 10, 11, 12, 13],
                             frame_tokens=3, sink_count=2)
    assert mask.shape == (12, 18)
    # sinks always visible
    assert mask[:, :6].all()
    # frame 10 sees only sinks + itself
    assert mask[:3, 6:9].all() and not mask[:3, 9:].any()
    # frame 13 sees sinks + the whole chunk
    assert mask[9:].all()


def test_state_dict_matches_checkpoint_names():
    model, _ = _tiny()
    sd = model.state_dict()
    for key in ["patch_embedding.weight", "patch_embedding_wancamctrl.weight",
                "c2ws_hidden_states_layer1.weight", "c2ws_hidden_states_layer2.weight",
                "blocks.0.cam_injector_layer1.weight", "blocks.0.cam_scale_layer.weight",
                "blocks.0.cam_shift_layer.weight", "blocks.0.modulation",
                "blocks.0.norm3.weight", "head.head.weight", "head.modulation",
                "time_embedding.0.weight", "time_projection.1.weight",
                "text_embedding.0.weight"]:
        assert key in sd, key
    # no affine weights on the unnormalised LayerNorms
    assert not any(k.startswith("norm_out.") for k in sd)


def test_rope_table_shape():
    freqs = rope_table(128, 4, 4, 4)
    assert freqs.shape == (64, 64)
    assert torch.is_complex(freqs)
    # unit magnitude
    assert torch.allclose(freqs.abs(), torch.ones_like(freqs.abs()))


def test_invalid_attention_backend_rejected():
    with pytest.raises(ValueError, match="attn_backend"):
        DiTConfig(attn_backend="not-a-backend")
    with pytest.raises(ValueError, match="cross_attn_backend"):
        DiTConfig(cross_attn_backend="sage3")


def test_explicit_sage_does_not_fall_back_on_cpu():
    model, _ = _tiny(attn_backend="sage")
    attn = model.blocks[0].self_attn
    q = torch.randn(1, 8, attn.num_heads, attn.head_dim)
    with pytest.raises(RuntimeError, match="sageattention is unavailable"):
        attn(q, q, q)


def test_explicit_sage_rejects_masks_instead_of_falling_back():
    model, _ = _tiny(attn_backend="sage")
    attn = model.blocks[0].self_attn
    q = torch.randn(1, 8, attn.num_heads, attn.head_dim)
    mask = torch.ones(8, 8, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="does not support attention masks"):
        attn(q, q, q, mask=mask)


def test_cross_preq_not_built_for_explicit_sdpa(monkeypatch):
    model, _ = _tiny(attn_backend="sdpa", cross_attn_backend="sdpa")
    monkeypatch.setattr(dit_mod, "_sage_supported", lambda k, head_dim: True)
    monkeypatch.setattr(dit_mod, "_sage_direct", lambda: object())
    monkeypatch.setattr(
        dit_mod, "_prequantize_kv",
        lambda k, v, out=None: (k, torch.ones(1), v, torch.ones(1)))

    context = torch.randn(1, 8, 64)
    cross_kv = model.precompute_cross_kv(context)
    assert all(not block.cross_attn.has_preq for block in model.blocks)

    latents = torch.randn(1, 36, 4, 8, 8)
    out = model(latents, context, torch.tensor([500.0]), cross_kv=cross_kv)
    assert out.shape == (1, 16, 4, 8, 8)



def test_install_fused_qkv_drops_unfused_weight_shadow():
    model, _ = _tiny()
    attn = model.blocks[0].self_attn
    projection = torch.nn.Linear(128, 384)
    attn.install_fused_qkv(projection)
    assert attn.fused_qkv is projection
    assert all(proj.weight is None for proj in (attn.q, attn.k, attn.v))


def test_install_fused_cam_ss_uses_explicit_adapter_slot():
    model, _ = _tiny()
    block = model.blocks[0]
    projection = torch.nn.Linear(128, 256)
    block.install_fused_cam_ss(projection)
    assert block.fused_cam_ss is projection
