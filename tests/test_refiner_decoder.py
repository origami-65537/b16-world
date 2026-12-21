"""Refiner/pixel-decoder structure tests: shapes and checkpoint key layout."""
import pytest
import torch
from b16 import fp8gmm
from b16.pixel_decoder import PixelDecoder, align_frames
from b16.refiner import KVRefinementNetwork, _refiner_gemm_mode


def _tiny_decoder(**kw):
    return PixelDecoder(dim=64, pixel_patch_size=(1, 2, 2), n_low_blocks=1, n_high_blocks=1, **kw)


def test_decoder_state_dict_matches_checkpoint_names():
    keys = set(_tiny_decoder().state_dict())
    for prefix in ("conv_low.0", "conv_high.0"):
        for leaf in ("dw.weight", "dw.bias", "norm.weight", "norm.bias",
                     "pw1.weight", "pw1.bias", "pw2.weight", "pw2.bias"):
            assert f"{prefix}.{leaf}" in keys
    for leaf in ("entry_norm.weight", "entry_norm.bias",
                 "entry_pw.weight", "entry_pw.bias",
                 "fc_out.weight", "fc_out.bias", "modulation"):
        assert leaf in keys
    # WanLayerNorm-style adaLN input norm is non-affine: no norm.weight/bias key.
    assert "norm.weight" not in keys and "norm.bias" not in keys


def test_decoder_forward_shape():
    torch.manual_seed(0)
    dec = _tiny_decoder()
    b, f, h, w = 1, 2, 4, 6
    x = torch.randn(b, f * h * w, dec.dim)
    e = torch.randn(b, f, 1, dec.dim)
    grid = torch.tensor([[f, h, w]])
    out = dec(x, e, grid)
    pt, ph, pw = dec.patch_size
    assert out.shape == (b, f * pt, 3, h * ph, w * pw)


def test_align_frames_drops_leading():
    px = torch.randn(1, 10, 3, 4, 4)
    assert align_frames(px, 7).shape[1] == 7


def _tiny_refiner(**kw):
    return KVRefinementNetwork(dim=64, num_heads=2, head_dim=32, num_blocks=3,
                               d_a=32, n_stem=2, stem_n_heads=4, freq_dim=16, **kw)


def test_refiner_state_dict_matches_checkpoint_names():
    keys = set(_tiny_refiner().state_dict())
    for leaf in ("stem_in.weight", "stem_in.bias", "stem_norm.weight", "stem_norm.bias"):
        assert leaf in keys
    for i in (0, 1):
        for leaf in ("qkv.weight", "qkv.bias", "proj.weight", "proj.bias",
                     "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
                     "mod.lin.weight", "mod.lin.bias"):
            assert f"stem_blocks.{i}.{leaf}" in keys
    for leaf in ("mlp.0.weight", "mlp.2.weight"):
        assert f"t_embed.{leaf}" in keys
    for name in ("proj_k", "proj_v", "fuse", "m0", "m2", "mod", "dK", "dV"):
        assert f"heads_grouped.gemms.0.{name}_w" in keys
        assert f"heads_grouped.gemms.0.{name}_b" in keys
    assert "heads_grouped.gemms.0.v_logscale" in keys
    assert "heads_grouped.phi_proj.32.weight" in keys




def test_refiner_gemm_mode_validation(monkeypatch):
    monkeypatch.setenv("B16_REFINER_GEMM", "bogus")
    with pytest.raises(ValueError, match="B16_REFINER_GEMM"):
        _refiner_gemm_mode()
    monkeypatch.setenv("B16_REFINER_GEMM", "fp8-rowwise")
    assert _refiner_gemm_mode() == "fp8-rowwise"


def test_refiner_forward_shapes():
    torch.manual_seed(0)
    net = _tiny_refiner()
    layers, tokens = net.num_blocks, 12
    e = net.embed_timestep(0.5, 1, torch.device("cpu"), torch.float32)
    stem = torch.randn(1, tokens, net.dim)
    phi = net.compute_phi(stem, e)
    assert phi.shape == (1, tokens, net.d_a)
    k, v = torch.randn(layers, tokens, net.dim), torch.randn(layers, tokens, net.dim)
    kr, vr = net.repair_all(k, v, phi, e)
    assert kr.shape == v.shape and vr.shape == v.shape


def test_refiner_zero_residuals_is_near_identity():
    """With untrained zero-init heads the output keeps input magnitudes."""
    net = _tiny_refiner()
    layers, tokens = net.num_blocks, 8
    e = net.embed_timestep(0.5, 1, torch.device("cpu"), torch.float32)
    phi = net.compute_phi(torch.randn(1, tokens, net.dim), e)
    k, v = torch.randn(layers, tokens, net.dim), torch.randn(layers, tokens, net.dim)
    kr, vr = net.repair_all(k, v, phi, e)
    # dK/dV are zero-init: K' == renorm(K) == K exactly, V' == V * exp(0) == V.
    assert torch.allclose(kr, k, atol=1e-5)
    assert torch.allclose(vr, v, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or not fp8gmm._HAS_TRITON,
                    reason="CUDA/Triton GPU test")
def test_quant_i8_cat3_broadcast_source_matches_reference():
    """Regression: inactive cat lanes must not read outside the broadcast phi."""
    torch.manual_seed(0)
    G, S, K1, K2, K3 = 5, 37, 24, 24, 16
    x1 = torch.randn(G, S, K1, device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn(G, S, K2, device="cuda", dtype=torch.bfloat16)
    x3 = torch.randn(1, S, K3, device="cuda",
                     dtype=torch.bfloat16).expand(G, S, K3)
    sa = torch.rand(G, device="cuda", dtype=torch.float32) * 0.01 + 0.001
    got = fp8gmm.quant_i8_cat3(x1, x2, x3, sa)
    ref = (torch.cat([x1, x2, x3], -1).float() / sa[:, None, None]
           ).round().clamp(-127, 127).to(torch.int8)
    torch.cuda.synchronize()
    assert torch.equal(got, ref)
