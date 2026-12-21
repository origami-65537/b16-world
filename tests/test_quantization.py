import b16.fp8 as fp8_mod
import torch
from b16.dit import CausalVideoDiT, DiTConfig
from torch import nn


class DummyQuantLinear(nn.Module):
    def __init__(self, weight, bias, *, rowwise):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.rowwise = rowwise

    def forward(self, value):
        return value @ self.weight.t() + self.bias


def test_quantize_dit_installs_explicit_adapters(monkeypatch):
    cfg = DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=2,
                    freq_dim=64, text_dim=64, text_len=8)
    model = CausalVideoDiT(cfg)
    monkeypatch.setattr(fp8_mod, "rowwise_supported", lambda device: True)
    monkeypatch.setattr(fp8_mod, "FP8Linear", DummyQuantLinear)

    result = fp8_mod.quantize_dit(model, scope="all")

    assert result is model
    block = model.blocks[0]
    assert isinstance(block.self_attn.fused_qkv, DummyQuantLinear)
    assert all(proj.weight is None for proj in
               (block.self_attn.q, block.self_attn.k, block.self_attn.v))
    assert isinstance(block.self_attn.o, DummyQuantLinear)
    assert isinstance(block.cross_attn.q, DummyQuantLinear)
    assert isinstance(block.cross_attn.o, DummyQuantLinear)
    assert isinstance(block.ffn[0], DummyQuantLinear)
    assert isinstance(block.ffn[2], DummyQuantLinear)
    assert isinstance(block.cam_injector_layer1, DummyQuantLinear)
    assert isinstance(block.fused_cam_ss, DummyQuantLinear)


def test_quantize_dit_attention_scope_leaves_ffn_unquantized(monkeypatch):
    cfg = DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=1,
                    freq_dim=64, text_dim=64, text_len=8)
    model = CausalVideoDiT(cfg)
    monkeypatch.setattr(fp8_mod, "rowwise_supported", lambda device: True)
    monkeypatch.setattr(fp8_mod, "FP8Linear", DummyQuantLinear)

    fp8_mod.quantize_dit(model, scope="attention")

    block = model.blocks[0]
    assert isinstance(block.self_attn.fused_qkv, DummyQuantLinear)
    assert isinstance(block.ffn[0], torch.nn.Linear)
    assert block.fused_cam_ss is None
