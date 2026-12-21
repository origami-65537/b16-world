import torch
from b16 import fp8gmm
from b16.attention_payloads import (
    PREQ_LAYOUT_FLASHINFER_BHSD,
    PREQ_LAYOUT_SAGE_NHD,
)
from b16.kv_cache import KVCache


class RecordingOps:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
        return call


def _prepared(cache, fi_layout=False):
    src = cache.k8 if cache.i8 else cache.k
    layers, bsz, cap, heads, hd = src.shape
    cache.preq.allocate(layers, bsz, cap, heads, hd, src.device,
                        fi_layout=fi_layout)
    cache.preq.ready = True
    return cache.preq


def _kv(tokens=2):
    return (torch.randn(1, tokens, 2, 4),
            torch.randn(1, tokens, 2, 4))


def test_ring_i8_skip_master_uses_derived_only_qmaster(monkeypatch):
    ops = RecordingOps()
    monkeypatch.setattr(torch.ops, "b16", ops, raising=False)
    cache = KVCache(1, 1, 4, 2, 2, 4, quant_i8=True)
    cache.write.ring = True
    cache.write.skip_master = True
    cache.write.stage_w = 2
    preq = _prepared(cache)
    k, v = _kv()

    payload = preq.attend(cache, 0, k, v)

    names = [name for name, _, _ in ops.calls]
    assert "sage_ring_quant_write_qmaster" in names
    assert "kv_write_q" not in names
    assert payload.k8.data_ptr() == preq.pk8[0].data_ptr()
    qmaster = next(args for name, args, _ in ops.calls
                   if name == "sage_ring_quant_write_qmaster")
    assert qmaster[-5:] == (0, 2, 2, 8, False)


def test_ring_i8_master_write_uses_full_boundary_span(monkeypatch):
    ops = RecordingOps()
    monkeypatch.setattr(torch.ops, "b16", ops, raising=False)
    cache = KVCache(1, 1, 4, 2, 2, 4, quant_i8=True)
    cache.write.ring = True
    cache.write.skip_master = False
    cache.write.stage_w = 2
    preq = _prepared(cache)
    k, v = _kv()

    preq.attend(cache, 0, k, v)

    names = [name for name, _, _ in ops.calls]
    assert "kv_write_q" in names
    assert "sage_ring_quant_write_qmaster" in names
    qmaster = next(args for name, args, _ in ops.calls
                   if name == "sage_ring_quant_write_qmaster")
    assert qmaster[-5:] == (0, 8, 0, 8, False)


def test_linear_cache_uses_master_write_then_boundary_quant(monkeypatch):
    ops = RecordingOps()
    monkeypatch.setattr(torch.ops, "b16", ops, raising=False)
    cache = KVCache(1, 1, 4, 2, 2, 4, dtype=torch.float32)
    cache.write.ring = False
    cache.write.stage_w = 0
    preq = _prepared(cache)
    preq.a = 0
    k, v = _kv()

    payload = preq.attend(cache, 0, k, v)

    names = [name for name, _, _ in ops.calls]
    assert names == ["kv_write", "sage_quant_write"]
    assert payload.k8.data_ptr() == preq.pk8[0].data_ptr()
    assert payload.vs.data_ptr() == preq.pvsc[0].data_ptr()
    assert payload.layout == PREQ_LAYOUT_SAGE_NHD


def test_ring_i8_payload_carries_explicit_fi_layout(monkeypatch):
    ops = RecordingOps()
    monkeypatch.setattr(torch.ops, "b16", ops, raising=False)
    cache = KVCache(1, 1, 4, 2, 2, 4, quant_i8=True)
    cache.write.ring = True
    cache.write.skip_master = True
    cache.write.stage_w = 2
    preq = _prepared(cache, fi_layout=True)
    k, v = _kv()

    payload = preq.attend(cache, 0, k, v)

    assert payload.layout == PREQ_LAYOUT_FLASHINFER_BHSD
    qmaster = next(args for name, args, _ in ops.calls
                   if name == "sage_ring_quant_write_qmaster")
    assert qmaster[-1] is True


def test_qmaster_custom_op_passes_explicit_layout(monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["fi_layout"])

    monkeypatch.setattr(fp8gmm, "kv_quant_write_ring_qmaster", record)
    bf = torch.zeros(1, 8, 2, 4)
    i8 = torch.zeros(1, 8, 2, 4, dtype=torch.int8)
    scales = torch.zeros(1, 8, 2)
    v8 = torch.zeros(1, 4, 2, 64, dtype=torch.float8_e4m3fn)
    vs = torch.zeros(1, 2, 4)

    for expected in (False, True):
        torch.ops.b16.sage_ring_quant_write_qmaster(
            i8, scales, i8, scales, i8, scales, v8, bf, bf, vs,
            0, 8, 0, 8, expected)

    assert calls == [False, True]
