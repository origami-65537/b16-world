# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""GPU-only checks for compact KV quantization paths."""
import pytest
import torch
from b16 import flags, fp8gmm
from b16.attention_payloads import (
    PREQ_LAYOUT_FLASHINFER_BHSD,
    PREQ_LAYOUT_SAGE_NHD,
)
from b16.dit import Attention, KVCache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not fp8gmm._HAS_TRITON,
    reason="requires CUDA + triton")


def test_canon_quant_matches_kv_write_roundtrip():
    torch.manual_seed(0)
    n, s, h, d = 2, 128, 2, 128
    k = torch.randn(n, s, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kq, ks, vq, vs = torch.ops.b16.canon_quant_q(k, v)

    kq2 = torch.empty_like(kq)
    vq2 = torch.empty_like(vq)
    ks2 = torch.empty_like(ks)
    vs2 = torch.empty_like(vs)
    torch.ops.b16.kv_write_q(kq2, ks2, vq2, vs2, k, v, 0, 0)
    kd, vd = torch.ops.b16.kv_read_q(kq, ks, vq, vs, s)
    kd2, vd2 = torch.ops.b16.kv_read_q(kq2, ks2, vq2, vs2, s)
    torch.cuda.synchronize()
    assert torch.equal(kd, kd2)
    assert torch.equal(vd, vd2)


def test_ring_qmaster_matches_dequantized_master_reference():
    torch.manual_seed(1)
    b, cap, h, d = 1, 256, 2, 128
    nb = cap // 64
    mk = torch.randn(b, cap, h, d, device="cuda", dtype=torch.bfloat16)
    mv = torch.randn_like(mk)
    mk8 = torch.empty_like(mk, dtype=torch.int8)
    mv8 = torch.empty_like(mv, dtype=torch.int8)
    mks = torch.empty(b, cap, h, device="cuda", dtype=torch.float32)
    mvs = torch.empty_like(mks)
    torch.ops.b16.kv_write_q(mk8, mks, mv8, mvs, mk, mv, 0, 0)
    dm_k, dm_v = torch.ops.b16.kv_read_q(mk8, mks, mv8, mvs, cap)

    off, w0, n, end = 0, 64, 64, 128
    ck = torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16)
    cv = torch.randn_like(ck)
    ref_k = dm_k.clone()
    ref_v = dm_v.clone()
    ref_k[:, w0:w0 + n] = ck
    ref_v[:, w0:w0 + n] = cv
    va = torch.rand(b, h, d, device="cuda", dtype=torch.float32) + 0.5

    def alloc():
        return (torch.zeros(b, cap, h, d, device="cuda", dtype=torch.int8),
                torch.zeros(b, h, nb, device="cuda", dtype=torch.float32),
                torch.zeros(b, d, h, cap, device="cuda",
                            dtype=torch.float8_e4m3fn))

    pk, pks, pv = alloc()
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, ck, mv8, mvs, cv, pk, pks, pv, va,
        off, w0, n, end, 2.25)
    rk, rks, rv = alloc()
    fp8gmm.k_quant_write(ref_k[:, off:end], rk, rks, off)
    fp8gmm.v_tppq_write(ref_v[:, off:end], rv, va, off, 2.25)
    torch.cuda.synchronize()
    assert torch.equal(pk[:, off:end], rk[:, off:end])
    assert torch.equal(pks[:, :, :2], rks[:, :, :2])
    assert torch.equal(pv[:, :, :, off:end], rv[:, :, :, off:end])


def test_repair_write_q_matches_rope_then_write():
    torch.manual_seed(2)
    g, s, h, d, t, w0 = 2, 128, 2, 128, 256, 64
    k = torch.randn(g, s, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cos = torch.randn(s, d // 2, device="cuda", dtype=torch.float32)
    sin = torch.randn_like(cos)
    k8 = torch.zeros(g, 1, t, h, d, device="cuda", dtype=torch.int8)
    v8 = torch.zeros_like(k8)
    ks = torch.zeros(g, 1, t, h, device="cuda", dtype=torch.float32)
    vs = torch.zeros_like(ks)
    torch.ops.b16.repair_write_q(k8, ks, v8, vs, k, v, cos, sin, w0)

    from b16.dit import rope_real
    kr = rope_real(k, cos, sin)
    k8r = torch.zeros_like(k8)
    v8r = torch.zeros_like(v8)
    ksr = torch.zeros_like(ks)
    vsr = torch.zeros_like(vs)
    torch.ops.b16.kv_write_q(k8r, ksr, v8r, vsr,
                             kr.unsqueeze(1), v.unsqueeze(1), w0, 0)
    torch.cuda.synchronize()
    assert torch.equal(k8, k8r)
    assert torch.equal(v8, v8r)
    assert torch.equal(ks, ksr)
    assert torch.equal(vs, vsr)


def test_canon_quant_accepts_strided_qkv_value_view():
    torch.manual_seed(3)
    b, s, h, d = 1, 130, 2, 128
    qkv = torch.randn(b, s, 3 * h * d, device="cuda", dtype=torch.bfloat16)
    _, _, v = qkv.chunk(3, -1)
    v = v.unflatten(-1, (h, d))
    assert not v.is_contiguous()
    ref = torch.ops.b16.canon_quant_q(v.contiguous(), v.contiguous())
    got = torch.ops.b16.canon_quant_q(v.contiguous(), v)
    torch.cuda.synchronize()
    for r, g in zip(ref, got):
        assert torch.equal(r, g)
        assert g.is_contiguous()


def test_kv_read_q_into_matches_kv_read_q():
    torch.manual_seed(4)
    n, s, h, d = 1, 128, 2, 128
    k = torch.randn(n, s, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kq, ks, vq, vs = torch.ops.b16.canon_quant_q(k, v)
    rk, rv = torch.ops.b16.kv_read_q(kq, ks, vq, vs, s)
    gk = torch.empty(2, s, h * d, device="cuda", dtype=torch.bfloat16)
    gv = torch.empty_like(gk)
    torch.ops.b16.kv_read_q_into(kq, ks, vq, vs, gk[0], gv[0], s)
    torch.cuda.synchronize()
    assert torch.equal(gk[0].view(s, h, d), rk[0])
    assert torch.equal(gv[0].view(s, h, d), rv[0])


def test_ring_qmaster_rope_matches_rope_then_quantize():
    torch.manual_seed(5)
    b, cap, h, d = 1, 256, 2, 128
    nb = cap // 64
    mk = torch.randn(b, cap, h, d, device="cuda", dtype=torch.bfloat16)
    mv = torch.randn_like(mk)
    mk8 = torch.empty_like(mk, dtype=torch.int8)
    mv8 = torch.empty_like(mv, dtype=torch.int8)
    mks = torch.empty(b, cap, h, device="cuda", dtype=torch.float32)
    mvs = torch.empty_like(mks)
    torch.ops.b16.kv_write_q(mk8, mks, mv8, mvs, mk, mv, 0, 0)
    off, w0, n, end = 0, 64, 64, 128
    ck = torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16)
    cv = torch.randn_like(ck)
    cos = torch.randn(n, d // 2, device="cuda", dtype=torch.float32)
    sin = torch.randn_like(cos)
    va = torch.rand(b, h, d, device="cuda", dtype=torch.float32) + 0.5

    def alloc():
        return (torch.zeros(b, cap, h, d, device="cuda", dtype=torch.int8),
                torch.zeros(b, h, nb, device="cuda", dtype=torch.float32),
                torch.zeros(b, d, h, cap, device="cuda",
                            dtype=torch.float8_e4m3fn))

    from b16.dit import rope_real
    pk, pks, pv = alloc()
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, rope_real(ck, cos, sin), mv8, mvs, cv,
        pk, pks, pv, va, off, w0, n, end, 2.25)
    rk, rks, rv = alloc()
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, ck, mv8, mvs, cv, rk, rks, rv, va,
        off, w0, n, end, 2.25, rope=(cos, sin))
    torch.cuda.synchronize()
    assert torch.equal(pk, rk)
    assert torch.equal(pks, rks)
    assert torch.equal(pv, rv)


def test_q_quant_rope_matches_rope_then_quantize():
    torch.manual_seed(6)
    b, s, h, d = 1, 512, 2, 128
    q = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(s, d // 2, device="cuda", dtype=torch.float32) * 0.1
    cos, sin = ang.cos(), ang.sin()
    from b16.dit import rope_real
    qr = rope_real(q, cos, sin)
    empty = torch.empty(b, 0, h, d, device="cuda", dtype=torch.bfloat16)
    q8r, qsr, _, _, _ = fp8gmm.qk_quant(qr, empty, None)
    q8, qs = fp8gmm.q_quant_rope(q, cos, sin)
    torch.cuda.synchronize()
    assert torch.equal(qs, qsr)
    # The fused kernel uses the same fp32 contraction as inductor's rope
    # elementwise kernel; allow only rare last-bit rint tie differences.
    assert (q8 != q8r).sum().item() <= max(1, q8.numel() // 1000000)


def test_k_quant_write_rope_matches_rope_then_quantize():
    torch.manual_seed(7)
    b, s, h, d = 1, 6032, 2, 128
    cap, off = 19600, 13568
    nb = (cap + 63) // 64
    k = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(s, d // 2, device="cuda", dtype=torch.float32) * 0.1
    cos, sin = ang.cos(), ang.sin()
    from b16.dit import rope_real
    out_ref = torch.zeros(b, cap, h, d, device="cuda", dtype=torch.int8)
    sc_ref = torch.zeros(b, h, nb, device="cuda", dtype=torch.float32)
    out = torch.zeros_like(out_ref)
    sc = torch.zeros_like(sc_ref)
    fp8gmm.k_quant_write(rope_real(k, cos, sin), out_ref, sc_ref, off)
    fp8gmm.k_quant_write_rope(k, cos, sin, out, sc, off)
    torch.cuda.synchronize()
    assert torch.equal(sc, sc_ref)
    assert torch.equal(out, out_ref)


def test_kv_gather_read_q_matches_indexed_kv_read_q():
    torch.manual_seed(6)
    n, s, h, d = 1, 512, 2, 128
    k = torch.randn(n, s, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kq, ks, vq, vs = torch.ops.b16.canon_quant_q(k, v)
    idx = torch.randperm(s, device="cuda")[:257].to(torch.int32)
    gk, gv = torch.ops.b16.kv_gather_read_q(kq, ks, vq, vs, idx)
    rk, rv = torch.ops.b16.kv_read_q(kq, ks, vq, vs, s)
    torch.cuda.synchronize()
    assert torch.equal(gk, rk[:, idx.long()])
    assert torch.equal(gv, rv[:, idx.long()])


def _ring_qmaster_inputs(cap=256, h=2, n=64):
    torch.manual_seed(8)
    b, d = 1, 128
    mk = torch.randn(b, cap, h, d, device="cuda", dtype=torch.bfloat16)
    mv = torch.randn_like(mk)
    mk8 = torch.empty_like(mk, dtype=torch.int8)
    mv8 = torch.empty_like(mv, dtype=torch.int8)
    mks = torch.empty(b, cap, h, device="cuda", dtype=torch.float32)
    mvs = torch.empty_like(mks)
    torch.ops.b16.kv_write_q(mk8, mks, mv8, mvs, mk, mv, 0, 0)
    ck = torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16)
    cv = torch.randn_like(ck)
    va = torch.rand(b, h, d, device="cuda", dtype=torch.float32) + 0.5
    return mk8, mks, ck, mv8, mvs, cv, va


def test_ring_qmaster_fi_layout_is_transpose_of_sage_layout():
    b, cap, h, d, n = 1, 256, 2, 128, 64
    nb = cap // 64
    mk8, mks, ck, mv8, mvs, cv, va = _ring_qmaster_inputs(cap, h, n)
    off, w0, end = 0, 64, 192

    pk = torch.zeros(b, cap, h, d, device="cuda", dtype=torch.int8)
    pks = torch.zeros(b, h, nb, device="cuda", dtype=torch.float32)
    pv = torch.zeros(b, d, h, cap, device="cuda", dtype=torch.float8_e4m3fn)
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, ck, mv8, mvs, cv, pk, pks, pv, va,
        off, w0, n, end, 2.25)

    fk = torch.zeros(b, h, cap, d, device="cuda", dtype=torch.int8)
    fks = torch.zeros_like(pks)
    fv = torch.zeros(b, h, d, cap, device="cuda", dtype=torch.float8_e4m3fn)
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, ck, mv8, mvs, cv, fk, fks, fv, va,
        off, w0, n, end, 2.25, fi_layout=True)
    torch.cuda.synchronize()
    assert torch.equal(fk.permute(0, 2, 1, 3), pk)
    assert torch.equal(fks, pks)
    assert torch.equal(fv.permute(0, 2, 1, 3), pv)


def test_hnd_sage_attention_matches_nhd_cache_layout():
    pytest.importorskip("sageattention")
    b, cap, h, d, lq = 1, 256, 2, 128, 128
    nb = cap // 64
    mk8, mks, _, mv8, mvs, _, va = _ring_qmaster_inputs(cap, h, 64)
    z = torch.empty(b, 1, h, d, device="cuda", dtype=torch.bfloat16)
    vs = va / 2.25

    pk = torch.zeros(b, cap, h, d, device="cuda", dtype=torch.int8)
    pks = torch.zeros(b, h, nb, device="cuda", dtype=torch.float32)
    pv = torch.zeros(b, d, h, cap, device="cuda", dtype=torch.float8_e4m3fn)
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, z, mv8, mvs, z, pk, pks, pv, va,
        0, cap, 0, cap, 2.25)
    fk = torch.zeros(b, h, cap, d, device="cuda", dtype=torch.int8)
    fks = torch.zeros_like(pks)
    fv = torch.zeros(b, h, d, cap, device="cuda", dtype=torch.float8_e4m3fn)
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, z, mv8, mvs, z, fk, fks, fv, va,
        0, cap, 0, cap, 2.25, fi_layout=True)

    torch.manual_seed(9)
    q = torch.randn(b, lq, h, d, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(lq, d // 2, device="cuda", dtype=torch.float32) * 0.1
    cos, sin = ang.cos(), ang.sin()
    ref = torch.ops.b16.sage_cache_attention_rope(
        q, pk, pks, pv, vs, cos, sin)
    got = torch.ops.b16.sage_cache_attention_hnd_rope(
        q, fk, fks, fv, vs, cos, sin)
    torch.cuda.synchronize()
    assert torch.equal(got, ref)


def test_fi_layout_writer_to_attention_dispatch_matches_nhd(monkeypatch):
    pytest.importorskip("sageattention")
    torch.manual_seed(10)
    b, layers, ft, frames, h, d = 1, 1, 16, 18, 2, 128
    n = 64
    fills = [torch.randn(b, ft, h, d, device="cuda", dtype=torch.bfloat16)
             for _ in range(frames)]
    vfills = [torch.randn_like(x) for x in fills]
    va = torch.rand(b, h, d, device="cuda", dtype=torch.float32) + 0.5

    def build(fi):
        monkeypatch.setenv("B16_RING_CACHE", "1")
        monkeypatch.setenv("B16_AGE_CACHE", "0")
        monkeypatch.setenv("B16_LOSA", "dense" if fi else "0")
        c = KVCache(layers, b, frames, ft, h, d, device="cuda",
                    sink_frames=6, quant_i8=True)
        for pos, (kf, vf) in enumerate(zip(fills, vfills)):
            torch.ops.b16.kv_write_q(c.k8[0], c.ks[0], c.v8[0], c.vs[0],
                                     kf, vf, pos * ft, 0)
        c.written = frames
        c.stage(n)
        assert c.write.ring
        assert c.write.stage_w % 64 != 0
        assert c.prepare_sage([va])
        c.write.skip_master = True
        c.validate_state()
        return c

    torch.manual_seed(11)
    q = torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ang = torch.randn(n, d // 2, device="cuda", dtype=torch.float32) * 0.1
    cos, sin = ang.cos(), ang.sin()
    attn = Attention(h * d, h).to(device="cuda", dtype=torch.bfloat16)

    outs = []
    for fi in (False, True):
        flags._reset_for_tests()
        c = build(fi)
        payload = c.attend_slot(0).attend_preq(k, v, rope=(cos, sin))
        assert payload is not None
        if fi:
            assert payload.layout == PREQ_LAYOUT_FLASHINFER_BHSD
            assert payload.k8.shape[1] == h
        else:
            assert payload.layout == PREQ_LAYOUT_SAGE_NHD
            assert payload.k8.shape[2] == h
        outs.append(attn.forward_preq(q, payload, rope=(cos, sin)))
    torch.cuda.synchronize()
    assert torch.equal(outs[1], outs[0])
