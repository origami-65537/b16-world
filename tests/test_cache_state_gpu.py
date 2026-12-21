# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""CUDA integration checks for ring/int8/age-cache state transitions."""
import pytest
import torch
from b16 import fp8gmm
from b16.config import FRAME_TOKENS
from b16.dit import KVCache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not fp8gmm._HAS_TRITON,
    reason="requires CUDA + triton")


def _demo_age_cache():
    return KVCache(1, 1, 18, FRAME_TOKENS, 2, 128, device="cuda",
                   sink_frames=6, quant_i8=True)


def _fill_master(cache, seed=0):
    torch.manual_seed(seed)
    b, _, heads, hd = cache.k8.shape[1:]
    for frame in range(cache.cache_frames):
        k = torch.randn(b, cache.frame_tokens, heads, hd,
                        device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        torch.ops.b16.kv_write_q(
            cache.k8[0], cache.ks[0], cache.v8[0], cache.vs[0],
            k, v, frame * cache.frame_tokens, 0)
    cache.written = cache.cache_frames


def _prepare(cache):
    n = 4 * FRAME_TOKENS
    cache.configure_chunk(n, losa_active=False, skip_master_allowed=True)
    va = torch.rand(1, 2, 128, device="cuda", dtype=torch.float32) + 0.5
    assert cache.prepare_sage([va])
    cache.validate_state()
    return n


def test_timesparse_agecache_prepares_reduced_layout(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    monkeypatch.setenv("B16_AGE_CACHE", "timesparse")
    monkeypatch.setenv("B16_LOSA", "0")
    cache = _demo_age_cache()
    _fill_master(cache)

    n = _prepare(cache)
    layout = cache.age_layout
    assert layout is not None
    assert cache.write.ring
    assert cache.preq.pk8.shape[2] == layout.capacity
    assert cache.preq.pv8.shape[-1] >= layout.capacity
    assert len(cache.preq.age_indices) == 3
    idx = cache.preq.age_indices[cache.physical_ring_slot(n)]
    assert idx.dtype == torch.int32
    assert idx.numel() == layout.history_tokens + n

    payload = cache.preq.payload(cache, 0)
    assert payload.k8.shape[1] == layout.capacity
    torch.cuda.synchronize()


def test_timesparse_ring_slots_cycle_and_master_write_policy(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    monkeypatch.setenv("B16_AGE_CACHE", "timesparse")
    monkeypatch.setenv("B16_LOSA", "0")
    cache = _demo_age_cache()
    _fill_master(cache)
    n = 4 * FRAME_TOKENS
    positions = []

    for expected_slot in range(3):
        _prepare(cache)
        positions.append(cache.write.stage_w)
        assert cache.physical_ring_slot(n) == expected_slot
        w0 = cache.write.stage_w
        before = cache.k8[0, :, w0:w0 + n].clone()
        k = torch.randn(1, n, 2, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)

        cache.write.skip_master = True
        payload = cache.attend_slot(0).attend_preq(k, v)
        assert payload is not None
        torch.cuda.synchronize()
        assert torch.equal(cache.k8[0, :, w0:w0 + n], before)
        cache.validate_state()

        cache.require_master_writes()
        cache.attend_slot(0).attend_preq(k, v)
        torch.cuda.synchronize()
        assert not torch.equal(cache.k8[0, :, w0:w0 + n], before)
        cache.validate_state()
        cache.commit()

    assert positions == [
        cache.sink_tokens,
        cache.sink_tokens + n,
        cache.sink_tokens + 2 * n,
    ]
    assert cache.write.ring_pos == cache.sink_tokens
    cache.validate_state()
