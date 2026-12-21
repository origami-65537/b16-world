# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""State-machine invariant checks for the decomposed KV cache objects."""
import pytest
import torch
from b16.age_cache import AgeCacheLayout
from b16.config import CHUNK, FRAME_TOKENS
from b16.dit import KVCache


def _ring_cache(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    cache = KVCache(1, 1, 7, 16, 2, 32, device="cpu",
                    sink_frames=2, quant_i8=True)
    cache.written = cache.cache_frames
    cache.stage(16)
    assert cache.write.ring
    return cache


def test_preq_layout_invariants_accept_valid_and_reject_corrupt(monkeypatch):
    cache = _ring_cache(monkeypatch)
    cap = cache.k8.shape[2]
    cache.preq.allocate(1, 1, cap, 2, 32, torch.device("cpu"))
    first = cache.preq.pk8
    cache.preq.allocate(1, 1, cap, 2, 32, torch.device("cpu"))
    assert cache.preq.pk8 is first
    with pytest.raises(RuntimeError, match="layout changed"):
        cache.preq.allocate(1, 1, cap, 4, 32, torch.device("cpu"))
    cache.preq.ready = True
    cache.validate_state()

    cache.preq.pks = torch.zeros((1, 1, 2, 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="K scale shape"):
        cache.validate_state()


def test_age_index_invariants_cover_slot_count_and_range(monkeypatch):
    cache = _ring_cache(monkeypatch)
    cap = cache.k8.shape[2]
    slots = cache.local_tokens // 16
    cache.preq.age_indices = [
        torch.arange(4, dtype=torch.int32) for _ in range(slots)]
    cache.validate_state()

    cache.preq.age_indices[0] = torch.tensor([cap], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="outside master cache"):
        cache.validate_state()

    cache.preq.age_indices = cache.preq.age_indices[:-1]
    with pytest.raises(RuntimeError, match="index count"):
        cache.validate_state()


def test_online_losa_mask_invariants(monkeypatch):
    monkeypatch.setenv("B16_LOSA", "online")
    cache = _ring_cache(monkeypatch)
    cache.losa.idx = torch.arange(2, dtype=torch.int32).reshape(1, 1, 1, 1, 2)
    cache.losa.cnt = torch.full((1, 1, 1, 1), 2, dtype=torch.int32)
    cache.losa.online.allocate(3, 1, 1, 1, 1, 2, 16, torch.device("cpu"))
    cache.losa.online.ready = {0, 2}
    cache.validate_state()

    cache.losa.cnt.fill_(3)
    with pytest.raises(RuntimeError, match="counts outside"):
        cache.validate_state()
    cache.losa.cnt.fill_(2)

    cache.losa.online.pending_slot = 3
    with pytest.raises(RuntimeError, match="pending slot"):
        cache.validate_state()


def test_reset_returns_transaction_state_to_valid_initial_phase(monkeypatch):
    cache = _ring_cache(monkeypatch)
    cache.commit()
    cache.configure_chunk(16, losa_active=True, skip_master_allowed=True)
    cache.commit()
    cache.preq.ready = True
    cache.reset()
    assert cache.written == 0
    assert not cache.write.staged
    assert not cache.write.ring
    assert cache.write.ring_pos == cache.sink_tokens
    assert not cache.preq.ready
    assert not cache.losa.active
    cache.validate_state()


def test_ring_write_transaction_cycles_physical_slots(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    cache = KVCache(1, 1, 8, 16, 2, 32, device="cpu",
                    sink_frames=2, quant_i8=True)
    n = 32
    observed = []
    for _ in range(9):
        cache.configure_chunk(n)
        observed.append((cache.write.ring, cache.write.stage_w,
                         cache.write.ring_pos, cache.written))
        cache.validate_state()
        cache.commit()
        cache.validate_state()

    assert observed == [
        (False, 0, 32, 0),
        (False, 32, 32, 2),
        (False, 64, 32, 4),
        (False, 96, 32, 6),
        (True, 32, 32, 8),
        (True, 64, 64, 8),
        (True, 96, 96, 8),
        (True, 32, 32, 8),
        (True, 64, 64, 8),
    ]
    assert cache.write.ring_pos == 96
    assert cache.written == cache.cache_frames


def test_ring_position_corruption_fails_at_transition_boundary(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    cache = KVCache(1, 1, 8, 16, 2, 32, device="cpu",
                    sink_frames=2, quant_i8=True)
    cache.written = cache.cache_frames

    cache.configure_chunk(32)
    assert cache.write.ring
    cache.write.ring_pos += 16
    with pytest.raises(RuntimeError, match="diverged from ring_pos"):
        cache.commit()

    cache = KVCache(1, 1, 8, 16, 2, 32, device="cpu",
                    sink_frames=2, quant_i8=True)
    cache.written = cache.cache_frames
    cache.write.ring_pos = cache.sink_tokens + 16
    with pytest.raises(RuntimeError, match="chunk-slot aligned"):
        cache.configure_chunk(32)


def test_timesparse_age_layout_is_derived_and_block_aligned():
    layout = AgeCacheLayout.timesparse(FRAME_TOKENS)
    n = CHUNK * FRAME_TOKENS
    assert layout.history_tokens == n + ((64 - (2 * n) % 64) % 64)
    assert layout.current_offset == layout.history_tokens + n
    assert layout.capacity == layout.current_offset + n
    assert layout.current_offset % 64 == 0
    # Regression anchors for the validated cf18/4-frame demo profile.
    assert (layout.history_tokens, layout.current_offset, layout.capacity) == (
        6064, 12096, 18128)
