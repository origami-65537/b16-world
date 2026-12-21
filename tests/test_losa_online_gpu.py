# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""GPU-only checks for online LoSA mass construction."""
import pytest
import torch
from b16 import losa_mass

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not losa_mass._HAS_TRITON,
    reason="CUDA+Triton required")


def _reference_mass(q8, qs, k8, ks):
    # q8/k8: BHSD int8; scales use the Sage per-warp/per-block layouts.
    B, H, L, D = q8.shape
    S = k8.shape[2]
    nqb = (L + 63) // 64
    nkb = ks.shape[-1]
    out = torch.zeros((B, H, nqb, nkb), device=q8.device,
                      dtype=torch.float32)
    for b in range(B):
        for h in range(H):
            qsc = qs[b, h].repeat_interleave(32)[:L]
            ksc = ks[b, h].repeat_interleave(64)[:S]
            qf = q8[b, h].float() * qsc[:, None]
            kf = k8[b, h].float().permute(1, 0) * ksc[None, :]
            z = torch.full((L, nkb * 64), float("-inf"), device=q8.device)
            z[:, :S] = (qf @ kf) * D ** -0.5
            p = z.softmax(-1)
            zb = p.reshape(L, nkb, 64).sum(-1)
            pad = (-L) % 64
            if pad:
                zb = torch.cat((zb, torch.zeros(
                    (pad, nkb), device=q8.device)), 0)
            out[b, h] = zb.reshape(nqb, 64, nkb).sum(1)
    return out


def test_online_mass_matches_reference_and_flag_skips():
    torch.manual_seed(0)
    B, H, L, S, D = 1, 2, 130, 200, 128
    nqp = ((L + 127) // 128) * 4
    nkb = (S + 63) // 64
    q8 = torch.randint(-127, 128, (B, H, L, D), dtype=torch.int8,
                       device="cuda")
    k8 = torch.randint(-127, 128, (B, H, S, D), dtype=torch.int8,
                       device="cuda")
    qs = torch.rand((B, H, nqp), device="cuda") * 0.002 + 0.0005
    ks = torch.rand((B, H, nkb), device="cuda") * 0.002 + 0.0005
    nqb = (L + 63) // 64
    lpad = nqb * 64
    u = torch.empty((B, H, nkb, lpad), device="cuda", dtype=torch.float32)
    den = torch.empty((B, H, L), device="cuda", dtype=torch.float32)
    mass = torch.empty((B, H, nqb, nkb), device="cuda", dtype=torch.float32)
    flag = torch.ones(1, device="cuda", dtype=torch.int32)

    losa_mass.mass_bhsd(q8, qs, k8, ks, u, den, mass, flag)
    ref = _reference_mass(q8, qs, k8, ks)
    torch.cuda.synchronize()
    assert (mass - ref).abs().max().item() < 3e-5

    before = mass.clone()
    u.fill_(123.0)
    flag.zero_()
    losa_mass.mass_bhsd(q8, qs, k8, ks, u, den, mass, flag)
    torch.cuda.synchronize()
    assert torch.equal(mass, before)
    assert bool((u == 123.0).all().item())


def test_online_mass_cuda_graph_replay_flag():
    torch.manual_seed(1)
    B, H, L, S, D = 1, 1, 130, 200, 128
    nqp = ((L + 127) // 128) * 4
    nkb = (S + 63) // 64
    nqb = (L + 63) // 64
    lpad = nqb * 64
    q8 = torch.randint(-127, 128, (B, H, L, D), dtype=torch.int8,
                       device="cuda")
    k8 = torch.randint(-127, 128, (B, H, S, D), dtype=torch.int8,
                       device="cuda")
    qs = torch.rand((B, H, nqp), device="cuda") * 0.002 + 0.0005
    ks = torch.rand((B, H, nkb), device="cuda") * 0.002 + 0.0005
    u = torch.empty((B, H, nkb, lpad), device="cuda", dtype=torch.float32)
    den = torch.empty((B, H, L), device="cuda", dtype=torch.float32)
    mass = torch.zeros((B, H, nqb, nkb), device="cuda", dtype=torch.float32)
    flag = torch.zeros(1, device="cuda", dtype=torch.int32)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            losa_mass.mass_bhsd(q8, qs, k8, ks, u, den, mass, flag)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        losa_mass.mass_bhsd(q8, qs, k8, ks, u, den, mass, flag)

    mass.zero_()
    flag.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(mass, torch.zeros_like(mass))

    k8.copy_(torch.randint_like(k8, -127, 128))
    flag.fill_(1)
    graph.replay()
    torch.cuda.synchronize()
    ref = _reference_mass(q8, qs, k8, ks)
    assert (mass - ref).abs().max().item() < 3e-5


def test_online_refresh_tracks_each_ring_slot(monkeypatch):
    from b16.dit import KVCache
    monkeypatch.setenv("B16_LOSA_REFRESH_EVERY", "3")
    c = KVCache.__new__(KVCache)
    from b16.losa_state import LoSAState
    c.losa = LoSAState()
    slots, layers, bsz, heads, qb, kb = 3, 1, 1, 1, 1, 2
    c.losa.mode = "online"
    c.losa.active = True
    from b16.kv_preq import PreqCacheState
    c.preq = PreqCacheState()
    c.preq.ready = True
    from b16.losa_online import OnlineLoSAMaskState
    online = c.losa.online = OnlineLoSAMaskState()
    online.mass_flag = torch.zeros(1, device="cuda", dtype=torch.int32)
    online.ready = set(range(slots))
    online.last_refresh = [0] * slots
    online.next_refresh_slot = 1
    online.last_refresh_chunk = 0
    online.pending_slot = None
    online.pending_chunk = None
    online.idx = torch.zeros(
        (slots, layers, bsz, heads, qb, kb), device="cuda", dtype=torch.int32)
    online.cnt = torch.zeros(
        (slots, layers, bsz, heads, qb), device="cuda", dtype=torch.int32)
    online.mass = torch.rand(
        (layers, bsz, heads, qb, kb), device="cuda")
    c.losa.idx = torch.zeros(
        (layers, bsz, heads, qb, kb), device="cuda", dtype=torch.int32)
    c.losa.cnt = torch.zeros(
        (layers, bsz, heads, qb), device="cuda", dtype=torch.int32)

    refreshes = []
    ring_slots = [1, 2, 0]
    for chunk in range(3, 24):
        slot = ring_slots[(chunk - 3) % len(ring_slots)]
        c.arm_losa_mass(chunk, slot)
        if int(online.mass_flag.item()):
            assert online.pending_slot == slot
            refreshes.append((chunk, slot))
            c.finish_losa_mass()
        else:
            assert online.pending_slot is None
    assert {slot for _, slot in refreshes} == {0, 1, 2}
    intervals = [b[0] - a[0] for a, b in zip(refreshes, refreshes[1:])]
    assert min(intervals) >= 3
