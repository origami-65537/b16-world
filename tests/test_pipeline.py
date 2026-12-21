import b16.dit as dit_mod
import pytest
import torch
from b16.attention_payloads import (
    PREQ_LAYOUT_FLASHINFER_BHSD,
    PREQ_LAYOUT_SAGE_NHD,
    CachePreqAttentionInputs,
    LoSAAttentionInputs,
)
from b16.config import CHUNK, LATENT_H, LATENT_W
from b16.dit import Attention, CausalVideoDiT, DiTBlock, DiTConfig, KVCache, _ring_quant_range
from b16.pipeline import Pipeline, _ring_skip_master_for_step


def _tiny(attn_backend="auto"):
    cfg = DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=2,
                    text_dim=64, sink_frames=2, local_attn_frames=3,
                    attn_backend=attn_backend)
    return CausalVideoDiT(cfg), cfg


def _pipe(steps=4, attn_backend="auto"):
    model, _ = _tiny(attn_backend)
    return Pipeline(model, steps=steps, chunk=CHUNK, sink_frames=2,
                    cache_frames=5)


def _cond(latents):
    cond = torch.randn(20, latents, LATENT_H, LATENT_W)
    ctx = torch.randn(512, 64)
    return cond, ctx




def test_prepare_camera_matches_per_block_film():
    model, _ = _tiny()
    rays = torch.randn(1, 384, CHUNK, LATENT_H, LATENT_W)
    grid = (CHUNK, LATENT_H // 2, LATENT_W // 2)
    cam, mods = model.prepare_camera(rays, grid)
    assert cam is not None
    assert len(mods) == len(model.blocks)
    for blk, mod in zip(model.blocks, mods):
        h = blk.cam_injector_layer2(
            torch.nn.functional.silu(blk.cam_injector_layer1(cam))) + cam
        expected = torch.cat([blk.cam_scale_layer(h),
                              blk.cam_shift_layer(h)], dim=-1)
        assert torch.equal(mod, expected)


def test_prepare_camera_delegates_grouped_impl(monkeypatch):
    model, _ = _tiny()
    rays = torch.randn(1, 384, CHUNK, LATENT_H, LATENT_W)
    grid = (CHUNK, LATENT_H // 2, LATENT_W // 2)
    sentinel = torch.zeros(len(model.blocks), 1, 1, 256)
    model.cam_group = {"sentinel": True}
    monkeypatch.setattr(model, "_cam_mod", lambda cam: sentinel)
    _, mods = model.prepare_camera(rays, grid)
    assert mods is sentinel


def test_schedule_descends():
    pipe = _pipe()
    assert len(pipe.timesteps) == 4
    assert all(a > b for a, b in zip(pipe.sigmas, pipe.sigmas[1:]))


def test_explicit_step_indices_accept_tuple():
    model, _ = _tiny()
    pipe = Pipeline(model, steps=4, chunk=CHUNK, sink_frames=2,
                    cache_frames=5, step_indices=(0, 2))
    assert len(pipe.timesteps) == 2
    assert len(pipe.sigmas) == 3


def test_two_chunks_roll_cache():
    pipe = _pipe()
    cond, ctx = _cond(2 * CHUNK)
    pipe.start(cond, ctx, seed=0)
    rays = torch.randn(1, 384, CHUNK, LATENT_H, LATENT_W)
    x0 = pipe.step(rays)
    assert x0.shape == (16, CHUNK, LATENT_H, LATENT_W)
    assert pipe.cache.written == CHUNK          # clean pass wrote chunk 0
    x1 = pipe.step(rays)
    assert x1.shape == (16, CHUNK, LATENT_H, LATENT_W)
    assert pipe.cache.written == 5            # capped at sink + local window


def test_capture_shapes():
    pipe = _pipe()
    seen = {}
    real_dit = pipe.dit
    cond, ctx = _cond(CHUNK)

    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = real_dit.cfg

        def forward(self, *a, capture=None, **kw):
            out = real_dit(*a, capture=capture, **kw)
            if capture is not None:
                seen.update(vars(capture))
            return out

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(real_dit, name)

    pipe.dit = Spy()
    pipe.start(cond, ctx, seed=0)
    pipe.step(torch.randn(1, 384, CHUNK, LATENT_H, LATENT_W))
    ft = (LATENT_H // 2) * (LATENT_W // 2)
    assert seen["features"].shape == (1, CHUNK * ft, 128)
    assert seen["embedding"].shape == (1, CHUNK, 1, 128)
    assert len(seen["keys"]) == 2
    assert seen["keys"][0].shape == (1, CHUNK * ft, 4, 32)


def test_start_reuses_cache_storage_and_resets_state():
    torch.manual_seed(0)
    pipe = _pipe()
    cond, ctx = _cond(CHUNK)
    rays = torch.randn(1, 384, CHUNK, LATENT_H, LATENT_W)
    pipe.start(cond, ctx, seed=0)
    cache = pipe.cache
    pipe.step(rays)
    assert cache.written == CHUNK

    pipe.start(cond, ctx, seed=1)
    assert pipe.cache is cache
    assert cache.written == 0
    assert cache.write.stage_w is None
    assert cache.write.stage_tokens == 0
    assert not cache.write.staged
    assert not cache.write.ring
    assert cache.write.ring_pos == cache.sink_tokens
    assert not cache.preq.ready

    reused = pipe.step(rays)
    torch.manual_seed(0)
    fresh_pipe = _pipe()
    fresh_pipe.start(cond, ctx, seed=1)
    fresh = fresh_pipe.step(rays)
    torch.testing.assert_close(reused, fresh)


def test_losa_attention_payload_is_typed_and_mass_is_atomic():
    base = [torch.zeros(1) for _ in range(6)]
    payload = LoSAAttentionInputs(*base)
    assert not payload.has_mass
    assert len(payload.base_tensors()) == 6
    with pytest.raises(ValueError, match="mass tensors"):
        LoSAAttentionInputs(*base, mass=torch.zeros(1))
    mass = [torch.zeros(1) for _ in range(4)]
    online = LoSAAttentionInputs(*base, *mass)
    assert online.has_mass
    assert len(online.mass_tensors()) == 10


def test_forward_preq_rejects_untyped_cache_payload():
    attn = Attention(128, 4)
    q = torch.zeros(1, 4, 4, 32)
    rope = (torch.zeros(4, 16), torch.zeros(4, 16))
    with pytest.raises(TypeError, match="CachePreqAttentionInputs"):
        attn.forward_preq(q, (None,) * 4, rope=rope)


def test_cache_preq_payload_is_compile_compatible():
    @torch.compile(backend="eager")
    def use_payload(k8, ks, v8, vs):
        payload = CachePreqAttentionInputs(
            k8, ks, v8, vs, PREQ_LAYOUT_SAGE_NHD)
        if payload.layout == PREQ_LAYOUT_SAGE_NHD:
            return (payload.k8.sum() + payload.ks.sum()
                    + payload.v8.view(torch.int8).sum() + payload.vs.sum())
        return payload.k8.sum()

    k8 = torch.ones(1, 2, 2, 4, dtype=torch.int8)
    ks = torch.ones(1, 2, 1)
    v8 = torch.ones(1, 4, 2, 64, dtype=torch.float8_e4m3fn)
    vs = torch.ones(1, 2, 4)

    assert torch.equal(
        use_payload(k8, ks, v8, vs),
        k8.sum() + ks.sum() + v8.view(torch.int8).sum() + vs.sum())


def test_forward_preq_uses_explicit_layout_not_shape_inference(monkeypatch):
    attn = Attention(128, 4)
    q = torch.zeros(1, 4, 4, 32)
    rope = (torch.zeros(4, 16), torch.zeros(4, 16))
    k8 = torch.zeros(1, 4, 4, 32)  # ambiguous dimensions: seq == heads
    ks = torch.zeros(1, 4, 1)
    v8 = torch.zeros(1, 32, 4, 64)
    vs = torch.zeros(1, 4, 32)
    calls = []

    def nhd(*args):
        calls.append("nhd")
        return torch.zeros_like(q)

    def hnd(*args):
        calls.append("hnd")
        return torch.zeros_like(q)

    monkeypatch.setattr(dit_mod, "_sage_cache_rope_call", nhd)
    monkeypatch.setattr(torch.ops, "b16",
                        type("Ops", (), {"sage_cache_attention_hnd_rope": staticmethod(hnd)})(),
                        raising=False)

    attn.forward_preq(
        q, CachePreqAttentionInputs(k8, ks, v8, vs, PREQ_LAYOUT_SAGE_NHD),
        rope=rope)
    assert calls == ["nhd"]

    attn.forward_preq(
        q, CachePreqAttentionInputs(k8, ks, v8, vs, PREQ_LAYOUT_FLASHINFER_BHSD),
        rope=rope)
    assert calls == ["nhd", "hnd"]


def test_rope_is_not_deferred_before_preq_ready():
    cfg = DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=1,
                    text_dim=64, sink_frames=2, local_attn_frames=3)
    block = DiTBlock(cfg)
    x = torch.randn(1, 2, 128)
    context = torch.randn(1, 2, 128)
    modulation = torch.randn(1, 6, 128)
    rope = (torch.randn(2, 16), torch.randn(2, 16))

    class Cache:
        preq_ready = False

        def attend_preq(self, k, v, rope=None):
            assert rope is None
            return None

        def attend(self, k, v):
            return k, v

    block(x, context, modulation, q_freqs=rope, kv_cache=Cache())


def test_rope_is_deferred_through_slot_preq_ready():
    cfg = DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=1,
                    text_dim=64, sink_frames=2, local_attn_frames=3)
    block = DiTBlock(cfg)
    x = torch.randn(1, 2, 128)
    context = torch.randn(1, 2, 128)
    modulation = torch.randn(1, 6, 128)
    rope = (torch.randn(2, 16), torch.randn(2, 16))

    class Cache:
        preq_ready = True

        def attend_preq(self, k, v, rope=None):
            assert rope is not None
            return None

        def attend(self, k, v):
            raise AssertionError("preq-ready slot must not use the fallback path")

    with pytest.raises(RuntimeError, match="preq-ready cache"):
        block(x, context, modulation, q_freqs=rope, kv_cache=Cache())

    cache = KVCache(1, 1, 5, 16, 2, 32, device="cpu", sink_frames=2)
    cache.preq.ready = True
    assert cache.attend_slot(0).preq_ready


def test_ring_quant_range_covers_mixed_blocks():
    # Demo cf18 values: frame-aligned ring slots are not 64-aligned, so
    # the quantization span must include both neighboring partial blocks.
    a, end = _ring_quant_range(9048, 6032, 27144)
    assert a == 9024
    assert end == 15104
    assert a % 64 == 0
    assert end % 64 == 0


def test_ring_skip_master_policy():
    # Refined chunks may skip every noisy write because repair overwrites the
    # slot; skipped-refiner chunks must write the final noisy step.
    assert _ring_skip_master_for_step(True, True, False)
    assert _ring_skip_master_for_step(True, True, True)
    assert _ring_skip_master_for_step(True, False, False)
    assert not _ring_skip_master_for_step(True, False, True)
    assert not _ring_skip_master_for_step(False, True, False)


def test_cache_configure_chunk_owns_transaction_state():
    cache = KVCache(1, 1, 5, 16, 2, 32, device="cpu", sink_frames=2)
    cache.configure_chunk(32, losa_active=True, skip_master_allowed=True)
    assert cache.losa.active
    assert cache.write.skip_master
    assert cache.write.staged
    with pytest.raises(RuntimeError, match="not committed"):
        cache.configure_chunk(32)
    cache.commit()
    cache.set_master_write_skip(True)
    assert cache.write.skip_master
    cache.require_master_writes()
    assert not cache.write.skip_master


def test_online_losa_mass_requires_preq_ready():
    cache = KVCache(1, 1, 5, 16, 2, 32, device="cpu", sink_frames=2)
    cache.losa.mode = "online"
    cache.losa.active = True
    cache.losa.online.mass_flag = torch.zeros(1, dtype=torch.int32)
    cache.arm_losa_mass(0, 0)
    assert cache.losa.online.pending_slot is None
    assert int(cache.losa.online.mass_flag.item()) == 0


def test_ring_position_state_machine_validate(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    cache = KVCache(1, 1, 18, 16, 2, 128, device="cpu",
                    sink_frames=6, quant_i8=True)
    cache.written = 18
    positions = []
    slots = []
    for _ in range(4):
        cache.stage(64)
        cache.validate_state()
        positions.append(cache.write.stage_w)
        slots.append(cache.physical_ring_slot(64))
        cache.commit()
        cache.validate_state()
    assert positions == [96, 160, 224, 96]
    assert slots == [0, 1, 2, 0]

    cache.stage(64)
    cache.write.stage_w += 1
    with pytest.raises(RuntimeError, match="chunk-slot aligned"):
        cache.validate_state()


def test_ring_rejects_non_chunk_aligned_geometry(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    with pytest.raises(ValueError, match="whole chunks"):
        _pipe()


def test_chunk_plan_disables_preq_for_explicit_non_sage(monkeypatch):
    monkeypatch.setenv("B16_SAGE_PREQ", "1")
    monkeypatch.setenv("B16_SAGE_DIRECT", "1")
    pipe = _pipe(attn_backend="sdpa")
    cond, ctx = _cond(CHUNK)
    pipe.start(cond, ctx, seed=0)

    plan = pipe._chunk_plan(0, pipe.frame_tokens() * pipe.chunk)
    assert not plan.preq_enabled


def test_chunk_plan_centralizes_cache_policy(monkeypatch):
    pipe = _pipe()
    pipe.refiner = object()
    cond, ctx = _cond(CHUNK)
    monkeypatch.setenv("B16_REFINER_EVERY", "2")
    monkeypatch.setenv("B16_LOSA_START", "1")
    monkeypatch.setenv("B16_SAGE_PREQ", "1")
    monkeypatch.setenv("B16_SAGE_DIRECT", "1")
    pipe.start(cond, ctx, seed=0)
    pipe.cache.losa.mode = "dense"

    plan0 = pipe._chunk_plan(0, pipe.frame_tokens() * pipe.chunk)
    assert plan0.clean_pass
    assert not plan0.will_refine
    assert plan0.preq_enabled
    assert not plan0.losa_active

    plan1 = pipe._chunk_plan(1, pipe.frame_tokens() * pipe.chunk)
    assert not plan1.clean_pass
    assert not plan1.will_refine
    assert plan1.losa_active
    assert plan1.ring_skip_master(False)
    assert not plan1.ring_skip_master(True)

    plan2 = pipe._chunk_plan(2, pipe.frame_tokens() * pipe.chunk)
    assert not plan2.clean_pass
    assert plan2.will_refine
    assert plan2.ring_skip_master(False)
    assert plan2.ring_skip_master(True)
