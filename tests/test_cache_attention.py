import pytest
import torch
from b16.cache_attention import CacheAttentionPlan


def test_no_cache_keeps_dense_inputs():
    k = torch.randn(1, 2, 3)
    v = torch.randn(1, 2, 3)
    out = CacheAttentionPlan(None, can_defer_rope=True,
                             attn_backend="auto").attend(k, v)
    assert not out.is_preq
    assert out.dense_kv[0] is k
    assert out.dense_kv[1] is v


def test_legacy_tuple_cache_is_prepended():
    ck = torch.randn(1, 2, 3)
    cv = torch.randn(1, 2, 3)
    k = torch.randn(1, 1, 3)
    v = torch.randn(1, 1, 3)
    out = CacheAttentionPlan((ck, cv), can_defer_rope=True,
                             attn_backend="auto").attend(k, v)
    rk, rv = out.dense_kv
    assert rk.shape[1] == 3
    assert rv.shape[1] == 3
    assert torch.equal(rk[:, :2], ck)
    assert torch.equal(rv[:, :2], cv)
    assert torch.equal(rk[:, 2:], k)


def test_ready_preq_cache_returns_opaque_payload_and_defers_rope():
    rope = (torch.zeros(2, 4), torch.zeros(2, 4))
    payload = (object(), object(), object(), object())
    seen = {}

    class Cache:
        preq_ready = True

        def attend_preq(self, k, v, rope=None):
            seen["rope"] = rope
            return payload

    plan = CacheAttentionPlan(Cache(), can_defer_rope=True,
                              attn_backend="auto")
    out = plan.attend(torch.randn(1, 2, 3), torch.randn(1, 2, 3), rope=rope)
    assert out.is_preq
    assert out.preq is payload
    assert out.rope_deferred
    assert seen["rope"] is rope


def test_non_sage_backend_does_not_defer_rope():
    rope = (torch.zeros(2, 4), torch.zeros(2, 4))
    payload = (object(), object(), object(), object())
    seen = {}

    class Cache:
        preq_ready = True

        def attend_preq(self, k, v, rope=None):
            seen["rope"] = rope
            return payload

    plan = CacheAttentionPlan(Cache(), can_defer_rope=True,
                              attn_backend="sdpa")
    out = plan.attend(torch.randn(1, 2, 3), torch.randn(1, 2, 3), rope=rope)
    assert out.is_preq
    assert not out.rope_deferred
    assert seen["rope"] is None


def test_deferred_rope_has_no_dense_fallback_after_payload_failure():
    class Cache:
        preq_ready = True

        def attend_preq(self, k, v, rope=None):
            return None

        def attend(self, k, v):
            raise AssertionError("dense fallback must not run")

    plan = CacheAttentionPlan(Cache(), can_defer_rope=True,
                              attn_backend="auto")
    with pytest.raises(RuntimeError, match="preq-ready cache"):
        plan.attend(torch.randn(1, 2, 3), torch.randn(1, 2, 3),
                    rope=(torch.zeros(2, 4), torch.zeros(2, 4)))
