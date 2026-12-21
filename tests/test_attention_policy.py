import pytest
import torch
from b16.attention_policy import select_dense_attention
from b16.kv_cache import KVCache


def test_explicit_backends_do_not_fall_back(monkeypatch):
    import b16.attention_policy as policy

    q = torch.randn(1, 8, 2, 4)
    monkeypatch.setattr(policy, "_sage_supported", lambda q, head_dim: False)
    assert select_dense_attention(q, 4, None, "tri8").backend == "tri8"
    assert select_dense_attention(q, 4, None, "sdpa").backend == "sdpa"
    with pytest.raises(RuntimeError, match="unavailable or unsupported"):
        select_dense_attention(q, 4, None, "sage")


def test_masked_attention_uses_sdpa_only_for_auto(monkeypatch):
    import b16.attention_policy as policy

    q = torch.randn(1, 8, 2, 4)
    mask = torch.ones(8, 8, dtype=torch.bool)
    monkeypatch.setattr(policy, "_sage_supported", lambda q, head_dim: True)
    assert select_dense_attention(q, 4, mask, "auto").backend == "sdpa"
    assert select_dense_attention(q, 4, mask, "sdpa").backend == "sdpa"
    with pytest.raises(RuntimeError, match="does not support attention masks"):
        select_dense_attention(q, 4, mask, "sage")
    with pytest.raises(RuntimeError, match="does not support attention masks"):
        select_dense_attention(q, 4, mask, "tri8")


def test_auto_uses_sage_when_unmasked_and_supported(monkeypatch):
    import b16.attention_policy as policy

    q = torch.randn(1, 8, 2, 4)
    monkeypatch.setattr(policy, "_sage_supported", lambda q, head_dim: True)
    assert select_dense_attention(q, 4, None, "auto").backend == "sage"


def test_attention_view_hides_staging_representation():
    cache = KVCache(1, 1, 4, 2, 2, 4, dtype=torch.float32)
    view = cache.attention_view(0)
    assert isinstance(view, tuple)
    cache.stage(2)
    view = cache.attention_view(0)
    assert hasattr(view, "attend")
    assert hasattr(view, "attend_preq")
