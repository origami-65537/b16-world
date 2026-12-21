# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Routing between a DiT block and the rolling attention-cache implementations.

The model only needs one answer from this module: whether attention should
consume dense ``(k, v)`` tensors or a typed prequantized payload. Cache
specifics — staged slots, derived-cache readiness, fused RoPE, typed preq
payloads, and the legacy dense-cache tuple fallback — stay behind this small
boundary.
"""

from dataclasses import dataclass

import torch

from .attention_payloads import CachePreqAttentionInputs


@dataclass(frozen=True)
class CacheAttentionResult:
    """Attention inputs selected for one block invocation."""

    dense_kv: tuple | None = None
    preq: CachePreqAttentionInputs | None = None
    rope_deferred: bool = False

    @property
    def is_preq(self):
        return self.preq is not None


class CacheAttentionPlan:
    """Cache-facing attention plan for one DiT block call.

    ``can_defer_rope`` is false when the caller still needs post-RoPE dense
    K/V as a side output. Deferred RoPE is valid only for the staged
    prequantized fast path, where the quantization kernel rotates K in
    registers instead of materializing a post-RoPE bf16 copy.
    """

    def __init__(self, kv_cache, *, can_defer_rope, attn_backend):
        self.kv_cache = kv_cache
        self.has_cache_api = (kv_cache is not None
                              and hasattr(kv_cache, "attend_preq"))
        self.preq_ready = bool(self.has_cache_api
                               and getattr(kv_cache, "preq_ready", False))
        self.defer_rope = bool(can_defer_rope
                               and self.preq_ready
                               and attn_backend not in ("sdpa", "tri8"))

    def attend(self, k, v, *, rope=None):
        """Write/route current K/V and return the attention input payload."""
        cache = self.kv_cache
        if cache is None:
            return CacheAttentionResult(dense_kv=(k, v))
        if self.has_cache_api:
            preq = cache.attend_preq(
                k, v, rope=rope if self.defer_rope else None)
            if preq is not None:
                return CacheAttentionResult(
                    preq=preq, rope_deferred=self.defer_rope)
            if self.defer_rope:
                raise RuntimeError(
                    "preq-ready cache returned no attention payload")
            k, v = cache.attend(k, v)
        elif hasattr(cache, "attend"):
            k, v = cache.attend(k, v)
        else:
            # Legacy tuple path retained for tests and simple non-transactional
            # callers: ``(cached_k, cached_v)`` prepended to the current chunk.
            k = torch.cat([cache[0], k], dim=1)
            v = torch.cat([cache[1], v], dim=1)
        return CacheAttentionResult(dense_kv=(k, v))
