# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Dense-attention backend selection, kept separate from kernel dispatch."""
from dataclasses import dataclass

from . import flags
from .attention_ops import _sage_supported


@dataclass(frozen=True)
class DenseAttentionSelection:
    """The backend chosen for one dense attention invocation."""

    backend: str

    @property
    def use_sage(self):
        return self.backend == "sage"


def select_dense_attention(q, head_dim, mask, requested):
    """Validate ``requested`` and choose the executable dense backend.

    This is the single owner of the user-visible fallback contract: explicit
    ``sage``/``tri8`` never silently fall back, while ``auto`` may use SDPA
    when Sage is unavailable or a mask is required.
    """
    valid = set(flags.choices("B16_ATTN"))
    if requested not in valid:
        raise ValueError(
            f"unknown attention backend {requested!r}; "
            f"expected one of {sorted(valid)}")
    if mask is not None and requested in ("sage", "tri8"):
        raise RuntimeError(
            f"attention backend {requested!r} does not support "
            "attention masks; use 'sdpa' or 'auto'")
    if mask is not None:
        return DenseAttentionSelection("sdpa")
    if requested == "tri8":
        return DenseAttentionSelection("tri8")
    if requested == "sage":
        if not _sage_supported(q, head_dim):
            raise RuntimeError(
                "attention backend 'sage' was requested explicitly, but "
                "sageattention is unavailable or unsupported for this "
                "device/head_dim")
        return DenseAttentionSelection("sage")
    if requested == "auto" and _sage_supported(q, head_dim):
        return DenseAttentionSelection("sage")
    return DenseAttentionSelection("sdpa")
