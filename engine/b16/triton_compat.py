# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared Triton availability import for kernel modules."""

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - triton ships with cuda torch
    triton = tl = None
    _HAS_TRITON = False
