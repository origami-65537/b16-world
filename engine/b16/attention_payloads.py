# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Typed attention payload objects shared by the cache and DiT layers."""
from __future__ import annotations

from dataclasses import dataclass

import torch

PREQ_LAYOUT_SAGE_NHD = "sage-nhd-k-dhp-v"
PREQ_LAYOUT_FLASHINFER_BHSD = "flashinfer-bhsd-k-hds-v"
PREQ_LAYOUTS = (PREQ_LAYOUT_SAGE_NHD, PREQ_LAYOUT_FLASHINFER_BHSD)


@dataclass(frozen=True)
class LoSAAttentionInputs:
    """FlashInfer sparse-attention inputs for one layer.

    Dense/oracle LoSA uses the first six tensors. Online LoSA additionally
    carries mass-accumulation tensors; those four are all-or-none.
    """

    k8: torch.Tensor
    ks: torch.Tensor
    v8: torch.Tensor
    vs: torch.Tensor
    idx: torch.Tensor
    cnt: torch.Tensor
    mass: torch.Tensor | None = None
    mass_u: torch.Tensor | None = None
    mass_den: torch.Tensor | None = None
    mass_flag: torch.Tensor | None = None

    def __post_init__(self):
        mass_parts = (self.mass, self.mass_u, self.mass_den, self.mass_flag)
        if any(x is not None for x in mass_parts) and any(x is None for x in mass_parts):
            raise ValueError("online LoSA mass tensors must be provided together")

    @property
    def has_mass(self):
        return self.mass is not None

    def base_tensors(self):
        return (self.k8, self.ks, self.v8, self.vs, self.idx, self.cnt)

    def mass_tensors(self):
        if not self.has_mass:
            raise ValueError("online LoSA mass tensors are not present")
        return self.base_tensors() + (self.mass, self.mass_u,
                                      self.mass_den, self.mass_flag)


@dataclass(frozen=True)
class CachePreqAttentionInputs:
    """Prequantized rolling-cache attention inputs with an explicit layout.

    ``layout`` names the physical K/V arrangement of the quantized cache;
    callers must never infer it from tensor dimensions. ``losa`` is present
    only when the active chunk uses a LoSA sparse-attention mask.
    """

    k8: torch.Tensor
    ks: torch.Tensor
    v8: torch.Tensor
    vs: torch.Tensor
    layout: str
    losa: LoSAAttentionInputs | None = None

    def __post_init__(self):
        if self.layout not in PREQ_LAYOUTS:
            raise ValueError(
                f"unknown preq cache layout {self.layout!r}; "
                f"expected one of {list(PREQ_LAYOUTS)}")
        if self.losa is not None and not isinstance(self.losa, LoSAAttentionInputs):
            raise TypeError("losa must be a LoSAAttentionInputs payload from KVCache")
        if (self.losa is not None
                and self.layout != PREQ_LAYOUT_FLASHINFER_BHSD):
            raise ValueError("LoSA sparse attention requires the FlashInfer preq layout")

    def base_tensors(self):
        return (self.k8, self.ks, self.v8, self.vs)
