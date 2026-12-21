# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Typed side outputs captured from the final DiT denoise step."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class DiTCapture:
    """Side outputs consumed by the KV refiner and streaming decoder.

    ``keys``/``values`` hold one canonical cache entry per DiT layer. Entries
    are bf16 tensors, or quantized tensor tuples when ``B16_CAPTURE_I8`` is
    active. ``features`` and ``embedding`` are decoder inputs produced once
    per forward pass.
    """

    keys: list[Any] = field(default_factory=list)
    values: list[Any] = field(default_factory=list)
    features: torch.Tensor | None = None
    embedding: torch.Tensor | None = None

    def clone_replay_outputs(self):
        """Clone CUDA-graph output buffers before the next replay overwrites them."""
        if self.features is None or self.embedding is None:
            raise RuntimeError("DiT capture is missing decoder outputs")
        self.features = self.features.clone()
        self.embedding = self.embedding.clone()
