# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Explicit mutable state for SageAttention V-scale calibration."""
from __future__ import annotations

import torch


class SageVScaleCalibration:
    """Collect, freeze, and expose a per-layer self-attention V amax.

    Calibration is an eager-only measurement phase. ``start`` clears any
    previous measurement, ``observe`` accumulates channel maxima, and
    ``finish`` freezes the result with the small fp8 headroom used by the
    demo static-calibration recipe. ``frozen`` returns ``None`` while
    measuring or when no measurement exists.
    """

    def __init__(self):
        self.value = None
        self.active = False

    def start(self):
        self.value = None
        self.active = True

    def observe(self, v):
        if not self.active:
            return
        from . import fp8gmm
        va = fp8gmm.v_channel_scale(v, 1.0)
        self.value = (va.clone() if self.value is None
                      else torch.maximum(self.value, va))

    def finish(self, headroom=1.05):
        self.active = False
        if self.value is not None:
            self.value = self.value * headroom

    def frozen(self):
        return None if self.active else self.value
