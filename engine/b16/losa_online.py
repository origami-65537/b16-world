# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Online LoSA mask measurement and refresh state."""
from __future__ import annotations

import torch

from . import flags


class OnlineLoSAMaskState:
    """Physical-ring-slot mask bank plus its measurement transaction state."""

    def __init__(self):
        self.idx = self.cnt = None
        self.ready = set()
        self.last_refresh = None
        self.next_refresh_slot = 0
        self.last_refresh_chunk = -10**9
        self.pending_slot = None
        self.pending_chunk = None
        self.mass = self.mass_u = self.mass_den = self.mass_flag = None

    def allocate(self, slots, layers, bsz, heads, qb, kb, nq, device):
        """Allocate static CUDA-graph buffers for one mask per ring slot."""
        self.idx = torch.empty((slots, layers, bsz, heads, qb, kb),
                               dtype=torch.int32, device=device)
        self.cnt = torch.empty((slots, layers, bsz, heads, qb),
                               dtype=torch.int32, device=device)
        self.ready = set()
        self.last_refresh = [-10**9] * slots
        self.mass = torch.empty((layers, bsz, heads, qb, kb),
                                dtype=torch.float32, device=device)
        self.mass_u = torch.empty((bsz, heads, kb, qb * 64),
                                  dtype=torch.float32, device=device)
        self.mass_den = torch.empty((bsz, heads, nq),
                                    dtype=torch.float32, device=device)
        self.mass_flag = torch.zeros((1,), dtype=torch.int32, device=device)
        for t in (self.idx, self.cnt, self.mass, self.mass_u,
                  self.mass_den, self.mass_flag):
            torch._dynamo.mark_static_address(t)

    def reset(self):
        """Start a new world while keeping static backing storage allocated."""
        self.ready.clear()
        if self.last_refresh is not None:
            self.last_refresh[:] = [-10**9] * len(self.last_refresh)
        self.next_refresh_slot = 0
        self.last_refresh_chunk = -10**9
        self.pending_slot = None
        self.pending_chunk = None
        if self.mass_flag is not None:
            self.mass_flag.fill_(0)

    def select(self, physical_slot, live_idx, live_cnt):
        """Copy this slot's measured mask, or a dense count, into live inputs."""
        if self.idx is None:
            return
        if physical_slot >= self.idx.shape[0]:
            raise RuntimeError(
                f"online LoSA ring slot {physical_slot} exceeds bank")
        if physical_slot in self.ready:
            live_idx.copy_(self.idx[physical_slot])
            live_cnt.copy_(self.cnt[physical_slot])
        else:
            # The live index buffer is always a full permutation (initial
            # arange or a complete argsort), so a full count is exactly dense.
            live_cnt.fill_(live_idx.shape[-1])

    def arm(self, chunk_index, physical_slot):
        """Begin mass capture when this slot is unmeasured or due for refresh."""
        if self.mass_flag is None:
            return False
        due = physical_slot not in self.ready
        if not due:
            every = flags.int_("B16_LOSA_REFRESH_EVERY")
            # Rotate the target physical slot instead of firing on a fixed
            # chunk modulo. The interval is a minimum: when the next target
            # slot just passed, refresh waits for its next occurrence.
            due = (every > 0
                   and physical_slot == self.next_refresh_slot
                   and chunk_index - self.last_refresh_chunk >= every)
        self.pending_slot = physical_slot if due else None
        self.pending_chunk = chunk_index if due else None
        self.mass_flag.fill_(1 if due else 0)
        return due

    def validate(self, check):
        """Check online mask-bank and refresh transaction invariants."""
        if self.idx is None:
            return
        slots = self.idx.shape[0]
        check(self.cnt is not None and self.cnt.shape[0] == slots,
              "online LoSA idx/cnt slot counts differ")
        check(self.last_refresh is not None and len(self.last_refresh) == slots,
              "online LoSA refresh count does not match ring slots")
        check(all(0 <= x < slots for x in self.ready),
              "online LoSA ready set contains an invalid ring slot")
        check(0 <= self.next_refresh_slot < slots,
              "online LoSA next refresh slot outside ring slots")
        check(self.pending_slot is None or 0 <= self.pending_slot < slots,
              "online LoSA pending slot outside ring slots")

    def finish(self, live_idx, live_cnt):
        """Build and install the mask measured by the first denoise step."""
        slot = self.pending_slot
        if slot is None:
            return
        self.pending_slot = None
        if self.pending_chunk is not None:
            self.last_refresh[slot] = self.pending_chunk
            self.last_refresh_chunk = self.pending_chunk
            self.next_refresh_slot = (slot + 1) % len(self.last_refresh)
            self.pending_chunk = None
        self.mass_flag.fill_(0)
        from .losa_mass import select_mask
        threshold = flags.float_("B16_LOSA_MASS_THRESHOLD")
        # Per-layer selection keeps the temporary sort/cumsum footprint small;
        # the full all-layer tensor is large enough to matter on 16 GB cards.
        for layer in range(self.mass.shape[0]):
            idx, cnt = select_mask(self.mass[layer], threshold)
            self.idx[slot, layer].copy_(idx)
            self.cnt[slot, layer].copy_(cnt)
        self.ready.add(slot)
        live_idx.copy_(self.idx[slot])
        live_cnt.copy_(self.cnt[slot])
