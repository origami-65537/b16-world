# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""LoSA sparse-attention cache, mask, and conversion state."""

import torch

from . import flags
from .losa_online import OnlineLoSAMaskState


class LoSAState:
    """FlashInfer-layout cache storage and mask-phase state for LoSA."""

    def __init__(self):
        self.mode = flags.enum("B16_LOSA")
        if self.mode not in ("0", "dense", "oracle", "online"):
            raise ValueError(f"unknown B16_LOSA={self.mode!r}")
        self.idx = self.cnt = None
        self.active = False
        self.mask_bank = None
        self.mask_pos = None
        self.online = OnlineLoSAMaskState()

    @property
    def fi_layout(self):
        """LoSA always uses the FlashInfer physical cache layout."""
        return self.mode != "0"

    def reset(self):
        self.active = False
        self.mask_pos = None
        self.online.reset()
        if self.cnt is not None and self.mode in ("dense", "online"):
            self.cnt.fill_(self.idx.shape[-1])

    def setup(self, cache):
        """Allocate/load FlashInfer block-sparse cache state for LoSA."""
        if self.mode == "0":
            return
        pk8 = cache.preq.pk8
        if pk8 is None:
            raise RuntimeError("LoSA setup requires a prepared prequantized cache")
        layers, bsz = pk8.shape[:2]
        heads, cap = pk8.shape[2], pk8.shape[3]
        device = pk8.device
        if not cache.write.ring:
            raise RuntimeError("B16_LOSA currently requires ring+preq")
        if not cache.i8:
            raise RuntimeError("B16_LOSA currently requires the compact int8 ring master (B16_KV_I8=1)")
        if self.mode == "oracle" and cache.age_cache != "0":
            raise RuntimeError("B16_LOSA oracle masks are cache-layout specific; disable B16_AGE_CACHE")
        nq = cache.write.stage_tokens or cache.write.last_stage_tokens
        qb = (nq + 63) // 64
        kb = (cap + 63) // 64
        if self.idx is not None:
            return
        if self.mode == "dense":
            base = torch.arange(kb, device=device, dtype=torch.int32)
            idx = base.view(1, 1, 1, 1, kb).expand(
                layers, bsz, heads, qb, kb).contiguous()
            cnt = torch.full((layers, bsz, heads, qb), kb,
                             device=device, dtype=torch.int32)
        elif self.mode == "online":
            from . import losa_mass as _losa_mass_mod
            if not _losa_mass_mod._HAS_TRITON:
                raise RuntimeError("B16_LOSA=online requires Triton")
            base = torch.arange(kb, device=device, dtype=torch.int32)
            idx = base.view(1, 1, 1, 1, kb).expand(
                layers, bsz, heads, qb, kb).contiguous()
            cnt = torch.full((layers, bsz, heads, qb), kb,
                             device=device, dtype=torch.int32)
            slots = max(1, cache.local_tokens // max(1, nq))
            self.online.allocate(
                slots, layers, bsz, heads, qb, kb, nq, device)
        else:
            spec = flags.str_("B16_LOSA_MASK")
            if not spec:
                raise RuntimeError("B16_LOSA=oracle requires B16_LOSA_MASK")
            paths = [x for x in spec.split(",") if x]
            datas = [torch.load(path, map_location="cpu", weights_only=False)
                     for path in paths]
            capmax = max(int(d["idx"].shape[-1]) for d in datas)
            idxs, cnts, slots = [], [], []
            for pos, d in enumerate(datas):
                ix, cn = d["idx"], d["counts"]
                if ix.dim() != 4:
                    raise RuntimeError("LoSA phase masks must be [layers,H,QB,CAP]")
                if ix.shape[-1] < capmax:
                    ix = torch.cat(
                        (ix, torch.zeros((*ix.shape[:-1], capmax - ix.shape[-1]),
                                         dtype=ix.dtype)), dim=-1)
                idxs.append(ix)
                cnts.append(cn)
                slots.append(int(d.get("ring_slot", pos)))
            expected = (layers, heads, qb)
            if tuple(idxs[0].shape[:3]) != expected or tuple(cnts[0].shape) != expected:
                raise RuntimeError(
                    f"LoSA mask shape {tuple(idxs[0].shape)} / {tuple(cnts[0].shape)} "
                    f"does not match expected {expected}")
            self.mask_bank = (torch.stack(idxs).to(torch.int32),
                                    torch.stack(cnts).to(torch.int32), slots)
            idx = idxs[0].unsqueeze(1).to(device=device, dtype=torch.int32).contiguous()
            cnt = cnts[0].unsqueeze(1).to(device=device, dtype=torch.int32).contiguous()
            if bsz != 1:
                idx = idx.expand(layers, bsz, heads, qb, idx.shape[-1]).contiguous()
                cnt = cnt.expand(layers, bsz, heads, qb).contiguous()
            self.mask_pos = None
        self.idx = idx
        self.cnt = cnt
        torch._dynamo.mark_static_address(self.idx)
        torch._dynamo.mark_static_address(self.cnt)

    def select(self, physical_slot):
        """Copy the mask for this physical ring slot into the static inputs."""
        if self.mode == "online":
            self.online.select(
                physical_slot, self.idx, self.cnt)
            return
        if self.mode != "oracle" or self.mask_bank is None:
            return
        idxs, cnts, slots = self.mask_bank
        if physical_slot not in slots:
            raise RuntimeError(
                f"no LoSA oracle mask for physical ring slot {physical_slot}; "
                f"have {slots}")
        pos = slots.index(physical_slot)
        if pos == self.mask_pos:
            return
        idx = idxs[pos].unsqueeze(1).to(self.idx.device,
                                        dtype=torch.int32)
        cnt = cnts[pos].unsqueeze(1).to(self.cnt.device,
                                        dtype=torch.int32)
        if self.idx.shape[1] != 1:
            idx = idx.expand_as(self.idx)
            cnt = cnt.expand_as(self.cnt)
        self.idx.copy_(idx)
        self.cnt.copy_(cnt)
        self.mask_pos = pos

    def arm(self, chunk_index, physical_slot, preq_ready):
        """Runtime-enable mass capture for the first denoise step if due."""
        if (self.mode != "online" or not self.active
                or not preq_ready or physical_slot is None):
            return
        self.online.arm(chunk_index, physical_slot)

    def finish(self):
        """Build and install the mask measured by the first denoise step."""
        if self.mode == "online":
            self.online.finish(self.idx, self.cnt)

    def validate(self, cache, check):
        """Check LoSA live-mask and layout invariants."""
        src = cache.k8 if cache.i8 else cache.k
        heads = src.shape[3]
        if self.idx is not None:
            idx, cnt = self.idx, self.cnt
            check(idx.dim() == 5 and cnt.dim() == 4,
                  "LoSA live mask must be idx rank5/cnt rank4")
            if idx.dim() == 5 and cnt.dim() == 4:
                check(idx.shape[:-1] == cnt.shape,
                      "LoSA live idx/cnt leading shapes differ")
                check(idx.dtype == torch.int32 and cnt.dtype == torch.int32,
                      "LoSA live idx/cnt must be int32")
                if cnt.numel():
                    check(int(cnt.min()) >= 0 and int(cnt.max()) <= idx.shape[-1],
                          "LoSA live mask counts outside index width")
        self.online.validate(check)
        if self.fi_layout:
            check(cache.age_cache == "0",
                  "FI-primary LoSA layout combined with age cache")
            if cache.preq.pk8 is not None:
                check(cache.preq.pk8.shape[2] == heads,
                      "FI-primary K cache is not BHSD")
