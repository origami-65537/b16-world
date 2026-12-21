"""Derived Sage prequantized cache state.

The authoritative KV cache owns the master K/V contents. This object owns the
separately derived quantized representation used by Sage fast paths, including
its allocation and lifetime flags. It intentionally contains no write-policy
logic; `KVCache` still coordinates when the derived cache is built or
rewritten. It also owns construction and refresh of that derived representation.
"""

from dataclasses import dataclass

import torch

from . import flags, fp8gmm
from .attention_payloads import (
    PREQ_LAYOUT_FLASHINFER_BHSD,
    PREQ_LAYOUT_SAGE_NHD,
    CachePreqAttentionInputs,
    LoSAAttentionInputs,
)
from .config import FRAME_TOKENS


@dataclass(frozen=True)
class PreqCacheLayout:
    """Shape contract of one derived prequantized-cache allocation."""

    layers: int
    bsz: int
    cap: int
    heads: int
    hd: int
    fi_layout: bool = False

    @property
    def blocks(self):
        return (self.cap + 63) // 64

    @property
    def padded_cap(self):
        return self.blocks * 64

    @property
    def k_shape(self):
        if self.fi_layout:
            return (self.layers, self.bsz, self.heads, self.cap, self.hd)
        return (self.layers, self.bsz, self.cap, self.heads, self.hd)

    @property
    def v_shape(self):
        if self.fi_layout:
            return (self.layers, self.bsz, self.heads, self.hd, self.padded_cap)
        return (self.layers, self.bsz, self.hd, self.heads, self.padded_cap)

    @property
    def k_scale_shape(self):
        return (self.layers, self.bsz, self.heads, self.blocks)

    @property
    def v_scale_shape(self):
        return (self.layers, self.bsz, self.heads, self.hd)

    @property
    def kernel_layout(self):
        """Physical layout consumed by the attention kernel dispatch."""
        return (PREQ_LAYOUT_FLASHINFER_BHSD if self.fi_layout
                else PREQ_LAYOUT_SAGE_NHD)


class PreqCacheState:
    """Derived quantized cache tensors and their readiness transaction state."""

    def __init__(self):
        self.ready = False
        self.pk8 = self.pks = self.pv8 = self.pvs = self.pvsc = None
        self.a = 0
        self.ring_init = False
        self.age_indices = None
        self.layout = None

    def reset(self):
        self.ready = False
        self.a = 0
        self.ring_init = False

    def allocate(self, layers, bsz, cap, heads, hd, device, fi_layout=False):
        """Allocate the standard full-capacity derived cache once."""
        layout = PreqCacheLayout(layers, bsz, cap, heads, hd, fi_layout)
        if self.pk8 is not None:
            if self.layout != layout:
                raise RuntimeError("preq cache layout changed without reallocation")
            return
        self._allocate(layout, device)

    def allocate_age(self, layers, bsz, cap, heads, hd, device):
        """Allocate/reallocate the reduced temporal-keyframe cache layout."""
        layout = PreqCacheLayout(layers, bsz, cap, heads, hd)
        if self.pk8 is not None and self.layout == layout:
            return
        self._allocate(layout, device)

    def _allocate(self, layout, device):
        self.layout = layout
        self.pk8 = torch.empty(layout.k_shape, dtype=torch.int8, device=device)
        self.pks = torch.empty(layout.k_scale_shape,
                               dtype=torch.float32, device=device)
        self.pv8 = torch.empty(layout.v_shape, dtype=torch.float8_e4m3fn,
                               device=device)
        self.pvs = torch.empty(layout.v_scale_shape,
                               dtype=torch.float32, device=device)
        self.pvsc = torch.empty_like(self.pvs)
        self._mark_static()

    def _mark_static(self):
        for t in (self.pk8, self.pks, self.pv8, self.pvs, self.pvsc):
            torch._dynamo.mark_static_address(t)

    def _fi_layout(self):
        if self.layout is None:
            raise RuntimeError("preq cache layout is not allocated")
        return self.layout.fi_layout

    def _kernel_layout(self):
        if self.layout is None:
            raise RuntimeError("preq cache layout is not allocated")
        return self.layout.kernel_layout

    @staticmethod
    def _can_prepare(cache, v_amaxes):
        if not cache.write.staged or v_amaxes is None:
            return False
        if cache.i8 and not cache.write.ring:
            return False
        steady = cache.written >= cache.cache_frames
        return steady and not any(x is None for x in v_amaxes)

    @staticmethod
    def _age_layout_active(cache):
        return (cache.write.ring and cache.i8
                and cache.age_cache == "timesparse"
                and cache.frame_tokens == FRAME_TOKENS
                and cache.write.stage_tokens == 4 * FRAME_TOKENS
                and cache.local_tokens == 12 * cache.frame_tokens
                and cache.sink_tokens == 6 * cache.frame_tokens)

    def _copy_v_scales(self, layer, v_amax):
        self.pvs[layer].copy_(v_amax)
        self.pvsc[layer].copy_(v_amax / 2.25)

    def _prepare_ring(self, cache, v_amaxes, layers, bsz, heads, hd, cap):
        if not self.ring_init:
            src = cache.k8 if cache.i8 else cache.k
            z = torch.empty((bsz, 1, heads, hd), dtype=torch.bfloat16,
                            device=src.device)
            for layer in range(layers):
                if cache.i8:
                    fp8gmm.kv_quant_write_ring_qmaster(
                        cache.k8[layer], cache.ks[layer], z,
                        cache.v8[layer], cache.vs[layer], z,
                        self.pk8[layer], self.pks[layer],
                        self.pv8[layer], v_amaxes[layer],
                        0, cap, 0, cap, 2.25,
                        fi_layout=self._fi_layout())
                else:
                    fp8gmm.k_quant_write(
                        cache.k[layer], self.pk8[layer], self.pks[layer], 0)
                    fp8gmm.v_tppq_write(
                        cache.v[layer], self.pv8[layer], v_amaxes[layer],
                        0, 2.25)
                self._copy_v_scales(layer, v_amaxes[layer])
            self.ring_init = True
        self.ready = True
        return True

    def _prepare_linear(self, cache, v_amaxes, layers, aligned_prefix):
        for layer in range(layers):
            fp8gmm.k_quant_write(
                cache.k[layer][:, :aligned_prefix], self.pk8[layer],
                self.pks[layer], 0)
            fp8gmm.v_tppq_write(
                cache.v[layer][:, :aligned_prefix], self.pv8[layer],
                v_amaxes[layer], 0, 2.25)
            self._copy_v_scales(layer, v_amaxes[layer])
        self.a = aligned_prefix
        self.ready = True
        return True

    def prepare(self, cache, v_amaxes):
        """Quantize the steady rolling-cache prefix once for this chunk.

        The last partial 64-token block is deliberately left out; every
        denoise step rewrites that tiny boundary block together with the
        current chunk. This preserves exact dynamic-quantization numerics
        while avoiding a full-cache quantization pass per step.
        """
        self.ready = False
        if not self._can_prepare(cache, v_amaxes):
            return False
        src = cache.k8 if cache.i8 else cache.k
        cap = src.shape[2]
        aligned_prefix = (cache.write.stage_w // 64) * 64
        layers, bsz, _, heads, hd = src.shape
        if self._age_layout_active(cache):
            return self._prepare_age(cache, v_amaxes)
        self.allocate(layers, bsz, cap, heads, hd, src.device,
                      fi_layout=cache.losa.fi_layout)
        if cache.write.ring:
            return self._prepare_ring(
                cache, v_amaxes, layers, bsz, heads, hd, cap)
        return self._prepare_linear(cache, v_amaxes, layers, aligned_prefix)

    def _prepare_age(self, cache, v_amaxes):
        """Build the reduced temporal-keyframe Sage cache for this chunk.

        Layout: selected full-resolution sink/older history, dense previous
        chunk, dense current chunk. The current offset is
        64-aligned; history+previous are quantized together so their internal
        boundary is scored correctly. A thin strided raw-token prefix pads
        the frame-aligned history to the layout size.
        """
        src = cache.k8
        layers, bsz, _, heads, hd = src.shape
        capc = cache.age_layout.capacity
        self.allocate_age(layers, bsz, capc, heads, hd, src.device)
        n = cache.write.stage_tokens or cache.write.last_stage_tokens
        slots = max(1, cache.local_tokens // n)
        cur = (cache.write.stage_w - cache.sink_tokens) // n
        def lr(slot):
            a = cache.sink_tokens + slot * n
            return a, a + n

        if self.age_indices is None:
            # The selected source rows depend only on the ring slot, so cache
            # one static index vector per slot. Ordering matches the reduced
            # cache layout: sink keyframes, older keyframe, strided older
            # padding, then the dense previous chunk.
            self.age_indices = []
            ft = FRAME_TOKENS
            for cpos in range(slots):
                opos = (cpos - 2) % slots
                ppos = (cpos - 1) % slots
                xoa, xob = lr(opos)
                xpa, xpb = lr(ppos)
                parts = []
                for f in (0, 2, 4):
                    parts.append(torch.arange(f * ft, (f + 1) * ft,
                                              dtype=torch.int32))
                parts.append(torch.arange(xoa + 3 * ft, xoa + 4 * ft,
                                          dtype=torch.int32))
                need = cache.age_layout.history_tokens - 4 * ft
                stride = max(1, (xob - xoa) // max(1, need))
                parts.append(torch.arange(xoa, xob, stride,
                                          dtype=torch.int32)[:need])
                parts.append(torch.arange(xpa, xpb, dtype=torch.int32))
                idx = torch.cat(parts).to(device=src.device, dtype=torch.int32)
                expected = cache.age_layout.history_tokens + n
                if idx.numel() != expected:
                    raise RuntimeError(
                        f"agecache index length {idx.numel()} != {expected}")
                torch._dynamo.mark_static_address(idx)
                self.age_indices.append(idx)
        idx = self.age_indices[cur]
        for layer in range(layers):
            khp, vhp = torch.ops.b16.kv_gather_read_q(
                cache.k8[layer], cache.ks[layer],
                cache.v8[layer], cache.vs[layer], idx)
            fp8gmm.k_quant_write(khp, self.pk8[layer], self.pks[layer], 0)
            fp8gmm.v_tppq_write(vhp, self.pv8[layer], v_amaxes[layer],
                                0, 2.25)
            self._copy_v_scales(layer, v_amaxes[layer])
        self.ready = True
        return True

    def validate(self, cache, check):
        """Check derived prequantized-cache layout invariants."""
        src = cache.k8 if cache.i8 else cache.k
        cap = src.shape[2]
        if self.ready:
            missing = [name for name in ("pk8", "pks", "pv8", "pvs", "pvsc")
                       if getattr(self, name) is None]
            check(not missing, f"preq_ready with missing buffers: {missing}")
        if self.pk8 is not None:
            check(self.layout is not None, "preq buffers exist without a layout")
            if self.layout is not None:
                layers, bsz, _, heads, hd = src.shape
                check((self.layout.layers, self.layout.bsz,
                       self.layout.heads, self.layout.hd) == (layers, bsz, heads, hd),
                      "preq layout dimensions differ from master cache")
                if self.age_indices is None:
                    check(self.layout.cap == cap,
                          "preq token capacity differs from master cache")
                check(self.pk8.shape == self.layout.k_shape,
                      "preq K cache shape does not match its layout")
                check(self.pks is not None and self.pks.shape == self.layout.k_scale_shape,
                      "preq K scale shape does not match packed token blocks")
                check(self.pv8 is not None and self.pv8.shape == self.layout.v_shape,
                      "preq V cache shape does not match its layout")
                check(self.pvs is not None and self.pvs.shape == self.layout.v_scale_shape,
                      "preq V scale shape does not match master cache")
                check(self.pvsc is not None and self.pvsc.shape == self.layout.v_scale_shape,
                      "preq compressed V scale shape does not match master cache")
        if self.age_indices is not None:
            n = cache.write.stage_tokens or cache.write.last_stage_tokens
            if n:
                slots = max(1, cache.local_tokens // n)
                check(len(self.age_indices) == slots,
                      "age-cache index count does not match physical ring slots")
                for pos, idx in enumerate(self.age_indices):
                    check(idx.dim() == 1 and idx.dtype == torch.int32,
                          f"age-cache index {pos} is not an int32 vector")
                    if idx.dim() == 1 and idx.numel():
                        check(int(idx.min()) >= 0 and int(idx.max()) < cap,
                              f"age-cache index {pos} outside master cache")

    def refresh_ring(self, cache):
        """Requantize the just-repaired ring slot once after KV refinement."""
        if not (cache.write.ring and self.ready):
            return
        if cache.age_cache == "timesparse":
            return
        src = cache.k8 if cache.i8 else cache.k
        cap = src.shape[2]
        n = cache.write.last_stage_tokens
        w0 = cache.write.stage_w
        a, end = _ring_quant_range(w0, n, cap)
        layers = src.shape[0]
        z = None
        if cache.i8:
            z = torch.empty((src.shape[1], 1, src.shape[3], src.shape[4]),
                            dtype=torch.bfloat16, device=src.device)
        for layer in range(layers):
            if cache.i8:
                fp8gmm.kv_quant_write_ring_qmaster(
                    cache.k8[layer], cache.ks[layer], z,
                    cache.v8[layer], cache.vs[layer], z,
                    self.pk8[layer], self.pks[layer],
                    self.pv8[layer], self.pvs[layer],
                    a, cap, 0, end, 2.25,
                    fi_layout=self._fi_layout())
            else:
                fp8gmm.k_quant_write(
                    cache.k[layer][:, a:end], self.pk8[layer], self.pks[layer], a)
                fp8gmm.v_tppq_write(
                    cache.v[layer][:, a:end], self.pv8[layer], self.pvs[layer],
                    a, 2.25)


    def payload(self, cache, layer):
        base = (self.pk8[layer], self.pks[layer],
                self.pv8[layer], self.pvsc[layer])
        layout = self._kernel_layout()
        if cache.losa.mode == "0" or not cache.losa.active:
            return CachePreqAttentionInputs(*base, layout=layout)
        # FI-primary LoSA reads the primary cache directly; each denoise step
        # only mirrors the rewritten boundary/current rows into that cache.
        online = cache.losa.mode == "online"
        losa = LoSAAttentionInputs(
            self.pk8[layer], self.pks[layer],
            self.pv8[layer], self.pvsc[layer],
            cache.losa.idx[layer], cache.losa.cnt[layer],
            cache.losa.online.mass[layer] if online else None,
            cache.losa.online.mass_u if online else None,
            cache.losa.online.mass_den if online else None,
            cache.losa.online.mass_flag if online else None)
        return CachePreqAttentionInputs(*base, layout=layout, losa=losa)

    def _attend_age_ring(self, cache, layer, k, v, w0, rope, fuse_rope):
        if not cache.write.skip_master:
            torch.ops.b16.kv_write_q(
                cache.k8[layer], cache.ks[layer],
                cache.v8[layer], cache.vs[layer],
                k, v, w0, 0)
        if rope is not None and fuse_rope:
            torch.ops.b16.sage_quant_write_rope(
                self.pk8[layer], self.pks[layer], self.pv8[layer],
                k, v, rope[0], rope[1], self.pvs[layer],
                cache.age_layout.current_offset)
        else:
            torch.ops.b16.sage_quant_write(
                self.pk8[layer], self.pks[layer], self.pv8[layer],
                k, v, self.pvs[layer], cache.age_layout.current_offset)
        return self.payload(cache, layer)

    def _attend_ring_i8(self, cache, layer, k, v, w0, n, a, cap, end,
                        rope, fuse_rope):
        if cache.write.skip_master:
            if fuse_rope:
                torch.ops.b16.sage_ring_quant_write_qmaster_rope(
                    cache.k8[layer], cache.ks[layer],
                    cache.v8[layer], cache.vs[layer],
                    self.pk8[layer], self.pks[layer],
                    self.pv8[layer], k, v, rope[0], rope[1],
                    self.pvs[layer], a, w0, n, end, self._fi_layout())
            else:
                torch.ops.b16.sage_ring_quant_write_qmaster(
                    cache.k8[layer], cache.ks[layer],
                    cache.v8[layer], cache.vs[layer],
                    self.pk8[layer], self.pks[layer], self.pv8[layer],
                    k, v, self.pvs[layer], a, w0, n, end, self._fi_layout())
            return
        torch.ops.b16.kv_write_q(
            cache.k8[layer], cache.ks[layer],
            cache.v8[layer], cache.vs[layer],
            k, v, w0, 0)
        torch.ops.b16.sage_ring_quant_write_qmaster(
            cache.k8[layer], cache.ks[layer],
            cache.v8[layer], cache.vs[layer],
            self.pk8[layer], self.pks[layer], self.pv8[layer],
            k, v, self.pvs[layer], a, cap, 0, end, self._fi_layout())

    def _attend_ring(self, cache, layer, k, v, w0, rope, fuse_rope):
        n = k.shape[1]
        cap = (cache.k8 if cache.i8 else cache.k).shape[2]
        a, end = _ring_quant_range(w0, n, cap)
        if cache.i8:
            self._attend_ring_i8(cache, layer, k, v, w0, n, a, cap, end,
                                 rope, fuse_rope)
        elif cache.write.skip_master:
            torch.ops.b16.sage_ring_quant_write(
                cache.k[layer], cache.v[layer],
                self.pk8[layer], self.pks[layer], self.pv8[layer],
                k, v, self.pvs[layer], a, w0, n, end)
        else:
            torch.ops.b16.kv_write(cache.k[layer], cache.v[layer],
                                   k, v, w0, 0)
            kseg = cache.k[layer][:, a:end]
            vseg = cache.v[layer][:, a:end]
            torch.ops.b16.sage_quant_write(
                self.pk8[layer], self.pks[layer], self.pv8[layer],
                kseg, vseg, self.pvs[layer], a)
        return self.payload(cache, layer)

    def _attend_linear(self, cache, layer, k, v, w0):
        torch.ops.b16.kv_write(cache.k[layer], cache.v[layer],
                               k, v, w0, 0)
        a = self.a
        if a < w0:
            kseg = torch.cat([cache.k[layer][:, a:w0], k], dim=1)
            vseg = torch.cat([cache.v[layer][:, a:w0], v], dim=1)
        else:
            kseg, vseg = k, v
        torch.ops.b16.sage_quant_write(
            self.pk8[layer], self.pks[layer], self.pv8[layer],
            kseg, vseg, self.pvs[layer], a)
        return CachePreqAttentionInputs(
            self.pk8[layer], self.pks[layer], self.pv8[layer],
            self.pvsc[layer], layout=self._kernel_layout())

    def attend(self, cache, layer, k, v, rope=None):
        """Write current bf16 K/V and return assembled quantized attention KV.

        ``k`` is normally post-RoPE. In the compact ring+preq fast path the
        caller may instead pass canonical pre-RoPE K plus ``rope=(cos, sin)``;
        rotation then happens inside the Sage quantization kernel and no
        post-RoPE bf16 copy is materialized. Returns ``None`` when the
        persistent quantized cache is not valid for this chunk."""
        if not self.ready:
            return None
        w0 = cache.write.stage_w
        fuse_rope = (rope is not None and cache.write.ring and cache.i8
                     and cache.write.skip_master
                     and flags.bool_("B16_ROPE_QMASTER"))
        if rope is not None and not fuse_rope:
            from .rope import _apply_rope
            k = _apply_rope(k, rope)
        if cache.write.ring and cache.age_cache == "timesparse" and cache.i8:
            return self._attend_age_ring(
                cache, layer, k, v, w0, rope, fuse_rope)
        if cache.write.ring:
            return self._attend_ring(
                cache, layer, k, v, w0, rope, fuse_rope)
        return self._attend_linear(cache, layer, k, v, w0)


def _ring_quant_range(w0, n, cap):
    """64-token-aligned quantization span covering a ring write."""
    return (w0 // 64) * 64, min(cap, ((w0 + n + 63) // 64) * 64)
