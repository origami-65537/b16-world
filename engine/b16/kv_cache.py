# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Rolling KV storage and quantized attention-cache staging.

This module owns the physical cache layout/state. Attention kernels and the
DiT model live in ``dit.py``.
"""
from __future__ import annotations

import torch

from . import flags
from .age_cache import AgeCacheLayout
from .kv_preq import PreqCacheState
from .kv_preq import _ring_quant_range as _ring_quant_range
from .kv_write import CacheWriteState
from .kv_write import slide as _slide
from .losa_state import LoSAState


class KVCache:
    """Rolling KV storage: ``[layers, B, cache_frames * frame_tokens, heads, hd]``.

    Holds ``sink_frames`` leading tokens plus the most recent frames of the
    local window; ``update`` appends one chunk and returns the K/V the new
    tokens may attend to.
    """

    def __init__(self, num_layers, batch, cache_frames, frame_tokens, num_heads,
                 head_dim, dtype=torch.bfloat16, device=None, sink_frames=0,
                 quant_i8=False):
        shape = (num_layers, batch, cache_frames * frame_tokens, num_heads, head_dim)
        self.i8 = bool(quant_i8)
        self.k = self.v = None
        if self.i8:
            # VRAM-compact storage: int8 values + per-token-head fp32 scales
            # (about half the bf16 footprint); attend dequantizes to bf16.
            self.k8 = torch.zeros(shape, dtype=torch.int8, device=device)
            self.v8 = torch.zeros_like(self.k8)
            self.ks = torch.zeros(
                (num_layers, batch, cache_frames * frame_tokens, num_heads),
                dtype=torch.float32, device=device)
            self.vs = torch.zeros_like(self.ks)
            if device is not None and self.k8.is_cuda:
                for t in (self.k8, self.v8, self.ks, self.vs):
                    torch._dynamo.mark_static_address(t)
        else:
            self.k = torch.zeros(shape, dtype=dtype, device=device)
            self.v = torch.zeros_like(self.k)
            if device is not None and torch.is_tensor(self.k) and self.k.is_cuda:
                # the cache is mutated in place between compiled/captured calls;
                # without a static address cudagraph trees copies it as a regular
                # input and replays read a stale snapshot (observed as NaN).
                torch._dynamo.mark_static_address(self.k)
                torch._dynamo.mark_static_address(self.v)
        self.cache_frames = cache_frames
        self.frame_tokens = frame_tokens
        self.sink_tokens = sink_frames * frame_tokens
        self.local_tokens = (cache_frames - sink_frames) * frame_tokens
        self.written = 0  # frames currently stored
        self.write = CacheWriteState(self.sink_tokens)
        self.preq = PreqCacheState()
        self.age_cache = flags.enum("B16_AGE_CACHE")
        self.age_layout = (AgeCacheLayout.timesparse(frame_tokens)
                           if self.age_cache == "timesparse" else None)
        self.losa = LoSAState()
        if self.losa.mode != "0" and self.age_cache != "0":
            raise RuntimeError("B16_LOSA currently requires B16_AGE_CACHE=0")

    def reset(self):
        """Reset logical per-session state while keeping storage addresses stable.

        CUDA graphs capture the cache tensors by address. Interactive servers
        therefore reuse the same cache object across worlds and reset only the
        rolling/prequantized/LoSA state; the backing tensors and layout-derived
        index vectors deliberately stay allocated.
        """
        self.written = 0
        self.write.reset()
        self.preq.reset()
        self.losa.reset()

    def select_losa_mask(self, physical_slot):
        """Copy the mask for this physical ring slot into the static inputs."""
        self.losa.select(physical_slot)

    def arm_losa_mass(self, chunk_index, physical_slot):
        """Runtime-enable mass capture for the first denoise step if due."""
        self.losa.arm(chunk_index, physical_slot, self.preq.ready)

    def finish_losa_mass(self):
        """Build and install the mask measured by the first denoise step."""
        self.losa.finish()

    def prepare_sage(self, v_amaxes):
        """Build the derived Sage cache for this chunk when inputs are valid."""
        prepared = self.preq.prepare(self, v_amaxes)
        if prepared:
            self.losa.setup(self)
        return prepared

    def refresh_sage_ring(self):
        """Requantize the just-repaired ring slot once after KV refinement."""
        self.preq.refresh_ring(self)

    def storage_buffers(self):
        return ((self.k8, self.v8, self.ks, self.vs) if self.i8
                else (self.k, self.v))

    def write_repair(self, t0, k_rot, v_r, rope=None):
        """Commit refiner-repaired K/V ``[G,S,heads,hd]`` for the contiguous
        layer range ``t0..t0+G`` into the chunk's tail slots."""
        s = k_rot.shape[1]
        g = k_rot.shape[0]
        end = self.written * self.frame_tokens
        start = self.write.stage_w if self.write.stage_w is not None else end - s
        if self.i8:
            if rope is not None:
                torch.ops.b16.repair_write_q(
                    self.k8[t0:t0 + g], self.ks[t0:t0 + g],
                    self.v8[t0:t0 + g], self.vs[t0:t0 + g],
                    k_rot, v_r, rope[0], rope[1], start)
            else:
                torch.ops.b16.kv_write_q(
                    self.k8[t0:t0 + g], self.ks[t0:t0 + g],
                    self.v8[t0:t0 + g], self.vs[t0:t0 + g],
                    k_rot.unsqueeze(1), v_r.unsqueeze(1), start, 0)
        else:
            self.k[t0:t0 + g, :, start:start + s] = k_rot.unsqueeze(
                1).to(self.k.dtype)
            self.v[t0:t0 + g, :, start:start + s] = v_r.unsqueeze(
                1).to(self.v.dtype)

    def configure_chunk(self, n, *, losa_active=False, skip_master_allowed=False):
        """Begin one chunk's cache transaction and pick its staging slot.

        The pipeline owns the per-chunk policy decision, but the cache owns the
        transaction state. In particular, a new chunk must not begin while the
        previous staged chunk is still uncommitted.
        """
        if self.write.stage_tokens:
            raise RuntimeError("previous staged cache chunk was not committed")
        self.losa.active = bool(losa_active)
        self.write.skip_master = bool(skip_master_allowed)
        self.stage(n)

    def set_master_write_skip(self, skip):
        """Set whether the current denoise step may skip noisy master writes."""
        self.write.skip_master = bool(skip)

    def require_master_writes(self):
        """Require cache master writes for a clean/refinement pass."""
        self.write.skip_master = False

    @property
    def staged(self):
        """Whether this cache can stage whole chunks in place."""
        return self.write.staged

    def physical_ring_slot(self, n):
        """Physical ring slot selected by the current chunk transaction."""
        if self.write.stage_w is None:
            raise RuntimeError("cache chunk has not been staged")
        if not self.write.ring:
            raise RuntimeError("cache is not in rolling-ring mode")
        return (self.write.stage_w - self.sink_tokens) // max(1, n)

    def stage(self, n):
        """Pick the staging slot for the next ``n`` tokens, sliding the
        window first if it is already full. Eager-only: call once per chunk
        BEFORE the first DiT call — every DiT call of the chunk writes its
        K/V into the same slot (later calls overwrite), and ``commit``
        publishes the last write. Falls back to collect/append (``_staged``
        False) when the ring cannot hold a whole chunk — the attend-side
        cat is unavoidable there anyway."""
        self.write.begin(self, n)

    def attend_slot(self, layer):
        """Per-layer handle whose ``attend(k, v)`` writes this chunk's K/V
        into the staged slot and returns the full attendable prefix —
        no per-call ``cat`` of the whole cache."""
        return _Slot(self, layer)

    def attention_view(self, layer):
        """Cache operand for one attention layer in the current transaction.

        Staged chunks use the in-place slot handle; legacy collect/append
        chunks use the immutable written-prefix slice. Callers should not
        branch on the write transaction representation themselves.
        """
        return self.attend_slot(layer) if self.write.staged else self.slice(layer)

    def commit(self):
        """Publish the staged writes as committed frames."""
        self.write.commit(self)

    def validate_state(self):
        """Raise ``RuntimeError`` if core cache position/layout invariants break.

        This is intentionally a debug/test helper rather than part of the hot
        path. It makes the implicit ring/preq state machine checkable without
        paying validation cost in demo.
        """
        src = self.k8 if self.i8 else self.k
        cap = src.shape[2]
        errors = []

        def check(cond, msg):
            if not cond:
                errors.append(msg)

        check(0 <= self.written <= self.cache_frames,
              f"written={self.written} outside [0,{self.cache_frames}]")
        check(cap == self.sink_tokens + self.local_tokens,
              "buffer token capacity does not match sink+local sizes")
        self.write.validate(self, check)
        self.preq.validate(self, check)
        self.losa.validate(self, check)
        if errors:
            raise RuntimeError(
                "KVCache state invariant violation: " + "; ".join(errors))

    @property
    def tokens(self):
        return self.written * self.frame_tokens

    def slice(self, layer):
        """Written K/V prefix ``[B, written*ft, heads, hd]`` for prepending."""
        w = self.written * self.frame_tokens
        return self.k[layer][:, :w], self.v[layer][:, :w]

    def append_chunk(self, kvs):
        """Append one chunk's per-layer ``(k, v)`` ``[B, chunk*ft, heads, hd]``
        tensors, keeping the leading sink tokens plus the most recent
        ``local_tokens``. Eviction slides the whole buffer in one batched
        copy, then the new K/V land in the free slot with a direct copy —
        no per-layer cat of the retained window."""
        ft = self.frame_tokens
        n = kvs[0][0].shape[1]  # chunk tokens
        cap = self.sink_tokens + self.local_tokens
        w = self.written * ft
        if w + n > cap:
            # evict: keep the sink plus the last ``local_tokens`` frames of
            # [window | new] — ``r`` window frames then ``keep_new`` new ones
            keep_new = min(self.local_tokens, n)
            r = self.local_tokens - keep_new
            if r > 0:
                _slide(self.k, self.sink_tokens, w - r, r)
                _slide(self.v, self.sink_tokens, w - r, r)
            w = self.sink_tokens + r
            tail = n - keep_new  # drop the oldest new frames that no longer fit
        else:
            keep_new, tail = n, 0
        assert self.k is not None, "append_chunk is bf16-ring only"
        for i, (k, v) in enumerate(kvs):
            kk, vv = k[:, tail:], v[:, tail:]
            self.k[i][:, w:w + kk.shape[1]] = kk
            self.v[i][:, w:w + kk.shape[1]] = vv
            self.written = (w + kk.shape[1]) // ft



@torch.library.custom_op("b16::kv_write", mutates_args=("kbuf", "vbuf"))
def _kv_write(kbuf: torch.Tensor, vbuf: torch.Tensor,
              k: torch.Tensor, v: torch.Tensor, w0: int, src: int) -> None:
    """``kbuf[:, w0:w0+k] = k[:, src:]`` (same for ``vbuf``) — opaque to
    dynamo/inductor so the write replays inside CUDA graphs without the
    functionalization clone a bare ``copy_`` would force."""
    kbuf[:, w0:w0 + k.shape[1] - src].copy_(k[:, src:])
    vbuf[:, w0:w0 + v.shape[1] - src].copy_(v[:, src:])


@_kv_write.register_fake
def _kv_write_fake(kbuf, vbuf, k, v, w0, src):
    return None


class _Slot:
    """Bound ``KVCache.attend_slot(layer)`` — see ``KVCache.attend_slot``."""

    __slots__ = ("cache", "layer")

    def __init__(self, cache, layer):
        self.cache = cache
        self.layer = layer

    @property
    def preq_ready(self):
        """Whether this layer can use the persistent prequantized cache now."""
        return self.cache.preq.ready

    def attend(self, k, v):
        c = self.cache
        w0 = c.write.stage_w
        n = k.shape[1]
        cap = (c.k8 if c.i8 else c.k).shape[2]
        keep = min(n, cap - w0)
        if c.write.ring:
            if c.i8:
                torch.ops.b16.kv_write_q(
                    c.k8[self.layer], c.ks[self.layer],
                    c.v8[self.layer], c.vs[self.layer],
                    k, v, w0, 0)
                kd, vd = torch.ops.b16.kv_read_q(
                    c.k8[self.layer], c.ks[self.layer],
                    c.v8[self.layer], c.vs[self.layer], cap)
                return kd, vd
            torch.ops.b16.kv_write(c.k[self.layer], c.v[self.layer],
                                   k, v, w0, 0)
            return c.k[self.layer][:, :cap], c.v[self.layer][:, :cap]
        if c.i8:
            if keep:
                torch.ops.b16.kv_write_q(
                    c.k8[self.layer], c.ks[self.layer],
                    c.v8[self.layer], c.vs[self.layer],
                    k, v, w0, n - keep)
            kd, vd = torch.ops.b16.kv_read_q(
                c.k8[self.layer], c.ks[self.layer],
                c.v8[self.layer], c.vs[self.layer], w0 + keep)
            if keep < n:  # unstored head of the chunk still attends
                kd = torch.cat([kd, k[:, :n - keep]], dim=1)
                vd = torch.cat([vd, v[:, :n - keep]], dim=1)
            return kd, vd
        if keep:
            # only the newest ``keep`` tokens of this chunk fit the window —
            # the rest still attend but are never stored (same as append_chunk)
            torch.ops.b16.kv_write(c.k[self.layer], c.v[self.layer],
                                   k, v, w0, n - keep)
        if keep == n:
            return c.k[self.layer][:, :w0 + n], c.v[self.layer][:, :w0 + n]
        return (torch.cat([c.k[self.layer][:, :w0], k[:, :n - keep],
                           c.k[self.layer][:, w0:w0 + keep]], dim=1),
                torch.cat([c.v[self.layer][:, :w0], v[:, :n - keep],
                           c.v[self.layer][:, w0:w0 + keep]], dim=1))

    def attend_preq(self, k, v, rope=None):
        """Write current K/V and return assembled quantized attention KV."""
        return self.cache.preq.attend(
            self.cache, self.layer, k, v, rope=rope)
