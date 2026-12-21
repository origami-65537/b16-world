# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Write-side rolling-cache transaction state."""

from . import flags


def slide(t, dst, src, n):
    """In-place overlapping slice move used by linear cache eviction."""
    gap = src - dst
    if n <= 0 or gap == 0:
        return
    if gap > 0:
        pos = 0
        while pos < n:
            m = min(gap, n - pos)
            t[:, :, dst + pos:dst + pos + m] = t[:, :, src + pos:src + pos + m]
            pos += m
    else:
        pos = n
        while pos > 0:
            m = min(-gap, pos)
            t[:, :, dst + pos - m:dst + pos] = \
                t[:, :, src + pos - m:src + pos]
            pos -= m


def _require(cond, msg):
    if not cond:
        raise RuntimeError("KVCache write transaction invariant violation: " + msg)


class CacheWriteState:
    """Ring/staging position and master-write policy for one chunk transaction."""

    def __init__(self, sink_tokens):
        self.sink_tokens = sink_tokens
        self.reset()

    def reset(self):
        self.stage_w = None
        self.stage_tokens = 0
        self.last_stage_tokens = 0
        self.staged = False
        self.ring = False
        self.ring_pos = self.sink_tokens
        self.skip_master = False

    def begin(self, cache, n):
        """Pick the staging slot for the next ``n`` tokens.

        Every DiT call of the chunk writes into the same slot and ``commit``
        publishes the last write. If the ring cannot hold a whole chunk, the
        caller falls back to collect/append because the attend-side cat is
        unavoidable there anyway.
        """
        self.staged = cache.local_tokens >= n
        self.stage_tokens = 0
        if not self.staged:
            return
        ft = cache.frame_tokens
        cap = cache.sink_tokens + cache.local_tokens
        w = cache.written * ft
        if w + n > cap:
            ring_ok = (flags.bool_("B16_RING_CACHE")
                       and cache.local_tokens % n == 0)
            if ring_ok and w >= cap:
                # Non-causal attention is permutation-invariant, so once the
                # linear fill/slide phase has filled every slot there is no
                # need to preserve chronological physical order. Rewrite the
                # oldest local slot in place instead of sliding the window.
                _require(cache.sink_tokens <= self.ring_pos < cap,
                         f"ring_pos={self.ring_pos} outside local ring")
                _require((self.ring_pos - cache.sink_tokens) % n == 0,
                         "ring_pos is not chunk-slot aligned")
                self.ring = True
                w = self.ring_pos
            else:
                keep_new = min(cache.local_tokens, n)
                r = cache.local_tokens - keep_new
                if r > 0:
                    for t in cache.storage_buffers():
                        slide(t, cache.sink_tokens, w - r, r)
                w = cache.sink_tokens + r
        self.stage_w = w
        self.stage_tokens = n
        self.last_stage_tokens = n

    def commit(self, cache):
        """Publish the staged writes as committed frames."""
        if not self.stage_tokens:
            return
        keep = min(self.stage_tokens,
                   (cache.k8 if cache.i8 else cache.k).shape[2]
                   - self.stage_w)
        if self.ring:
            cap = cache.sink_tokens + cache.local_tokens
            _require(self.stage_w == self.ring_pos,
                     "ring stage_w diverged from ring_pos before commit")
            _require(cache.sink_tokens <= self.stage_w < cap,
                     f"ring stage_w={self.stage_w} outside local ring")
            _require((self.stage_w - cache.sink_tokens) % self.stage_tokens == 0,
                     "ring stage_w is not chunk-slot aligned")
            cache.written = cache.cache_frames
            pos = self.stage_w + keep
            self.ring_pos = (cache.sink_tokens if pos >= cap else pos)
        else:
            cache.written = (self.stage_w + keep) // cache.frame_tokens
        self.stage_tokens = 0

    def validate(self, cache, check):
        """Check ring/staging position invariants owned by this object."""
        cap = cache.sink_tokens + cache.local_tokens
        if self.ring:
            check(cache.written >= cache.cache_frames,
                  "ring mode enabled before the linear cache filled")
            check(cache.sink_tokens <= self.ring_pos < cap,
                  f"ring_pos={self.ring_pos} outside local ring")
            check((self.ring_pos - cache.sink_tokens) % cache.frame_tokens == 0,
                  "ring_pos is not frame aligned")
            if self.last_stage_tokens:
                check((self.ring_pos - cache.sink_tokens) % self.last_stage_tokens == 0,
                      "ring_pos is not chunk-slot aligned")
        if self.stage_tokens:
            check(self.stage_w is not None, "staged without stage_w")
            if self.stage_w is not None:
                check(0 <= self.stage_w < cap,
                      f"stage_w={self.stage_w} outside cache")
                check(self.stage_w + self.stage_tokens <= cap,
                      "staged chunk overruns cache capacity")
                if self.ring:
                    check(self.stage_w == self.ring_pos,
                          "ring stage_w diverged from ring_pos")
                    check(self.stage_w >= cache.sink_tokens,
                          "ring stage_w inside sink region")
                    check((self.stage_w - cache.sink_tokens)
                          % self.stage_tokens == 0,
                          "ring stage_w is not chunk-slot aligned")
