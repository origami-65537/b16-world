# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""End-to-end b16 pipeline: conditioning -> chunked denoise -> KV refine -> decode.

Each ``step`` generates one chunk of four latent frames (16 RGB frames) with
the fixed few-step flow schedule against a rolling KV cache (sink frames plus
the recent window). The first chunk's cache is written by a clean ``t = 0``
re-evaluation; later chunks are repaired by the KV refiner. The pixel decoder
turns the DiT's final-step pre-head hidden states into RGB directly — no VAE
decode — and its first three output frames precede the first image (dropped
on chunk zero).
"""
from __future__ import annotations

import gc
from dataclasses import dataclass

import torch

from . import dit as _dit
from . import flags
from .capture import DiTCapture
from .config import CACHE_FRAMES, CHUNK, LATENT_H, LATENT_W, MAX_LATENTS, SINK_FRAMES
from .kv_cache import KVCache
from .rope import rope_cs, rope_table
from .schedule import step_schedule

__all__ = ["Pipeline", "SINK_FRAMES", "CACHE_FRAMES", "MAX_LATENTS"]

def _ring_skip_master_for_step(skip_allowed, will_refine, last):
    """Master-write lifetime rule for one denoise step.

    Refined and clean-pass chunks can skip every noisy master write because a
    later repair or clean re-evaluation overwrites the slot. Skipped-refiner
    chunks may skip only non-final writes; the final noisy write is
    authoritative for later chunks.
    """
    return bool(skip_allowed and (will_refine or not last))


@dataclass(frozen=True)
class ChunkPlan:
    """Per-chunk cache/refiner decisions fixed before denoising starts."""

    index: int
    ntok: int
    will_refine: bool
    skip_master_allowed: bool
    clean_pass: bool
    losa_active: bool
    preq_enabled: bool

    def ring_skip_master(self, last):
        return _ring_skip_master_for_step(
            self.skip_master_allowed, self.will_refine or self.clean_pass,
            last)


class Pipeline:
    """Single-stream generator; one active session at a time."""

    def __init__(self, dit, *, refiner=None, decoder=None, steps=4, shift=5.0,
                 chunk=CHUNK, sink_frames=SINK_FRAMES, cache_frames=CACHE_FRAMES,
                 step_indices=None):
        cfg = dit.cfg
        self.dit, self.refiner, self.decoder = dit, refiner, decoder
        self.attn_backend = dit.cfg.attn_backend
        self.chunk, self.sink_frames = chunk, sink_frames
        self.cache_frames = cache_frames
        self.head_dim = cfg.dim // cfg.num_heads
        timesteps, sigmas = step_schedule(steps, shift=shift,
                                          indices=step_indices)
        self.timesteps = timesteps
        # sigma of each step plus the final 0 (x0 at the end of the schedule)
        self.sigmas = [float(s) for s in sigmas] + [0.0]
        self.layers = cfg.num_layers
        if flags.bool_("B16_RING_CACHE"):
            local_frames = cache_frames - sink_frames
            if local_frames < chunk or local_frames % chunk:
                raise ValueError(
                    "B16_RING_CACHE requires the rolling local window to "
                    "contain whole chunks: "
                    f"cache_frames={cache_frames}, "
                    f"sink_frames={sink_frames}, chunk={chunk}")
        self.device = dit.patch_embedding.weight.device
        self.context = self.condition = self.noise = None
        self.generator = None
        self.cache = None
        self.chunk_index = 0
        self.total_chunks = 0
        self.latents = 0
        # test hook: emulate fp8 KV storage by round-tripping written
        # tokens through e4m3 (per-channel amax over the token axis)
        self._kv_fp8emu = flags.bool_("B16_KV_FP8EMU")

    # ----------------------------------------------------------------- session
    @property
    def num_chunks(self):
        return self.latents // self.chunk

    def _choose_kv_i8(self, cfg):
        """Choose compact KV storage without encoding policy in ``start``."""
        # int8+scale ring storage halves KV VRAM (cf18 saves ~2.3 GiB).
        # Ring+preq supports it without changing the quantized attention
        # inputs, so make that mode compact by default; non-ring fallback
        # keeps the older small-card heuristic. B16_KV_I8=0 opts out.
        kv_i8_env = flags.enum("B16_KV_I8")
        ring_gb = (self.layers * self.cache_frames * self.frame_tokens()
                   * cfg.num_heads * self.head_dim * 2 * 2 / 1e9)
        if kv_i8_env == "auto":
            vram_gb = (self.device.type == "cuda"
                       and torch.cuda.get_device_properties(self.device)
                       .total_memory / 2**30 or 1e9)
            local_tokens = ((self.cache_frames - self.sink_frames)
                            * self.frame_tokens())
            ring_preq = (flags.bool_("B16_RING_CACHE")
                         and flags.bool_("B16_SAGE_PREQ")
                         and self.attn_backend not in ("sdpa", "tri8")
                         and local_tokens % (self.chunk * self.frame_tokens()) == 0)
            kv_i8 = ring_preq or (vram_gb < 14 and ring_gb > 4.5)
        else:
            kv_i8 = kv_i8_env != "0"
        return (_dit._HAS_TRITON and self.device.type == "cuda"
                and self.cache_frames - self.sink_frames >= self.chunk
                and kv_i8)

    def _ensure_cache(self, cfg, kv_i8):
        ft = self.frame_tokens()
        if (self.cache is not None
                and self.cache.cache_frames == self.cache_frames
                and self.cache.frame_tokens == ft
                and self.cache.sink_tokens == self.sink_frames * ft
                and self.cache.i8 == kv_i8):
            # CUDA graphs capture cache storage by address. Reuse the backing
            # tensors across interactive sessions; only the logical cache
            # position/prequantized state is per-world.
            self.cache.reset()
            return
        self.cache = KVCache(self.layers, 1, self.cache_frames,
                             ft, cfg.num_heads, self.head_dim,
                             dtype=torch.bfloat16, device=self.device,
                             sink_frames=self.sink_frames, quant_i8=kv_i8)

    def _reset_streams(self):
        # The decoder only needs capture's features/embedding, so it runs
        # on a side stream while the refiner repairs the cache on this one.
        self._decode_stream = (torch.cuda.Stream(device=self.device)
                               if self.device.type == "cuda" else None)
        self._cam_stream = (torch.cuda.Stream(device=self.device)
                            if self.device.type == "cuda" else None)

    @torch.inference_mode()
    def start(self, condition, context, *, seed=0, latents=None,
              noise_mode="clip"):
        """``condition``: ``[20, latents, 58, 104]`` image condition;
        ``context``: ``[512, 4096]`` prompt embedding. ``noise_mode``:
        ``"clip"`` pre-draws the horizon's noise once, ``"chunk"`` per step."""
        condition = condition.to(self.device)
        self.latents = condition.shape[1] if latents is None else latents
        if self.latents % self.chunk or not self.chunk <= self.latents <= MAX_LATENTS:
            raise ValueError(f"latents must be a multiple of {self.chunk} in "
                             f"[{self.chunk}, {MAX_LATENTS}]")
        if noise_mode not in ("clip", "chunk"):
            raise ValueError(f"unknown noise mode {noise_mode!r}")
        cfg = self.dit.cfg
        self.condition = condition
        self.context = context.to(self.device)
        self._cross_kv = None
        kv_i8 = self._choose_kv_i8(cfg)
        self._ensure_cache(cfg, kv_i8)
        self._reset_streams()
        self._prefetch = None
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.noise_mode = noise_mode
        self.noise = (torch.randn((16, self.latents, LATENT_H, LATENT_W),
                                  device=self.device, generator=self.generator)
                      if noise_mode == "clip" else None)
        # one rope table for the whole horizon — per-chunk freqs are the
        # slice at absolute frame offsets (identical to start_frame=chunk*i).
        # Kept on CPU and uploaded per chunk: the fp32 pair is ~100+ MB,
        # too much to park on the card at cf18.
        self._freqs = rope_cs(rope_table(self.head_dim, self.latents,
                                         LATENT_H // 2, LATENT_W // 2,
                                         device=self.device))
        if self.device.type == "cuda":
            self._freqs = (self._freqs[0].cpu(), self._freqs[1].cpu())
        if self.decoder is not None:
            self.decoder.reset()
        self.chunk_index = 0

    def frame_tokens(self):
        return (LATENT_H // 2) * (LATENT_W // 2)

    def _noise(self, i):
        if self.noise is not None:
            return self.noise[:, self.chunk * i:self.chunk * (i + 1)]
        return torch.randn((16, self.chunk, LATENT_H, LATENT_W),
                           device=self.device, generator=self.generator)

    def _cam_mods_for(self, rays):
        """Camera features + every block's FiLM (scale|shift) for one chunk.
        Chunk-constant, so it is hoisted out of the per-step DiT calls."""
        return self.dit.prepare_camera(
            rays, (self.chunk, LATENT_H // 2, LATENT_W // 2))

    def _chunk_plan(self, i, ntok):
        ref_every = flags.int_("B16_REFINER_EVERY")
        clean_pass = i == 0
        backend = self.attn_backend
        return ChunkPlan(
            index=i,
            ntok=ntok,
            will_refine=(self.refiner is not None and not clean_pass
                         and (ref_every <= 1 or i % ref_every == 0)),
            skip_master_allowed=self.refiner is not None,
            clean_pass=clean_pass,
            losa_active=(self.cache.losa.mode != "0"
                         and i >= flags.int_("B16_LOSA_START")),
            preq_enabled=(flags.bool_("B16_SAGE_PREQ")
                          and flags.bool_("B16_SAGE_DIRECT")
                          and backend not in ("sdpa", "tri8")))

    # -------------------------------------------------------------------- step
    def _prepare_cache_for_chunk(self, i, ntok, plan):
        self.cache.configure_chunk(
            ntok, losa_active=plan.losa_active,
            skip_master_allowed=plan.skip_master_allowed)
        if not plan.preq_enabled:
            return
        preq_ready = self.cache.prepare_sage(
            [blk.self_attn.sage_vscale.value for blk in self.dit.blocks])
        if preq_ready and self.cache.losa.active:
            # Sparse masks and online mass capture are meaningful only when
            # the persistent prequantized cache is valid for this chunk.
            slot = self.cache.physical_ring_slot(ntok)
            self.cache.select_losa_mask(slot)
            self.cache.arm_losa_mass(i, slot)

    def _denoise_chunk(self, i, x, y, rays, freqs, cam, cam_mods,
                       plan, staged):
        ts, sigmas = self.timesteps, self.sigmas
        collect, capture = None, None
        for step, t in enumerate(ts):
            last = step == len(ts) - 1
            # Refined chunks never need noisy master writes: the refiner
            # overwrites the slot. Skipped chunks need only the final noisy
            # write for the next chunk; earlier per-step writes are dead.
            self.cache.set_master_write_skip(plan.ring_skip_master(last))
            collect = None if staged else []      # attend() writes cache slots
            capture = DiTCapture() if last else None
            latents = torch.cat([x, y], 0).unsqueeze(0)
            torch.compiler.cudagraph_mark_step_begin()
            if self._cross_kv is None:
                # the text context is fixed for the session — project it once
                self._cross_kv = self.dit.precompute_cross_kv(
                    self.context.unsqueeze(0))
            pred = self.dit(latents, self.context.unsqueeze(0),
                            torch.full((1,), t, device=self.device),
                            camera=rays, kv=self.cache,
                            q_freqs=freqs, kv_freqs=freqs,
                            capture=capture, new_kv=collect,
                            cross_kv=self._cross_kv, cam=cam,
                            cam_mod=cam_mods)
            if flags.bool_("B16_DEBUG_NAN"):
                print(f"    fwd i={i} step={step} pred nan={pred.isnan().any().item()} "
                      f"x nan={x.isnan().any().item()}", flush=True)
            x0 = (x.double() - sigmas[step] * pred[0].double()).float()
            if not last:
                noise = torch.randn(x0.shape, device=self.device,
                                    generator=self.generator)
                s = sigmas[step + 1]
                x = (1.0 - s) * x0 + s * noise
            if step == 0:
                self.cache.finish_losa_mass()
        if capture is not None:
            # with reduce-overhead CUDA graphs the next DiT call overwrites the
            # graph output buffers these point into — copy before the chunk-0
            # clean pass runs (features/embedding are consumed by the decoder
            # after that call; keys/values are consumed by the refiner before
            # any further DiT call, so they don't need copies).
            capture.clone_replay_outputs()
        return x0, collect, capture

    def _start_overlap_decode(self, capture, enabled):
        if not enabled:
            return False, None, None
        # the decoder only needs capture's features/embedding; run it on a
        # side stream while the refiner repairs the cache on this stream.
        ready = torch.cuda.Event()
        ready.record()
        self._decode_stream.wait_event(ready)
        with torch.cuda.stream(self._decode_stream):
            pixels = self.decoder(capture.features, capture.embedding)
        done = torch.cuda.Event()
        done.record(self._decode_stream)
        return True, pixels, done

    def _commit_cache(self, x0, y, rays, freqs, cam, cam_mods,
                      plan, staged, collect, capture):
        if plan.clean_pass:
            # clean t=0 pass writes the first chunk's cache (no refiner).
            # Denoise-step master writes may be skipped because this pass
            # overwrites the slot, but the clean pass itself must write it.
            self.cache.require_master_writes()
            torch.compiler.cudagraph_mark_step_begin()
            clean_collect = [] if not staged else None
            self.dit(torch.cat([x0, y], 0).unsqueeze(0), self.context.unsqueeze(0),
                     torch.zeros(1, device=self.device), camera=rays,
                     kv=self.cache, q_freqs=freqs, kv_freqs=freqs,
                     new_kv=clean_collect,
                     cross_kv=self._cross_kv, cam=cam, cam_mod=cam_mods)
            if staged:
                self.cache.commit()
            else:
                self.cache.append_chunk(clean_collect)
        else:
            if staged:
                self.cache.commit()
            else:
                self.cache.append_chunk(collect)
            if plan.will_refine:
                self.refiner(x0, y, capture.keys, capture.values,
                             freqs)
                self.cache.refresh_sage_ring()

    def _prefetch_camera(self, next_rays, pre_tail):
        self._cam_stream.wait_event(pre_tail)
        with torch.cuda.stream(self._cam_stream):
            c2, m2 = self._cam_mods_for(next_rays)
            ev = torch.cuda.Event()
            ev.record(self._cam_stream)
        self._prefetch = (c2, m2, ev)

    def _finish_chunk(self):
        if self._kv_fp8emu and self.cache.k is not None:
            w = self.cache.tokens
            for t in (self.cache.k, self.cache.v):
                s = (t[:, :, :w].abs().amax(dim=2, keepdim=True)
                     .clamp_min_(1e-6) / 448.0)
                for layer in range(t.shape[0]):  # per-layer: no big temps
                    r = t[layer, :, :w]
                    r.copy_((r / s[layer]).to(torch.float8_e4m3fn)
                            .to(r.dtype) * s[layer])
        self.chunk_index += 1
        self.total_chunks += 1
        # the compile phase leaves ~3 GiB of cyclic garbage alive during
        # the first chunks, which rides on top of each chunk's transient
        # and pushes the peak to ~11.4 GiB. One gc pass per early chunk
        # (cost: ~0.9 s total, once) keeps the peak near the ~8.7 GiB
        # steady state so 12 GB cards (e.g. RTX 5070) fit.
        if self.total_chunks <= 6:
            gc.collect()
            torch.cuda.empty_cache()
        elif self.device.type == "cuda":
            # Long interactive sessions otherwise accumulate fragmented cached
            # blocks forever (observed: reserved grows toward 15 GiB while
            # allocated stays near 11 GiB). Trim only once the cache is far
            # above live tensors; the usual steady path has no extra cost.
            trim_gb = flags.float_("B16_VRAM_TRIM_GB")
            if (trim_gb > 0 and torch.cuda.memory_reserved(self.device)
                    - torch.cuda.memory_allocated(self.device)
                    > trim_gb * 2**30):
                torch.cuda.empty_cache()

    def _chunk_inputs(self, i, rays):
        """Resolve noise, rope, condition, and camera inputs for one chunk."""
        y = self.condition[:, self.chunk * i:self.chunk * (i + 1)]
        ft = self.frame_tokens()
        a, b = self.chunk * i * ft, (self.chunk * i + self.chunk) * ft
        freqs = (self._freqs[0][a:b].to(self.device, non_blocking=True),
                 self._freqs[1][a:b].to(self.device, non_blocking=True))
        x = self._noise(i)
        # Early compile/capture cycles leave fragmented cached blocks; release
        # them before the large per-chunk camera-FiLM allocation. Limiting this
        # to warmup avoids a steady-state allocator tax.
        if self.total_chunks <= 6 and self.device.type == "cuda":
            torch.cuda.empty_cache()
        # Camera features + FiLM are per-chunk, not per-step — prefetched by
        # the previous step when available, else computed once eagerly.
        if self._prefetch is not None:
            cam, cam_mods, ev = self._prefetch
            self._prefetch = None
            torch.cuda.current_stream().wait_event(ev)
        else:
            cam, cam_mods = self._cam_mods_for(rays)
        return y, freqs, x, cam, cam_mods

    def _start_chunk_overlap(self, capture, i):
        enabled = (self._decode_stream is not None and self.decoder is not None
                   and self.refiner is not None and i > 0)
        return self._start_overlap_decode(capture, enabled)

    def _prefetch_tail_event(self, next_rays, plan):
        """Event marking the end of DiT work for cross-chunk camera prefetch."""
        if (next_rays is None or self._cam_stream is None
                or plan.clean_pass):
            return None
        event = torch.cuda.Event()
        event.record()
        return event

    def _schedule_camera_prefetch(self, next_rays, pre_tail):
        if pre_tail is None:
            return
        if self.total_chunks <= 6 and self.device.type == "cuda":
            # The next prefetch allocates the large FiLM tensor before the
            # tail-end gc below; release fragmented warmup blocks here too.
            gc.collect()
            torch.cuda.empty_cache()
        self._prefetch_camera(next_rays, pre_tail)

    def _decode_chunk_output(self, x0, capture, overlap, pixels, done):
        if self.decoder is None:
            return x0
        if overlap:
            torch.cuda.current_stream().wait_event(done)
            return pixels
        return self.decoder(capture.features, capture.embedding)

    @torch.inference_mode()
    def step(self, rays, next_rays=None):
        """``rays``: ``[1, 384, chunk, 58, 104]`` Pluecker conditioning.
        ``next_rays``: conditioning for the following chunk — when given, its
        camera FiLM params are prefetched on a side stream under this chunk's
        refiner/decoder tail. Returns ``[1, 4*chunk, 3, H, W]`` pixels."""
        i = self.chunk_index
        if self.condition is None or i >= self.num_chunks:
            raise RuntimeError("no session or horizon reached; call start()")
        y, freqs, x, cam, cam_mods = self._chunk_inputs(i, rays)
        ntok = self.frame_tokens() * self.chunk
        plan = self._chunk_plan(i, ntok)
        self._prepare_cache_for_chunk(i, ntok, plan)
        staged = self.cache.staged
        x0, collect, capture = self._denoise_chunk(
            i, x, y, rays, freqs, cam, cam_mods, plan, staged)
        overlap, pixels, done = self._start_chunk_overlap(capture, i)
        # Mark the end of this chunk's DiT work so the next chunk's camera
        # FiLM prefetch overlaps the refiner/decoder tail on a side stream.
        pre_tail = self._prefetch_tail_event(next_rays, plan)
        self._commit_cache(x0, y, rays, freqs, cam, cam_mods,
                           plan, staged, collect, capture)
        if pre_tail is not None:
            cam_mods = cam = None       # free this chunk's FiLM first
        self._schedule_camera_prefetch(next_rays, pre_tail)
        self._finish_chunk()
        return self._decode_chunk_output(x0, capture, overlap, pixels, done)
