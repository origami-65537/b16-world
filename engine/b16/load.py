# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Assemble a ``Pipeline`` from checkpoint directories.

Layout (as shipped in the LingBot-World release):

    <dit_dir>/                 transformers dir of the -causal-fast checkpoint
        model.safetensors.index.json, model-*.safetensors
    <aux_dir>/
        kv_refiner.safetensors, pixel_decoder.safetensors
"""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from .dit import CausalVideoDiT, DiTConfig
from .pipeline import Pipeline
from .pixel_decoder import PixelDecoder, StreamingDecoder
from .refiner import KVRefinementNetwork, KVRefiner
from .weights import load_weights

__all__ = ["load_dit", "load_refiner", "load_decoder", "build_pipeline"]


def load_dit(dit_dir, *, device="cuda", dtype=None, attn_backend="auto",
             cross_attn_backend=None):
    dit = CausalVideoDiT(DiTConfig(attn_backend=attn_backend,
                                  cross_attn_backend=(cross_attn_backend
                                                      or attn_backend)))
    if dtype is not None:
        dit = dit.to(dtype)
    load_weights(dit, dit_dir, dtype=dtype, device=device)
    return dit.to(device).eval()


def _load_st(model, path, *, device, dtype=None):
    if dtype is not None:
        model = model.to(dtype)
    sd = load_file(str(path), device=str(device))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise ValueError(f"{path}: unexpected keys {unexpected[:5]}")
    return model, missing


def load_refiner(path, *, device="cuda", dtype=None):
    net = KVRefinementNetwork()
    net, missing = _load_st(net, path, device=device, dtype=dtype)
    return net.to(device).eval(), missing


def load_decoder(path, *, device="cuda", dtype=None):
    dec = PixelDecoder()
    dec, missing = _load_st(dec, path, device=device, dtype=dtype)
    return dec.to(device).eval(), missing


def build_pipeline(dit_dir, aux_dir, *, steps=4, shift=5.0, device="cuda",
                   chunk=None, cache_frames=None, dtype=torch.bfloat16,
                   attn_backend="auto"):
    """``Pipeline`` with DiT + KVRefiner + StreamingDecoder attached.

    ``timestep`` for the refiner embedding uses the last schedule sigma
    (t = 0 clean refiner convention is inside the runtime, matching the
    reference pipeline's ``refiner(x0, y, rope, read_frames)`` call)."""
    from .schedule import step_schedule

    aux_dir = Path(aux_dir)
    dit = load_dit(dit_dir, device=device, dtype=dtype,
                 attn_backend=attn_backend)
    net, _ = load_refiner(aux_dir / "kv_refiner.safetensors",
                          device=device, dtype=dtype)
    dec, _ = load_decoder(aux_dir / "pixel_decoder.safetensors",
                          device=device, dtype=dtype)
    kwargs = {}
    if chunk is not None:
        kwargs["chunk"] = chunk
    if cache_frames is not None:
        kwargs["cache_frames"] = cache_frames
    pipe = Pipeline(dit, steps=steps, shift=shift, **kwargs)
    decoder = StreamingDecoder(dec, chunk=pipe.chunk)
    timesteps, sigmas = step_schedule(steps, shift=shift)
    pipe.decoder = decoder
    pipe.refiner = _LazyRefiner(net, dit.patch_embedding, pipe)
    return pipe


class _LazyRefiner:
    """Binds ``KVRefiner`` to the pipeline's KVCache once ``start`` creates it."""

    def __init__(self, net, patch_embedding, pipe, repair_group=5):
        self.net, self.patch, self.pipe = net, patch_embedding, pipe
        self.timestep = float(pipe.timesteps[-1])
        self.repair_group = repair_group
        self._refiner = None

    def prime(self):
        """Build the KVRefiner eagerly — call right after ``pipe.start`` so
        its fp8 weights are allocated before CUDA-graph pools reserve most
        of the device (reduce-overhead compile)."""
        if self._refiner is None or self._refiner.kv is not self.pipe.cache:
            self._refiner = KVRefiner(self.net, self.patch, self.pipe.cache,
                                      self.timestep, frames=self.pipe.chunk,
                                      repair_group=self.repair_group)

    def __call__(self, x0, y, keys, values, freqs):
        if self.pipe.cache is None:
            raise RuntimeError("pipeline not started")
        self.prime()
        return self._refiner(x0, y, keys, values, freqs)
