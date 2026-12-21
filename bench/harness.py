# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared pipeline construction for benchmark harnesses.

The benchmark entry points intentionally remain scripts, but they should not
each carry a slightly different copy of model loading, fp8 calibration,
compilation, and refiner/decoder assembly. ``HarnessConfig.from_env`` is the
single place that understands the common harness environment.
"""
from __future__ import annotations

import gc
import io
import lzma
import os
import sys
from dataclasses import dataclass
from pathlib import Path

_BENCH = str(Path(__file__).resolve().parent)
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from bench_env import env_int  # noqa: E402
from bench_paths import DEFAULT_AUX, DEFAULT_DIT, input_path  # noqa: E402

_ENGINE = str(Path(__file__).resolve().parents[1] / "engine")
if _ENGINE not in sys.path:
    sys.path.insert(0, _ENGINE)

from b16 import flags  # noqa: E402

_GRAPH_COMPILE_MODES = ("reduce-overhead", "max-autotune")
_DEFAULT_REFINER_GROUP = 5


def _env_step_indices():
    raw = os.environ.get("B16_STEP_IDX")
    if raw is None or raw == "":
        return None
    try:
        values = tuple(int(x.strip()) for x in raw.split(","))
    except ValueError as exc:
        raise ValueError(
            f"invalid B16_STEP_IDX={raw!r}: expected comma-separated integers") from exc
    if any(x < 0 for x in values):
        raise ValueError(f"invalid B16_STEP_IDX={raw!r}: expected non-negative integers")
    return values


@dataclass(frozen=True)
class HarnessConfig:
    dit_dir: str
    aux_dir: str
    io: str
    device: str
    chunks: int
    warmup: int
    compile_mode: str
    compile_aux: str
    attn: str
    cross_attn: str | None
    quant_gemm: str
    quant_gemm_static: bool
    steps: int
    cache: int
    refiner_group: int
    step_indices: tuple[int, ...] | None

    @classmethod
    def eager(cls, *, dit_dir, aux_dir, device, chunks):
        """Unoptimized bf16 parity baseline, independent of benchmark env flags."""
        return cls(
            dit_dir=dit_dir, aux_dir=aux_dir, io="", device=device,
            chunks=chunks, warmup=0, compile_mode="0", compile_aux="0",
            attn="auto", cross_attn=None, quant_gemm="0", quant_gemm_static=False,
            steps=flags.FLAGS["B16_STEPS"].default,
            cache=flags.FLAGS["B16_CACHE"].default,
            refiner_group=_DEFAULT_REFINER_GROUP, step_indices=None)

    @classmethod
    def from_env(cls, *, chunks_default=10, warmup_default=2):
        compile_mode = flags.enum("B16_COMPILE")
        if flags.value_source("B16_ATTN") == "registry-default":
            # SageAttention historically falls out of CUDA graphs on some
            # kernels. Keep the benchmark-safe default unless the caller or a
            # validated profile made an explicit backend choice.
            attn = "tri8" if compile_mode in _GRAPH_COMPILE_MODES else "auto"
        else:
            attn = flags.enum("B16_ATTN")
        cross_attn = os.environ.get("B16_CROSS_ATTN") or None
        if cross_attn is not None and cross_attn not in flags.choices("B16_ATTN"):
            raise ValueError(
                f"invalid B16_CROSS_ATTN={cross_attn!r}: expected one of "
                f"{list(flags.choices('B16_ATTN'))}")
        return cls(
            dit_dir=flags.str_("B16_DIT_DIR") or DEFAULT_DIT,
            aux_dir=flags.str_("B16_AUX_DIR") or DEFAULT_AUX,
            io=input_path(),
            device=flags.str_("B16_DEVICE"),
            chunks=env_int("B16_CHUNKS", chunks_default, minimum=1),
            warmup=env_int("B16_WARMUP", warmup_default, minimum=0),
            compile_mode=compile_mode,
            compile_aux=flags.enum("B16_COMPILE_AUX"),
            attn=attn,
            cross_attn=cross_attn,
            quant_gemm=flags.enum("B16_QUANT_GEMM"),
            quant_gemm_static=flags.bool_("B16_QUANT_GEMM_STATIC"),
            steps=flags.int_("B16_STEPS"),
            cache=flags.int_("B16_CACHE"),
            refiner_group=env_int(
                "B16_REFINER_GROUP", _DEFAULT_REFINER_GROUP, minimum=1),
            step_indices=_env_step_indices(),
        )


def validate_flags_for_config(cfg):
    """Validate engine compatibility against the harness's effective config."""
    return flags.validate_effective({
        "B16_DEVICE": cfg.device,
        "B16_ATTN": cfg.attn,
        "B16_CACHE": cfg.cache,
        "B16_STEPS": cfg.steps,
        "B16_COMPILE": cfg.compile_mode,
        "B16_COMPILE_AUX": cfg.compile_aux,
        "B16_QUANT_GEMM": cfg.quant_gemm,
    })


def torch_compile_mode(mode):
    """Torch compile spelling retained as the harness-facing helper."""
    from b16.runtime import torch_compile_mode as _torch_compile_mode
    return _torch_compile_mode(mode)


def select_device(device):
    """Make an explicitly indexed CUDA device current for benchmark timing/VRAM."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is not None:
        torch.cuda.set_device(dev.index)
    return dev


def _load_torch_file(path):
    import torch

    if str(path).endswith(".xz"):
        with lzma.open(path, "rb") as f:
            return torch.load(io.BytesIO(f.read()), map_location="cpu",
                              weights_only=False)
    return torch.load(path, map_location="cpu", weights_only=False)


def load_fixture(cfg):
    """Load the common benchmark fixture and move only model inputs to device.

    Current fixtures store compact camera poses/intrinsics and reconstruct the
    large per-chunk ray tensors before timing. Legacy fixtures with materialized
    ``rays`` remain accepted.
    """
    select_device(cfg.device)
    data = _load_torch_file(cfg.io)
    if "rays" in data:
        rays = data["rays"]
    else:
        from b16.conditioning import Trajectory

        trajectory = Trajectory(data["poses"], data["intrinsics"],
                                data.get("frames", len(data["poses"])),
                                device="cpu")
        rays = [trajectory.rays(i) for i in range(trajectory.num_chunks)]
    return data, data["cond"].to(cfg.device), data["ctx"].to(cfg.device), rays


def calibrate_static_scales(dit, cfg, cond, ctx, rays):
    """Run the standard two-chunk eager scale calibration when enabled."""
    from b16.runtime import needs_sage_vscale_calibration

    quant_gemm = cfg.quant_gemm != "0" and cfg.quant_gemm_static
    sage_vscale = needs_sage_vscale_calibration(cfg.attn)
    if not (quant_gemm or sage_vscale):
        return
    import torch
    from b16.pipeline import Pipeline
    from b16.runtime import (
        static_scale_calibration,
        validate_sage_vscale_calibration,
    )

    cal = None
    try:
        with static_scale_calibration(
                dit, quant_gemm=quant_gemm, sage_vscale=sage_vscale):
            cal = Pipeline(dit, steps=cfg.steps, cache_frames=cfg.cache,
                           step_indices=cfg.step_indices)
            cal.start(cond, ctx, seed=0)
            chunks = min(2, len(rays), cal.num_chunks)
            if chunks == 0:
                raise ValueError("scale calibration requires at least one input chunk")
            for i in range(chunks):
                cal.step(rays[i].to(cfg.device))
        if sage_vscale:
            validate_sage_vscale_calibration(dit)
    finally:
        del cal
        gc.collect()
        if torch.device(cfg.device).type == "cuda":
            torch.cuda.empty_cache()


def build_pipeline(cfg, cond, ctx, rays, *, include_decoder=True):
    """Build the canonical benchmark pipeline for ``cfg``.

    The order is deliberate: quantize before calibration, calibrate before
    compilation, compile before CUDA-graph warmup, and attach the same lazy
    refiner/streaming decoder shape used by the demo server. Decoderless
    instrumentation harnesses can pass ``include_decoder=False``.
    """
    import torch
    from b16.load import _LazyRefiner, load_decoder, load_dit, load_refiner
    from b16.pipeline import Pipeline
    from b16.pixel_decoder import StreamingDecoder
    from b16.runtime import (
        compile_auxiliary_if_enabled,
        compile_dit_if_enabled,
        configure_compile,
        quantize_dit_if_enabled,
    )

    # Benchmarks share the engine/server cross-flag constraints, but harness
    # configs can deliberately override a few raw environment values. Validate
    # the effective configuration before checkpoint loading.
    validate_flags_for_config(cfg)
    select_device(cfg.device)
    dit = load_dit(cfg.dit_dir, device=cfg.device, dtype=torch.bfloat16,
                   attn_backend=cfg.attn, cross_attn_backend=cfg.cross_attn)
    raw_dit = dit
    quantize_dit_if_enabled(dit, cfg.quant_gemm)
    calibrate_static_scales(dit, cfg, cond, ctx, rays)
    configure_compile(cfg.compile_mode, cfg.compile_aux)
    dit = compile_dit_if_enabled(dit, cfg.compile_mode)

    net, _ = load_refiner(os.path.join(cfg.aux_dir, "kv_refiner.safetensors"),
                          device=cfg.device, dtype=torch.bfloat16)
    dec = None
    if include_decoder:
        dec, _ = load_decoder(os.path.join(cfg.aux_dir, "pixel_decoder.safetensors"),
                              device=cfg.device, dtype=torch.bfloat16)

    pipe = Pipeline(dit, steps=cfg.steps, cache_frames=cfg.cache,
                    step_indices=cfg.step_indices)
    pipe.refiner = _LazyRefiner(net, raw_dit.patch_embedding, pipe,
                                repair_group=cfg.refiner_group)
    if include_decoder:
        pipe.decoder = StreamingDecoder(dec, chunk=pipe.chunk)
    pipe.decoder = compile_auxiliary_if_enabled(
        net, pipe.decoder if include_decoder else None, cfg.compile_aux)
    return pipe


def start_pipeline(pipe, cond, ctx, *, seed=0):
    """Start a harness pipeline and allocate refiner weights before warmup."""
    pipe.start(cond, ctx, seed=seed)
    pipe.refiner.prime()
    return pipe
