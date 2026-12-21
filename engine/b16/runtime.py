# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared runtime assembly operations for benchmark and interactive entry points.

These helpers intentionally do not reorder model loading or calibration. The
interactive server and benchmark harness keep their caller-specific calibration
inputs and memory-ordering decisions, while quantization/compile spelling,
Dynamo setup, auxiliary compilation, and compile-warmup sizing stay in one
place.
"""


from contextlib import ExitStack, contextmanager


@contextmanager
def quant_gemm_calibration(dit):
    """Enable quantized-GEMM scale capture even if calibration fails."""
    from .fp8 import set_quant_gemm_calibrate
    set_quant_gemm_calibrate(dit, True)
    try:
        yield
    finally:
        set_quant_gemm_calibrate(dit, False)


@contextmanager
def sage_vscale_calibration(dit):
    """Enable SageAttention V-scale capture even if calibration fails."""
    from .fp8 import set_sage_vscale_calibrate
    set_sage_vscale_calibrate(dit, True)
    try:
        yield
    finally:
        set_sage_vscale_calibrate(dit, False)


@contextmanager
def static_scale_calibration(dit, *, quant_gemm=False, sage_vscale=False):
    """Enable the requested eager static-scale measurement phases."""
    with ExitStack() as stack:
        if quant_gemm:
            stack.enter_context(quant_gemm_calibration(dit))
        if sage_vscale:
            stack.enter_context(sage_vscale_calibration(dit))
        yield


def needs_sage_vscale_calibration(attn_backend):
    """Whether this entry point must measure scales for the Sage preq cache."""
    from . import flags
    return (flags.bool_("B16_SAGE_PREQ")
            and flags.bool_("B16_SAGE_DIRECT")
            and attn_backend not in ("sdpa", "tri8"))


def validate_sage_vscale_calibration(dit):
    """Fail fast when the eager pass did not observe every Sage V scale."""
    missing = [i for i, block in enumerate(dit.blocks)
               if block.self_attn.sage_vscale.value is None]
    if missing:
        raise RuntimeError(
            "Sage preq calibration did not produce V scales for blocks "
            f"{missing}; the calibration pass did not execute Sage "
            "self-attention. Build the pinned SageAttention or use an "
            "explicitly non-preq attention configuration")


def torch_compile_mode(mode):
    """Torch compile spelling: registry ``1`` means torch's default mode."""
    return {"1": None}.get(mode, mode)


def configure_compile(compile_mode, compile_aux):
    """Configure Dynamo once when either primary or auxiliary compile is on."""
    if compile_mode != "0" or compile_aux != "0":
        from .dynamo_config import configure_dynamo_cache_limit
        configure_dynamo_cache_limit()


def quantize_dit_if_enabled(dit, scope):
    """Apply the configured quantized GEMM implementation in-place."""
    if scope != "0":
        from .fp8 import quantize_dit
        quantize_dit(dit, scope=scope)
    return dit


def compile_dit_if_enabled(dit, compile_mode):
    """Compile the DiT module when enabled, otherwise return it unchanged."""
    if compile_mode == "0":
        return dit
    import torch
    return torch.compile(dit, mode=torch_compile_mode(compile_mode))


def compile_auxiliary_if_enabled(refiner_net, decoder, compile_aux):
    """Compile refiner/decoder auxiliaries and return the effective decoder."""
    if compile_aux == "0":
        return decoder
    import torch
    mode = torch_compile_mode(compile_aux)
    refiner_net.compute_phi = torch.compile(refiner_net.compute_phi, mode=mode)
    refiner_net.repair_group = torch.compile(refiner_net.repair_group, mode=mode)
    if decoder is not None:
        decoder = torch.compile(decoder, mode=mode)
    return decoder


def compile_warmup_chunks(cache_frames, chunk, sink_frames, *, losa_mode,
                          losa_start, override=None):
    """Warm every compiled ring shape plus first sparse ring-slot reuse."""
    chunks = cache_frames // chunk + 2
    if losa_mode != "0":
        slots = max(1, (cache_frames - sink_frames) // chunk)
        chunks = max(chunks, losa_start + slots + 1)
    return chunks if override is None else override
