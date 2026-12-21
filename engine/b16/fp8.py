# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Quantized DiT GEMMs configured by ``B16_QUANT_GEMM``.

Despite the historical module/class names, the preferred implementation is
Triton int8 GEMM when available. The fp8 E4M3 ``torch._scaled_mm`` path is
the fallback when Triton int8 is unavailable or ``B16_TRITON_MM=0``.
Activations are quantized at call time (or replay calibrated static scales);
weights are quantized once at swap time. No bf16 weight shadow is kept —
memory drops too.

Scope values (mirroring the upstream ``LB_FP8`` knob):
    "ffn"       -> ffn.0 / ffn.2 only
    "attention" -> fused self-attn qkv + self-attn.o + cross-attn q/o
    "1"/"all"   -> both
"""
from __future__ import annotations

import warnings

import torch
from torch import nn

from . import flags

__all__ = ["FP8Linear", "quantize_dit", "rowwise_supported"]


def _quantize(value: torch.Tensor, rowwise: bool):
    value = value.float()
    maximum = (value.abs().amax(dim=-1, keepdim=True)
               if rowwise else value.abs().amax())
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = maximum.clamp_min(1e-12) / limit
    encoded = (value / scale).clamp(-limit, limit).to(torch.float8_e4m3fn)
    return encoded, scale


@torch.no_grad()
def rowwise_supported(device) -> bool:
    if torch.device(device).type != "cuda":
        raise RuntimeError("FP8 requires CUDA torch._scaled_mm support")
    value = torch.zeros(16, 16, device=device, dtype=torch.float8_e4m3fn)
    scale = torch.ones(16, 1, device=device, dtype=torch.float32)
    bias = torch.zeros(16, device=device, dtype=torch.bfloat16)
    try:
        torch._scaled_mm(value, value.t(), scale_a=scale, scale_b=scale.t(),
                         bias=bias, out_dtype=torch.bfloat16)
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, NotImplementedError) as error:
        scalar = torch.ones((), device=device, dtype=torch.float32)
        torch._scaled_mm(value, value.t(), scale_a=scalar, scale_b=scalar,
                         bias=bias, out_dtype=torch.bfloat16)
        warnings.warn(
            f"B16_QUANT_GEMM: rowwise _scaled_mm unavailable; tensorwise scales "
            f"({error})", stacklevel=2)
        return False


try:
    from .triton_mm import available as _triton_mm_available
    from .triton_mm import int8_mm as _int8_mm
    from .triton_mm import int8_mm_gelu_quant as _int8_mm_gelu_quant
except Exception:  # Triton is optional; fp8 remains the fallback.
    _triton_mm_available = None
    _int8_mm = None
    _int8_mm_gelu_quant = None


def _triton_mm_enabled():
    """Resolve the optional Triton backend when quantization is built.

    Keep the flag read lazy: importing this module for the model definition
    must not freeze process configuration or select numerics by itself.
    """
    if not flags.bool_("B16_TRITON_MM"):
        return False
    return (_int8_mm is not None
            and _triton_mm_available is not None
            and _triton_mm_available())


def fused_ffn_int8(ffn, value):
    """FFN with the up-GEMM tanh-GELU written directly as the down-GEMM's
    statically quantized int8 input. Returns ``None`` when the two linears do
    not have calibrated static int8 scales."""
    if not _triton_mm_enabled():
        return None
    up, down = ffn[0], ffn[2]
    if getattr(up, "calibrate", False) or getattr(down, "calibrate", False):
        return None
    if not (getattr(up, "int8", False) and getattr(down, "int8", False)
            and up.act_scale is not None and down.act_scale is not None):
        return None
    shape = value.shape[:-1]
    with torch.autocast("cuda", enabled=False):
        flat = value.reshape(-1, value.shape[-1]).to(torch.bfloat16)
        encoded = (flat.float() / up.act_scale).round().clamp(
            -127, 127).to(torch.int8)
        hidden = _int8_mm_gelu_quant(
            encoded, up.weight, up.act_scale, up.weight_scale, up.bias,
            down.act_scale)
        out = _int8_mm(hidden, down.weight, down.act_scale,
                       down.weight_scale, down.bias)
    return out.view(*shape, down.weight.shape[0])


def _quantize_i8(value: torch.Tensor, rowwise: bool):
    """int8 symmetric quantization (round-to-nearest, amax -> 127)."""
    value = value.float()
    maximum = (value.abs().amax(dim=-1, keepdim=True)
               if rowwise else value.abs().amax())
    scale = maximum.clamp_min(1e-12) / 127.0
    encoded = (value / scale).round().clamp(-127, 127).to(torch.int8)
    return encoded, scale


class FP8Linear(nn.Module):
    """Drop-in quantized ``nn.Linear`` kept under the historical FP8 name.

    The module uses dynamic/calibrated int8 GEMM when Triton is available and
    otherwise falls back to dynamic/calibrated E4M3 fp8 ``_scaled_mm``.

    Calibration records activation scales in ``act_scale`` (same granularity
    as ``rowwise``): subsequent forwards skip the amax scan entirely
    (elementwise div+clamp+cast only). ``calibrate=True`` is meant only for
    eager warmup passes before compile.
    """

    def __init__(self, weight, bias, *, rowwise):
        super().__init__()
        self.rowwise = rowwise
        self.calibrate = False
        self.int8 = _triton_mm_enabled()
        with torch.no_grad():
            if self.int8:
                encoded, scale = _quantize_i8(weight, rowwise)
            else:
                encoded, scale = _quantize(weight, rowwise)
        self.register_buffer("weight", encoded)
        self.register_buffer("weight_scale", scale)
        self.act_scale = None
        self.register_buffer(
            "bias", None if bias is None else bias.detach().to(torch.bfloat16))

    def forward(self, value):
        shape = value.shape[:-1]
        if value.numel() == 0:
            return value.new_empty((*shape, self.weight.shape[0]),
                                   dtype=torch.bfloat16)
        with torch.autocast("cuda", enabled=False):
            flat = value.reshape(-1, value.shape[-1]).to(torch.bfloat16)
            limit = (127.0 if self.int8
                     else torch.finfo(torch.float8_e4m3fn).max)
            if self.calibrate:
                # accumulate a running max over warmup calls, with headroom
                maximum = (flat.float().abs().amax(dim=-1, keepdim=True)
                           if self.rowwise else flat.float().abs().amax())
                scale = maximum.clamp_min(1e-12) / limit
                scale = scale * 1.2
                if self.act_scale is not None:
                    scale = torch.maximum(self.act_scale, scale)
                self.act_scale = scale.clone()
            if self.act_scale is not None:
                scale = self.act_scale
            if self.int8:
                if self.act_scale is not None:
                    encoded = (flat.float() / scale).round().clamp(
                        -127, 127).to(torch.int8)
                else:
                    encoded, scale = _quantize_i8(flat, self.rowwise)
                out = _int8_mm(encoded, self.weight, scale,
                               self.weight_scale, self.bias)
                return out.view(*shape, self.weight.shape[0])
            if self.calibrate or self.act_scale is not None:
                encoded = (flat.float() / scale).clamp(-limit, limit).to(
                    torch.float8_e4m3fn)
            else:
                encoded, scale = _quantize(flat, self.rowwise)
            out = torch._scaled_mm(
                encoded, self.weight.t(), scale_a=scale,
                scale_b=(self.weight_scale.t() if self.rowwise
                         else self.weight_scale),
                bias=self.bias, out_dtype=torch.bfloat16)
        return out.reshape(*shape, self.weight.shape[0])


def _replace_linear(owner, name, rowwise):
    linear = getattr(owner, name)
    setattr(owner, name,
            FP8Linear(linear.weight, linear.bias, rowwise=rowwise))


def _install_attention_quantization(block, rowwise):
    attn = block.self_attn
    fused_w = torch.cat([attn.q.weight, attn.k.weight, attn.v.weight])
    fused_b = torch.cat([attn.q.bias, attn.k.bias, attn.v.bias])
    attn.install_fused_qkv(FP8Linear(fused_w, fused_b, rowwise=rowwise))
    for owner, name in ((attn, "o"), (block.cross_attn, "q"),
                        (block.cross_attn, "o")):
        _replace_linear(owner, name, rowwise)


def _install_ffn_quantization(block, rowwise):
    for name in ("0", "2"):
        _replace_linear(block.ffn, name, rowwise)


def _install_camera_quantization(block, rowwise):
    # Camera-conditioning injectors are ~4 dxd GEMMs per block that otherwise
    # stay in bf16; scale+shift share one input so they fuse into one GEMM.
    for name in ("cam_injector_layer1", "cam_injector_layer2"):
        _replace_linear(block, name, rowwise)
    fused_w = torch.cat([block.cam_scale_layer.weight,
                         block.cam_shift_layer.weight])
    fused_b = torch.cat([block.cam_scale_layer.bias,
                         block.cam_shift_layer.bias])
    block.install_fused_cam_ss(FP8Linear(fused_w, fused_b, rowwise=rowwise))


@torch.no_grad()
def quantize_dit(model, *, scope="1"):
    """Swap DiT block Linears for FP8Linear in place. Returns the model."""
    if scope not in ("1", "all", "ffn", "attention"):
        raise ValueError("scope must be 0, 1/all, ffn, or attention")
    rowwise = rowwise_supported(model.patch_embedding.weight.device)
    for block in model.blocks:
        if scope != "ffn":
            _install_attention_quantization(block, rowwise)
        if scope != "attention":
            _install_ffn_quantization(block, rowwise)
        if scope in ("1", "all"):
            _install_camera_quantization(block, rowwise)
    try:
        from . import fp8gmm
        if fp8gmm._HAS_TRITON:
            model.cam_group = _stack_cam_weights(model)
    except Exception:
        model.cam_group = None
    return model


@torch.no_grad()
def _stack_cam_weights(model):
    """Stack per-block camera-injector fp8 weights into grouped [G,N,K]
    tensors (per-tensor scales) for a single grouped-GEMM camera pass."""
    def decode(mod):
        w = mod.weight.float() * mod.weight_scale.reshape(-1, 1)
        return w.to(torch.bfloat16)

    def stack(attr):
        ws, ss, bs = [], [], []
        for blk in model.blocks:
            mod = getattr(blk, attr)
            w8, sc = (_quantize_i8(decode(mod), False) if i8
                      else _quantize(decode(mod), False))
            ws.append(w8)
            ss.append(sc)
            bs.append(mod.bias)
        return (torch.stack(ws), torch.stack(ss).reshape(-1).float(),
                torch.stack(bs).to(torch.bfloat16))

    from .camera_film import GroupedCameraFiLM

    i8 = _triton_mm_enabled()
    w1, s1, b1 = stack("cam_injector_layer1")
    w2, s2, b2 = stack("cam_injector_layer2")
    wss, sss, bss = stack("fused_cam_ss")
    return GroupedCameraFiLM(w1, s1, b1, w2, s2, b2, wss, sss, bss, i8)


def set_quant_gemm_calibrate(model, on):
    """Toggle activation-scale capture on every FP8Linear (eager warmup only)."""
    for m in model.modules():
        if isinstance(m, FP8Linear):
            m.calibrate = on
            if on:
                m.act_scale = None


def set_sage_vscale_calibrate(model, on):
    """Toggle SageAttention per-layer V-amax capture (eager warmup only)."""
    for m in model.modules():
        if hasattr(m, "sage_vscale"):
            if on:
                m.sage_vscale.start()
            else:
                # fp8 attention has only three mantissa bits; unlike the int8
                # Linear path, a 20% pad costs visible quantization resolution.
                m.sage_vscale.finish(headroom=1.05)
