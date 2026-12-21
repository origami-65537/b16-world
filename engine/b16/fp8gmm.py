# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Compatibility facade for fused quantization/GEMM helper kernels.

The implementations are split by responsibility into ``quant_gemm``,
``kv_quant``, ``attn_quant``, and ``norm_ops``. This module preserves the
historical ``b16.fp8gmm`` import surface used by the engine and benchmarks.
"""

from .attn_quant import q_quant_rope, q_quant_rope_bhsd, qk_quant
from .kv_quant import (
    k_quant_write,
    k_quant_write_rope,
    kv_quant_write_ring,
    kv_quant_write_ring_qmaster,
    v_channel_scale,
    v_tppq,
    v_tppq_write,
)
from .norm_ops import add_gscale, add_renorm
from .quant_gemm import (
    act_amax,
    act_scales,
    amax_to_scale,
    empty_amax,
    gmm_bf16,
    gmm_fp8,
    gmm_i8,
    gmm_i8_res,
    ln_adaln,
    quant_i8,
    quant_i8_cat3,
)
from .triton_compat import _HAS_TRITON

__all__ = [
    "_HAS_TRITON",
    "act_amax",
    "act_scales",
    "add_gscale",
    "add_renorm",
    "amax_to_scale",
    "empty_amax",
    "gmm_bf16",
    "gmm_fp8",
    "gmm_i8",
    "gmm_i8_res",
    "k_quant_write",
    "k_quant_write_rope",
    "kv_quant_write_ring",
    "kv_quant_write_ring_qmaster",
    "ln_adaln",
    "q_quant_rope",
    "q_quant_rope_bhsd",
    "qk_quant",
    "quant_i8",
    "quant_i8_cat3",
    "v_channel_scale",
    "v_tppq",
    "v_tppq_write",
]
