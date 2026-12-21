# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Attention kernel custom ops and backend helpers used by the DiT model."""
from functools import cache

import torch
import torch.nn.functional as F

from . import flags


# ---------------------------------------------------------- attention kernel
@cache
def _sage_kernel():
    """``sageattn`` dispatcher or None.

    Measured on RTX 5060Ti / sm_120, NHD, seq ~48k: the dispatcher
    (fp8-PV path, ~100 ms) beats ``sageattn_qk_int8_pv_fp16_cuda``
    (~190 ms); the sm90 fp8 kernel refuses sm_120.
    """
    try:
        from sageattention import sageattn
    except ImportError:
        return None
    return sageattn


@cache
def _sage_direct():
    """Fused direct path: sage q/k per-warp quant + our fused V
    transpose-pad-permute-quant + the sm89 fp8-PV kernel, skipping the
    dispatcher's intermediate padded-bf16 V buffer."""
    try:
        from sageattention.core import sm89_compile
        from sageattention.quant import per_warp_int8

        from . import fp8gmm
        if not fp8gmm._HAS_TRITON:
            return None
    except (ImportError, AttributeError):
        return None

    def call(q, k, v):
        if flags.bool_("B16_QK_TRITON"):
            q8, qs, k8, ks, va = fp8gmm.qk_quant(
                q, k, None, BLKQ=128, WARPQ=32, BLKK=64)
        else:
            q8, qs, k8, ks = per_warp_int8(
                q, k, None, tensor_layout="NHD",
                BLKQ=128, WARPQ=32, BLKK=64)
            va = None
        v8, vs = fp8gmm.v_tppq(v, va, 2.25)
        o = torch.empty_like(q)
        sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q8, k8, v8, o, qs, ks, vs, 0, 0, 2, q.shape[-1] ** -0.5, 0)
        return o

    return call


@torch.library.custom_op("b16::sage_preq", mutates_args=())
def _sage_preq_call(q: torch.Tensor, k8: torch.Tensor, ks: torch.Tensor,
                    v8: torch.Tensor, vs: torch.Tensor) -> torch.Tensor:
    """sage fp8-PV attention with pre-quantized K/V — only q is quantized
    per call. ``k8``: int8 [B,L,H,D], ``ks``: fp32 [B,H,L/64],
    ``v8``: fp8 [B,D,H,P], ``vs``: fp32 [B,H,D]."""
    from sageattention import _fused
    from sageattention.core import sm89_compile
    B, L, H, D = q.shape
    q8 = torch.empty(q.shape, device=q.device, dtype=torch.int8)
    qs = torch.empty((B, H, (L + 127) // 128 * 4),
                     device=q.device, dtype=torch.float32)
    _fused.quant_per_warp_int8_cuda(q, q8, qs, 128, 32, 0)
    o = torch.empty_like(q)
    sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        q8, k8, v8, o, qs, ks, vs, 0, 0, 2, D ** -0.5, 0)
    return o


@_sage_preq_call.register_fake
def _(q, k8, ks, v8, vs):
    return torch.empty_like(q)


def _prequantize_kv(k: torch.Tensor, v: torch.Tensor, out=None):
    """(k8, ks, v8, vs) for ``b16::sage_preq`` — quantize constant K/V once.

    ``out`` may reuse a previous session's buffers. These tensors are marked
    static for CUDA graphs, so interactive sessions must rewrite them in place
    rather than drop/reallocate their storage.
    """
    from sageattention import _fused

    from . import fp8gmm
    B, L, H, D = k.shape
    if out is not None:
        k8, ks, v8, vs = out
        if (k8.shape != k.shape
                or ks.shape != (B, H, (L + 63) // 64)
                or v8.shape != (B, D, H, (L + 63) // 64 * 64)
                or vs.shape != (B, H, D)):
            out = None
    if out is None:
        k8 = torch.empty(k.shape, device=k.device, dtype=torch.int8)
        ks = torch.empty((B, H, (L + 63) // 64),
                         device=k.device, dtype=torch.float32)
        _fused.quant_per_block_int8_cuda(k, k8, ks, 64, 0)
        v8, vs = fp8gmm.v_tppq(v, None, 2.25)
        return k8, ks, v8, vs
    _fused.quant_per_block_int8_cuda(k, k8, ks, 64, 0)
    va = fp8gmm.v_channel_scale(v, 1.0)
    fp8gmm.v_tppq_write(v, v8, va, 0, 2.25)
    vs.copy_(va / 2.25)
    return k8, ks, v8, vs


@torch.library.custom_op("b16::sage_attention_vscale", mutates_args=())
def _sage_vscale_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      v_amax: torch.Tensor) -> torch.Tensor:
    """Direct sm89 fp8-PV attention with a calibrated static V amax.

    The per-channel V amax scan costs a full extra read of the rolling KV
    every denoise step. ``v_amax`` is collected during the eager calibration
    chunks instead; K/Q remain dynamically block/warp quantized per call."""
    from sageattention.core import sm89_compile

    from . import fp8gmm
    q8, qs, k8, ks, _ = fp8gmm.qk_quant(
        q, k, None, BLKQ=128, WARPQ=32, BLKK=64)
    v8, vs = fp8gmm.v_tppq(v, v_amax, 2.25)
    o = torch.empty_like(q)
    sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        q8, k8, v8, o, qs, ks, vs, 0, 0, 2, q.shape[-1] ** -0.5, 0)
    return o


@_sage_vscale_call.register_fake
def _(q, k, v, v_amax):
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


@torch.library.custom_op("b16::sage_cache_attention", mutates_args=())
def _sage_cache_call(q: torch.Tensor, k8: torch.Tensor, ks: torch.Tensor,
                     v8: torch.Tensor, vs: torch.Tensor) -> torch.Tensor:
    """SageAttention2++ with an already-quantized rolling self-KV cache.

    Only Q is quantized per denoise call here. K/V blocks are rewritten once
    per chunk for the cache prefix plus once per step for the current chunk;
    block boundaries are kept 64-token aligned so the assembled scales and
    V permutation are bit-identical to quantizing the full KV every call.
    """
    from sageattention.core import sm89_compile

    from . import fp8gmm
    kempty = torch.empty(q.shape[0], 0, q.shape[2], q.shape[3],
                         device=q.device, dtype=q.dtype)
    q8, qs, _, _, _ = fp8gmm.qk_quant(
        q, kempty, None, BLKQ=128, WARPQ=32, BLKK=64)
    o = torch.empty_like(q)
    sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        q8, k8, v8, o, qs, ks, vs, 0, 0, 2, q.shape[-1] ** -0.5, 0)
    return o


@_sage_cache_call.register_fake
def _(q, k8, ks, v8, vs):
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


@torch.library.custom_op("b16::sage_cache_attention_rope", mutates_args=())
def _sage_cache_rope_call(q: torch.Tensor, k8: torch.Tensor, ks: torch.Tensor,
                          v8: torch.Tensor, vs: torch.Tensor,
                          cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``sage_cache_attention`` with canonical pre-RoPE q.

    RoPE is fused into Sage's per-warp q quantization so the post-RoPE bf16 q
    intermediate is never materialized.
    """
    from sageattention.core import sm89_compile

    from . import fp8gmm
    q8, qs = fp8gmm.q_quant_rope(q, cos, sin)
    o = torch.empty_like(q)
    sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        q8, k8, v8, o, qs, ks, vs, 0, 0, 2, q.shape[-1] ** -0.5, 0)
    return o


@_sage_cache_rope_call.register_fake
def _(q, k8, ks, v8, vs, cos, sin):
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


@torch.library.custom_op("b16::sage_cache_attention_hnd_rope", mutates_args=())
def _sage_cache_hnd_rope_call(q: torch.Tensor, k8: torch.Tensor,
                              ks: torch.Tensor, v8: torch.Tensor,
                              vs: torch.Tensor, cos: torch.Tensor,
                              sin: torch.Tensor) -> torch.Tensor:
    """Dense Sage attention over FlashInfer-style BHSD K and HDS V."""
    from sageattention.core import sm89_compile

    from . import fp8gmm
    q8, qs = fp8gmm.q_quant_rope_bhsd(q, cos, sin)
    bsz, seqlen, heads, dim = q.shape
    out = torch.empty((bsz, heads, seqlen, dim),
                      device=q.device, dtype=q.dtype)
    sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        q8, k8, v8, out, qs, ks, vs, 1, 0, 2, dim ** -0.5, 0)
    return out.permute(0, 2, 1, 3).contiguous()


@_sage_cache_hnd_rope_call.register_fake
def _(q, k8, ks, v8, vs, cos, sin):
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


@torch.library.custom_op("b16::losa_attention_rope", mutates_args=())
def _losa_attention_rope(q: torch.Tensor, k8: torch.Tensor,
                         ks: torch.Tensor, v8: torch.Tensor,
                         vs: torch.Tensor, idx: torch.Tensor,
                         cnt: torch.Tensor, cos: torch.Tensor,
                         sin: torch.Tensor) -> torch.Tensor:
    """FlashInfer SM120 Sage block-sparse attention, NHD in/out.

    Inputs use prequantized FlashInfer-compatible BHSD K and HDS V cache
    layouts. Q is canonical pre-RoPE NHD and is rotated+quantized in one
    Triton pass. The result is converted back to the engine's NHD layout.
    """
    from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd

    from . import fp8gmm
    q8, qs = fp8gmm.q_quant_rope_bhsd(q, cos, sin)
    bsz, seqlen, heads, dim = q.shape
    out = torch.empty((bsz, heads, seqlen, dim),
                      device=q.device, dtype=torch.bfloat16)
    workspace = torch.empty((1,), device=q.device, dtype=torch.uint8)
    bsa_attn_sm120_blk64_sage_fwd(
        q8, k8, v8, qs, ks, vs, idx, int(idx.shape[-1]),
        q2k_block_nums=cnt, softmax_scale=dim ** -0.5,
        out=out, tma_descriptor_workspace=workspace,
        uniform_block_count=False, contiguous_block_indices=False,
        backend="cake")
    return out.permute(0, 2, 1, 3).contiguous()


@_losa_attention_rope.register_fake
def _losa_attention_rope_fake(q, k8, ks, v8, vs, idx, cnt, cos, sin):
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


@torch.library.custom_op("b16::losa_attention_mass_rope",
                         mutates_args=("mass", "u", "den"))
def _losa_attention_mass_rope(
        q: torch.Tensor, k8: torch.Tensor, ks: torch.Tensor,
        v8: torch.Tensor, vs: torch.Tensor, idx: torch.Tensor,
        cnt: torch.Tensor, mass: torch.Tensor, u: torch.Tensor,
        den: torch.Tensor, flag: torch.Tensor, cos: torch.Tensor,
        sin: torch.Tensor) -> torch.Tensor:
    """LoSA sparse attention plus runtime-gated exact mass measurement."""
    from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd

    from . import fp8gmm, losa_mass
    q8, qs = fp8gmm.q_quant_rope_bhsd(q, cos, sin)
    losa_mass.mass_bhsd(q8, qs, k8, ks, u, den, mass, flag)
    bsz, seqlen, heads, dim = q.shape
    out = torch.empty((bsz, heads, seqlen, dim),
                      device=q.device, dtype=torch.bfloat16)
    workspace = torch.empty((1,), device=q.device, dtype=torch.uint8)
    bsa_attn_sm120_blk64_sage_fwd(
        q8, k8, v8, qs, ks, vs, idx, int(idx.shape[-1]),
        q2k_block_nums=cnt, softmax_scale=dim ** -0.5,
        out=out, tma_descriptor_workspace=workspace,
        uniform_block_count=False, contiguous_block_indices=False,
        backend="cake")
    return out.permute(0, 2, 1, 3).contiguous()


@_losa_attention_mass_rope.register_fake
def _losa_attention_mass_rope_fake(q, k8, ks, v8, vs, idx, cnt, mass, u,
                                   den, flag, cos, sin):
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


@torch.library.custom_op(
    "b16::sage_preq_write",
    mutates_args=("kbuf", "sbuf", "vbuf"))
def _sage_preq_write(kbuf: torch.Tensor, sbuf: torch.Tensor,
                     vbuf: torch.Tensor, k8: torch.Tensor,
                     ks: torch.Tensor, v8: torch.Tensor, off: int) -> None:
    """Write one aligned quantized KV segment into the persistent scratch."""
    kbuf[:, off:off + k8.shape[1]].copy_(k8)
    b0 = off // 64
    sbuf[:, :, b0:b0 + ks.shape[-1]].copy_(ks)
    vbuf[..., off:off + v8.shape[-1]].copy_(v8)


@_sage_preq_write.register_fake
def _(kbuf, sbuf, vbuf, k8, ks, v8, off):
    return None


@torch.library.custom_op(
    "b16::sage_quant_write",
    mutates_args=("kbuf", "sbuf", "vbuf"))
def _sage_quant_write(kbuf: torch.Tensor, sbuf: torch.Tensor,
                      vbuf: torch.Tensor, k: torch.Tensor,
                      v: torch.Tensor, v_amax: torch.Tensor,
                      off: int) -> None:
    """Quantize one aligned KV segment straight into persistent Sage scratch."""
    from . import fp8gmm
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    fp8gmm.k_quant_write(k, kbuf, sbuf, off)
    fp8gmm.v_tppq_write(v, vbuf, v_amax, off, 2.25)


@_sage_quant_write.register_fake
def _(kbuf, sbuf, vbuf, k, v, v_amax, off):
    return None


@torch.library.custom_op(
    "b16::sage_quant_write_rope",
    mutates_args=("kbuf", "sbuf", "vbuf"))
def _sage_quant_write_rope(kbuf: torch.Tensor, sbuf: torch.Tensor,
                           vbuf: torch.Tensor, k: torch.Tensor,
                           v: torch.Tensor, cos: torch.Tensor,
                           sin: torch.Tensor, v_amax: torch.Tensor,
                           off: int) -> None:
    """RoPE+quantize one contiguous current-chunk segment into Sage scratch."""
    from . import fp8gmm
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    fp8gmm.k_quant_write_rope(k, cos, sin, kbuf, sbuf, off)
    fp8gmm.v_tppq_write(v, vbuf, v_amax, off, 2.25)


@_sage_quant_write_rope.register_fake
def _(kbuf, sbuf, vbuf, k, v, cos, sin, v_amax, off):
    return None


@torch.library.custom_op(
    "b16::sage_ring_quant_write",
    mutates_args=("kbuf", "sbuf", "vbuf"))
def _sage_ring_quant_write(mk: torch.Tensor, mv: torch.Tensor,
                           kbuf: torch.Tensor, sbuf: torch.Tensor,
                           vbuf: torch.Tensor, k: torch.Tensor,
                           v: torch.Tensor, v_amax: torch.Tensor,
                           off: int, w0: int, n: int, end: int) -> None:
    """Quantize a ring slot from master neighbors + current K/V directly.

    The bf16 master cache is not written here: in the refiner path those
    noisy intermediate values are overwritten by repaired K/V before any
    consumer can read them, so the per-step master copies are dead stores.
    """
    from . import fp8gmm
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    fp8gmm.kv_quant_write_ring(
        mk, k, mv, v, kbuf, sbuf, vbuf, v_amax, off, w0, n, end, 2.25)


@_sage_ring_quant_write.register_fake
def _(mk, mv, kbuf, sbuf, vbuf, k, v, v_amax, off, w0, n, end):
    return None


@torch.library.custom_op(
    "b16::sage_ring_quant_write_qmaster",
    mutates_args=("kbuf", "sbuf", "vbuf"))
def _sage_ring_quant_write_qmaster(mk8: torch.Tensor, mks: torch.Tensor,
                                   mv8: torch.Tensor, mvs: torch.Tensor,
                                   kbuf: torch.Tensor, sbuf: torch.Tensor,
                                   vbuf: torch.Tensor, k: torch.Tensor,
                                   v: torch.Tensor, v_amax: torch.Tensor,
                                   off: int, w0: int, n: int, end: int,
                                   fi_layout: bool) -> None:
    """Ring quantize with compact int8 master neighbors + current bf16 K/V."""
    from . import fp8gmm
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, k, mv8, mvs, v, kbuf, sbuf, vbuf, v_amax,
        off, w0, n, end, 2.25, fi_layout=fi_layout)


@_sage_ring_quant_write_qmaster.register_fake
def _(mk8, mks, mv8, mvs, kbuf, sbuf, vbuf, k, v, v_amax, off, w0, n, end,
      fi_layout):
    return None


@torch.library.custom_op(
    "b16::sage_ring_quant_write_qmaster_rope",
    mutates_args=("kbuf", "sbuf", "vbuf"))
def _sage_ring_quant_write_qmaster_rope(
        mk8: torch.Tensor, mks: torch.Tensor,
        mv8: torch.Tensor, mvs: torch.Tensor,
        kbuf: torch.Tensor, sbuf: torch.Tensor,
        vbuf: torch.Tensor, k: torch.Tensor,
        v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        v_amax: torch.Tensor,
        off: int, w0: int, n: int, end: int,
        fi_layout: bool) -> None:
    """Ring quantize canonical K with RoPE fused into the Sage K write."""
    from . import fp8gmm
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    fp8gmm.kv_quant_write_ring_qmaster(
        mk8, mks, k, mv8, mvs, v, kbuf, sbuf, vbuf, v_amax,
        off, w0, n, end, 2.25, rope=(cos, sin), fi_layout=fi_layout)


@_sage_ring_quant_write_qmaster_rope.register_fake
def _(mk8, mks, mv8, mvs, kbuf, sbuf, vbuf, k, v, cos, sin, v_amax,
      off, w0, n, end, fi_layout):
    return None


@torch.library.custom_op("b16::tri8_attention", mutates_args=())
def _tri8_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # pure-triton int8-QK block-quantized flash attention - memory-safe under
    # cuda graphs (masked loads/stores only, no unmanaged workspace).
    # v converts to fp16 host-side once per call: in-kernel conversion was
    # measured slower (repeated per query block).
    from .tri8_attn import forward as _tri8_fwd
    from .tri8_quant import per_block_int8
    q8, qs, k8, ks = per_block_int8(q, k, tensor_layout="NHD",
                                    sm_scale=q.shape[-1] ** -0.5)
    out = _tri8_fwd(q8, k8, v.to(torch.float16), qs, ks, tensor_layout="NHD",
                    output_dtype=torch.float16)
    return (out[0] if isinstance(out, tuple) else out).to(q.dtype)


@_tri8_call.register_fake
def _(q, k, v):
    return torch.empty_like(q)


@torch.library.custom_op("b16::sage_attention", mutates_args=())
def _sage_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # ``q``/``k``/``v`` are [B, L, heads, head_dim] (NHD layout). smooth_k is
    # off: it mutates K in place (would corrupt the rolling/text KV) and only
    # helps accuracy "under most circumstances" — gated on quality.
    if flags.bool_("B16_SAGE_DIRECT"):
        direct = _sage_direct()
        if direct is not None:
            return direct(q, k, v)
    return _sage_kernel()(q, k, v, tensor_layout="NHD", is_causal=False,
                          smooth_k=False, sm_scale=q.shape[-1] ** -0.5)


@torch.library.custom_op("b16::sdpa_attention", mutates_args=())
def _sdpa_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               mask: torch.Tensor | None) -> torch.Tensor:
    # wrapped as a custom op so dynamo treats the call as unseeded —
    # raw sdpa is tagged nondeterministic_seeded (dropout), which puts a
    # Generator input on the traced graph and breaks CUDA-graph capture.
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask)
    return out.transpose(1, 2)


@_sdpa_call.register_fake
def _sdpa_fake(q, k, v, mask):
    return torch.empty_like(q)


@_sage_call.register_fake
def _(q, k, v):
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


def _sage_supported(x: torch.Tensor, head_dim: int) -> bool:
    return (_sage_kernel() is not None and x.is_cuda
            and head_dim in (64, 96, 128)
            and torch.cuda.get_device_capability(x.device)[0] >= 8)

