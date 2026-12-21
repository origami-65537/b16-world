# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Causal frame-wise video DiT (Wan2.1-I2V-family backbone with a rolling KV
cache and Pluecker camera conditioning).

Clean-room implementation written from public specifications:

* the Wan2.1 architecture (tech report; the Apache-2.0 ``diffusers``
  WanTransformer3DModel was used as the structural reference for the
  backbone: patch embed -> adaLN blocks (self-attn, cross-attn, FFN) ->
  FP32 head, 3-axis complex RoPE),
* the causal/streaming variant semantics of Self Forcing / Causal Forcing
  (per-frame causal attention over a rolling KV cache: a few sink frames
  plus a local window), and
* the conditioning contract of this repo's ``b16.camera`` module (a chunk
  of 4 latent frames per step, camera enters as Pluecker rays).

The original FastFrames reference implementation and
the upstream ``wan.modules.model_fast`` source were NOT consulted; parity of
numerics and weight names is checked by the conditional upstream parity
test in ``tests/test_parity_upstream.py``.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import flags
from .attention_calibration import SageVScaleCalibration
from .attention_ops import (
    _prequantize_kv,
    _sage_cache_call,
    _sage_cache_rope_call,
    _sage_call,
    _sage_direct,
    _sage_preq_call,
    _sage_supported,
    _sage_vscale_call,
    _sdpa_call,
    _tri8_call,
)
from .attention_payloads import (
    PREQ_LAYOUT_FLASHINFER_BHSD,
    CachePreqAttentionInputs,
)
from .attention_policy import select_dense_attention
from .cache_attention import CacheAttentionPlan
from .kv_cache import KVCache as KVCache
from .kv_cache import _ring_quant_range as _ring_quant_range
from .kv_ops import _HAS_TRITON
from .rope import _apply_rope, rope_cs, rope_table
from .rope import rope_real as rope_real

__all__ = ["DiTConfig", "CausalVideoDiT", "KVCache", "rope_table"]

@dataclass
class DiTConfig:
    """Wan2.1-T2V/I2V-1.3B-style backbone sizes.

    ``local_attn_frames``: maximum KV-cache window per stream (sink frames
    are always kept in front); ``in_channels`` = 16 latent + 20 mask/image
    condition; ``camera_channels`` = Pluecker ray channels per latent cell
    (6 * 8 * 8 for the 8x8-pixel blocks of one latent cell).
    """
    dim: int = 1536
    ffn_dim: int = 8960
    num_heads: int = 12
    num_layers: int = 30
    in_channels: int = 36
    out_channels: int = 16
    patch_size: tuple = (1, 2, 2)
    freq_dim: int = 256
    text_dim: int = 4096
    text_len: int = 512
    camera_channels: int = 384
    sink_frames: int = 6
    local_attn_frames: int = 18
    max_latent_frames: int = 1024
    eps: float = 1e-6
    attn_backend: str = "auto"        # "auto" | "sdpa" | "sage" | "tri8"
    cross_attn_backend: str = "auto"  # backend for cross-attention only
    extras: dict = field(default_factory=dict)

    def __post_init__(self):
        valid = set(flags.choices("B16_ATTN"))
        for name in ("attn_backend", "cross_attn_backend"):
            value = getattr(self, name)
            if value not in valid:
                raise ValueError(
                    f"unknown {name}={value!r}; expected one of {sorted(valid)}")


class RMSNorm(nn.Module):
    """RMS norm over the full projection dim (checkpoint weight ``[dim]``)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class Attention(nn.Module):
    """MHSA with optional per-frame causal masking; RoPE applied by caller."""

    def __init__(self, dim, num_heads, eps=1e-6, cross=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps)
        self.norm_k = RMSNorm(dim, eps)
        self.cross = cross
        self.attn_backend = "auto"
        self.fused_qkv = None  # quantized self-attn projection, if installed
        self._preq = None  # (k8, ks, v8, vs) for constant-KV cross attention
        self.sage_vscale = SageVScaleCalibration()

    @property
    def has_preq(self):
        """Whether persistent quantized constant-KV storage exists."""
        return self._preq is not None

    @property
    def uses_static_preq(self):
        """Whether this backend consumes persistent quantized constant KV."""
        return self.has_preq and self.attn_backend not in ("sdpa", "tri8")

    def install_preq(self, k, v):
        """Build/reuse static quantized storage for session-constant K/V."""
        self._preq = _prequantize_kv(k, v, self._preq)
        for tensor in self._preq:
            torch._dynamo.mark_static_address(tensor)

    def clear_preq(self):
        self._preq = None

    def install_fused_qkv(self, projection):
        """Install fused quantized QKV and drop the bf16 weight shadow.

        This deliberately destroys the unfused q/k/v weights: quantization is
        a one-way memory-saving transform in the demo runtime. Keeping the
        shadow weights would cost hundreds of MiB and they are dead in the
        validated serving path.
        """
        self.fused_qkv = projection
        for proj in (self.q, self.k, self.v):
            proj.register_parameter("weight", None)

    def qkv(self, x, context=None):
        src = x if context is None else context
        if self.fused_qkv is not None and context is None:
            qkv = self.fused_qkv(x)
            q, k, v = qkv.chunk(3, -1)
            q = self.norm_q(q).unflatten(-1, (self.num_heads, self.head_dim))
            k = self.norm_k(k).unflatten(-1, (self.num_heads, self.head_dim))
            # Keep V as a strided qkv view: the compact/Sage quantization
            # kernels index strides directly, so a contiguous copy here is a
            # dead store in the ring+preq path.
            v = v.unflatten(-1, (self.num_heads, self.head_dim))
            return q, k, v
        q = self.norm_q(self.q(x)).unflatten(-1, (self.num_heads, self.head_dim))
        k = self.norm_k(self.k(src)).unflatten(-1, (self.num_heads, self.head_dim))
        v = self.v(src).unflatten(-1, (self.num_heads, self.head_dim))
        return q, k, v

    def forward_preq(self, q, inputs, rope=None):
        if not isinstance(inputs, CachePreqAttentionInputs):
            raise TypeError(
                "rolling-cache preq attention requires a "
                "CachePreqAttentionInputs payload")
        k8, ks, v8, vs = inputs.base_tensors()
        losa = inputs.losa
        if losa is not None and rope is not None:
            cos, sin = rope
            if losa.has_mass:
                out = torch.ops.b16.losa_attention_mass_rope(
                    q, *losa.mass_tensors(), cos, sin)
            else:
                out = torch.ops.b16.losa_attention_rope(
                    q, *losa.base_tensors(), cos, sin)
        elif rope is not None:
            cos, sin = rope
            if inputs.layout == PREQ_LAYOUT_FLASHINFER_BHSD:
                out = torch.ops.b16.sage_cache_attention_hnd_rope(
                    q, k8, ks, v8, vs, cos, sin)
            else:
                out = _sage_cache_rope_call(q, k8, ks, v8, vs, cos, sin)
        else:
            if inputs.layout == PREQ_LAYOUT_FLASHINFER_BHSD:
                raise RuntimeError(
                    "FlashInfer-primary Sage cache requires fused RoPE q")
            out = _sage_cache_call(q, k8, ks, v8, vs)
        return self.o(out.flatten(-2))

    def forward(self, q, k, v, mask=None):
        selected = select_dense_attention(
            q, self.head_dim, mask, self.attn_backend)
        if selected.backend == "tri8":
            return self.o(_tri8_call(q, k, v).flatten(-2))
        if selected.use_sage:
            if self.has_preq:
                out = _sage_preq_call(q, *self._preq)
            else:
                if not self.cross:
                    self.sage_vscale.observe(v)
                direct_ok = (flags.bool_("B16_SAGE_DIRECT")
                             and _sage_direct() is not None)
                vscale = None if self.cross else self.sage_vscale.frozen()
                if vscale is not None and direct_ok:
                    out = _sage_vscale_call(q, k, v, vscale)
                else:
                    out = _sage_call(q, k, v)  # [B, L, H, D] in, same out
            return self.o(out.flatten(-2))
        attn = _sdpa_call(q, k, v, mask)  # [B, L, H, D] in, same out
        return self.o(attn.flatten(-2))


class DiTBlock(nn.Module):
    """Self-attn -> cross-attn -> FFN with adaLN (6 modulation params)."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        d, eps = cfg.dim, cfg.eps
        self.norm1 = nn.LayerNorm(d, eps=eps, elementwise_affine=False)
        self.self_attn = Attention(d, cfg.num_heads, eps)
        self.self_attn.attn_backend = cfg.attn_backend
        self.norm3 = nn.LayerNorm(d, eps=eps, elementwise_affine=True)
        self.cross_attn = Attention(d, cfg.num_heads, eps, cross=True)
        self.cross_attn.attn_backend = cfg.cross_attn_backend
        self.norm2 = nn.LayerNorm(d, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(d, cfg.ffn_dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(cfg.ffn_dim, d))
        self.modulation = nn.Parameter(torch.randn(1, 6, d) / math.sqrt(d))
        # per-block camera conditioning (checkpoint names kept for loading):
        # FiLM scale/shift plus a 2-layer injector MLP
        self.cam_injector_layer1 = nn.Linear(d, d)
        self.cam_injector_layer2 = nn.Linear(d, d)
        self.cam_scale_layer = nn.Linear(d, d)
        self.cam_shift_layer = nn.Linear(d, d)
        self.fused_cam_ss = None  # quantized scale+shift projection, if installed

    def install_fused_cam_ss(self, projection):
        """Install the fused quantized camera scale+shift projection."""
        self.fused_cam_ss = projection

    def _capture_canonical(self, k, v, canon_out):
        if canon_out is None:
            return
        if (_HAS_TRITON and k.is_cuda
                and flags.bool_("B16_CAPTURE_I8")):
            kq, ks, vq, vs = torch.ops.b16.canon_quant_q(k, v)
            canon_out.append(((kq, ks), (vq, vs)))
        else:
            canon_out.append((k, v))

    def _self_attention(self, q, k, v, *, q_freqs, kv_freqs, self_mask,
                        kv_cache, kv_out):
        rope = None
        qrope = None
        if q_freqs is not None:
            rope = kv_freqs if kv_freqs is not None else q_freqs
            qrope = q_freqs
        # In the staged ring+preq path post-RoPE bf16 Q/K are otherwise dead
        # intermediates: keep them canonical and let the Sage quantization
        # kernels rotate in-register. The cache-attention boundary owns the
        # readiness/fallback details; the block only applies RoPE when it was
        # not deferred into that fast path.
        cache_plan = CacheAttentionPlan(
            kv_cache,
            can_defer_rope=rope is not None and kv_out is None,
            attn_backend=self.self_attn.attn_backend)
        if qrope is not None and not cache_plan.defer_rope:
            q = _apply_rope(q, qrope)
        if rope is not None and not cache_plan.defer_rope:
            k = _apply_rope(k, rope)
        if kv_out is not None:
            kv_out.append((k, v))
        routed = cache_plan.attend(k, v, rope=rope)
        if routed.is_preq:
            return self.self_attn.forward_preq(
                q, routed.preq,
                rope=qrope if routed.rope_deferred else None)
        k, v = routed.dense_kv
        return self.self_attn(q, k, v, mask=self_mask)

    def _apply_camera(self, x, cam, cam_mod):
        """Apply grouped or per-block camera FiLM after self-attention."""
        if cam_mod is None and cam is None:
            return x
        if cam_mod is not None:
            cscale, cshift = cam_mod.chunk(2, -1)
        else:
            hidden = self.cam_injector_layer2(
                F.silu(self.cam_injector_layer1(cam))) + cam
            if self.fused_cam_ss is not None:
                css = self.fused_cam_ss(hidden)
            else:
                css = torch.cat([self.cam_scale_layer(hidden),
                                 self.cam_shift_layer(hidden)], dim=-1)
            cscale, cshift = css.chunk(2, -1)
        return (x.float() * (1 + cscale.float())
                + cshift.float()).to(x.dtype)

    def _cross_attention(self, x, context, cross_kv):
        qx = self.norm3(x)
        qc = self.cross_attn.norm_q(self.cross_attn.q(qx)).unflatten(
            -1, (self.cross_attn.num_heads, self.cross_attn.head_dim))
        if cross_kv is not None:
            kc, vc = cross_kv
        elif self.cross_attn.uses_static_preq:
            # The persistent quantized KV is authoritative; the raw tensors
            # are dead inputs under CUDA graphs. Dummy values are ignored by
            # the prequantized attention path.
            kc = vc = qc
        else:
            _, kc, vc = self.cross_attn.qkv(qx, context)
        return self.cross_attn(qc, kc, vc)

    def _ffn_output(self, value):
        y = None
        if flags.bool_("B16_FFN_GELUQ"):
            from .fp8 import fused_ffn_int8
            y = fused_ffn_int8(self.ffn, value)
        if y is None:
            y = self.ffn(value)
        return y

    def forward(self, x, context, modulation, *, cam=None, cam_mod=None,
                q_freqs=None,
                kv_freqs=None, self_mask=None, kv_cache=None, kv_out=None,
                canon_out=None, cross_kv=None):
        """``x``: [B, L, D]; ``modulation``: [B, 6, D] FP32 broadcast.

        ``kv_cache``: optional ``(k, v)`` tensors of earlier frames, prepended
        to this chunk's K/V inside self-attention (rolling cache). ``kv_out``:
        optional list that receives this chunk's post-rope ``(k, v)`` so the
        caller can persist them into the cache. ``canon_out``: optional list
        that receives this chunk's *canonical* ``(k, v)`` — RMS-normalized,
        pre-RoPE — the representation the KV refiner consumes.
        """
        # adaLN: 6 params = self-attn (shift, scale, gate) + ffn (shift,
        # scale, gate); cross-attn is unmodulated. ``modulation`` is the
        # broadcasted time conditioning [B, 6, D] (fp32).
        e = (self.modulation.unsqueeze(0).float()
             + modulation.unsqueeze(1).float()).unbind(2)  # 6 x [B, 1, D]
        h = self.norm1(x.float()) * (1 + e[1]) + e[0]
        q, k, v = self.self_attn.qkv(h.to(x.dtype))
        self._capture_canonical(k, v, canon_out)
        attn_out = self._self_attention(
            q, k, v, q_freqs=q_freqs, kv_freqs=kv_freqs, self_mask=self_mask,
            kv_cache=kv_cache, kv_out=kv_out)
        x = (x.float() + attn_out.float() * e[2]).to(x.dtype)
        x = self._apply_camera(x, cam, cam_mod)
        x = x + self._cross_attention(x, context, cross_kv)
        h = self.norm2(x.float()) * (1 + e[4]) + e[3]
        y = self._ffn_output(h.to(x.dtype))
        return (x.float() + y.float() * e[5]).to(x.dtype)


# ----------------------------------------------------------------- KV cache








def causal_frame_mask(query_ids, kv_ids, *, frame_tokens, sink_count):
    """``[q_len, kv_len]`` bool mask for frame-causal self-attention.

    A token of query frame ``i`` attends to every token of its own frame and
    of earlier frames (``j <= i``), plus all sink frames. ``query_ids`` and
    ``kv_ids`` are per-frame indices; the first ``sink_count`` kv frames are
    sinks. The KV list is expected to include the current chunk's frames.
    """
    q = torch.as_tensor(query_ids).repeat_interleave(frame_tokens)
    k = torch.as_tensor(kv_ids).repeat_interleave(frame_tokens)
    sink_tok = torch.zeros(len(k), dtype=torch.bool)
    sink_tok[: sink_count * frame_tokens] = True
    return sink_tok[None, :] | (k[None, :] <= q[:, None])


class DiTHead(nn.Module):
    """Output head: ``head.head`` Linear plus ``head.modulation`` [1,2,D]."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        d = cfg.dim
        self.head = nn.Linear(d, cfg.out_channels * math.prod(cfg.patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, d) / math.sqrt(d))


# ------------------------------------------------------------------- model
class CausalVideoDiT(nn.Module):
    """Chunk-wise causal video DiT: 4 latent frames per forward call."""

    def __init__(self, cfg: DiTConfig | None = None):
        super().__init__()
        cfg = cfg or DiTConfig()
        self.cfg = cfg
        d = cfg.dim
        self.patch_embedding = nn.Conv3d(cfg.in_channels, d, cfg.patch_size, cfg.patch_size)
        # camera path (names match the checkpoint):
        # Pluecker features per 2x2 latent patch -> wancamctrl Linear ->
        # c2ws ("camera-to-world states") MLP -> per-block injectors
        self.patch_embedding_wancamctrl = nn.Linear(
            cfg.camera_channels * cfg.patch_size[1] * cfg.patch_size[2], d)
        self.c2ws_hidden_states_layer1 = nn.Linear(d, d)
        self.c2ws_hidden_states_layer2 = nn.Linear(d, d)
        self.time_embedding = nn.Sequential(
            nn.Linear(cfg.freq_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.text_embedding = nn.Sequential(
            nn.Linear(cfg.text_dim, d), nn.GELU(approximate="tanh"), nn.Linear(d, d))
        self.blocks = nn.ModuleList(DiTBlock(cfg) for _ in range(cfg.num_layers))
        self.norm_out = nn.LayerNorm(d, eps=cfg.eps, elementwise_affine=False)
        self.head = DiTHead(cfg)
        # Optional grouped camera-FiLM implementation installed by fp8.quantize_dit.
        # The persistent buffer is registered up front so CUDA graphs see stable
        # module-owned storage instead of a dynamically appearing attribute.
        self.cam_group = None
        self.register_buffer("_cam_mod_buf", None, persistent=False)

    @staticmethod
    def sinusoidal(t, freq_dim):
        """FP32 sinusoidal timestep embedding ``[B] -> [B, freq_dim]``."""
        half = freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32,
                                                          device=t.device) / half)
        ang = t.float()[:, None] * freqs[None]
        return torch.cat([ang.cos(), ang.sin()], dim=-1)

    def patchify(self, latents):
        """``[B, C, F, H, W]`` -> ``[B, F*H/2*W/2, D]`` tokens."""
        x = self.patch_embedding(latents)
        return x.flatten(2).transpose(1, 2)

    def unpatchify(self, tokens, grid):
        """``[B, T*H*W, out*p0*p1*p2]`` -> ``[B, out, T*p0, H*p1, W*p2]``.

        Token channel layout is (p0, p1, p2, out) — patch dims before the
        output channel (upstream unpatchify order).
        """
        b = tokens.shape[0]
        t, h, w = grid
        p0, p1, p2 = self.cfg.patch_size
        out = tokens.reshape(b, t, h, w, p0, p1, p2, self.cfg.out_channels)
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6)  # b,c,t,p0,h,p1,w,p2
        return out.reshape(b, self.cfg.out_channels,
                           t * p0, h * p1, w * p2)

    def camera_features(self, rays, grid):
        """Pluecker rays ``[B, 384, T, H/8, W/8]`` -> ``[B, tokens, D]``
        per-token camera conditioning consumed by each block's injectors.

        TODO(parity): whether c2ws sees pre- or post-wancamctrl features and
        the activation inside the MLP are unverified semantics.
        """
        b, c, t, gh, gw = rays.shape
        p = self.cfg.patch_size
        feats = rays.reshape(b, c, t, gh // p[1], p[1], gw // p[2], p[2])
        feats = feats.permute(0, 2, 3, 5, 1, 4, 6)  # [B,T,gh/2,gw/2,384,2,2]
        feats = feats.reshape(b, t * (gh // p[1]) * (gw // p[2]), c * p[1] * p[2])
        cam = self.patch_embedding_wancamctrl(feats)
        hidden = self.c2ws_hidden_states_layer2(
            F.silu(self.c2ws_hidden_states_layer1(cam)))
        return cam + hidden

    def prepare_camera(self, rays, grid):
        """Camera features and per-block FiLM parameters for one chunk.

        This is the model-owned boundary used by the pipeline: callers should
        not need to know whether FiLM is computed per block or through the
        grouped quantized implementation.
        """
        if rays is None:
            return None, None
        device = self.patch_embedding.weight.device
        with (torch.autocast("cuda", dtype=torch.bfloat16)
              if device.type == "cuda" else contextlib.nullcontext()):
            cam = self.camera_features(rays, grid)
            if self.cam_group is not None:
                return cam, self._cam_mod(cam)
            mods = []
            for blk in self.blocks:
                h = (blk.cam_injector_layer2(
                    F.silu(blk.cam_injector_layer1(cam))) + cam)
                mods.append(
                    blk.fused_cam_ss(h) if blk.fused_cam_ss is not None else
                    torch.cat([blk.cam_scale_layer(h),
                               blk.cam_shift_layer(h)], dim=-1))
            return cam, mods

    def _cam_mod(self, cam):
        """All blocks' camera FiLM params in the persistent grouped buffer.

        ``cam`` ``[B, S, D]`` -> ``[G, B, S, 2D]`` backing storage. The grouped
        arithmetic/scratch layout lives in ``GroupedCameraFiLM``; this method
        owns only the module buffer lifetime required by CUDA graphs.
        """
        group = self.cam_group
        tokens = cam.reshape(-1, cam.shape[-1]).shape[0]
        bsz = cam.shape[0] if cam.dim() >= 3 else 1
        stoks = tokens // bsz
        bufshape = (group.groups, bsz, stoks, group.output_width)
        buf = self._cam_mod_buf
        if (not torch.is_tensor(buf) or buf.shape != bufshape
                or buf.device != cam.device or buf.dtype != torch.bfloat16):
            self._cam_mod_buf = torch.empty(
                bufshape, device=cam.device, dtype=torch.bfloat16)
            buf = self._cam_mod_buf
            torch._dynamo.mark_static_address(buf)
        group.compute(cam, buf.view(group.groups, tokens, group.output_width))
        return buf

    def precompute_cross_kv(self, context):
        """Per-block cross-attn (k, v) for a fixed text ``context`` — the
        context is constant for a session, so these projections only need
        computing once instead of in every DiT call. Returns a list of
        ``(k, v)`` in ``[B, L, heads, head_dim]`` layout."""
        emb = self.text_embedding(context)
        out = []
        for b in self.blocks:
            ca = b.cross_attn
            k = ca.norm_k(ca.k(emb)).unflatten(
                -1, (ca.num_heads, ca.head_dim))
            v = ca.v(emb).unflatten(-1, (ca.num_heads, ca.head_dim))
            # Text context is static for the whole session, unlike the rolling
            # self-attention KV cache. Build the prequantized representation
            # only when this cross-attention layer will actually use Sage;
            # explicit sdpa/tri8 backends consume the raw projected KV instead.
            if (ca.attn_backend in ("auto", "sage")
                    and _sage_supported(k, ca.head_dim)
                    and _sage_direct() is not None):
                ca.install_preq(k, v)
            else:
                ca.clear_preq()
            out.append((k, v))
        return out

    def _chunk_grid(self, latents, grid):
        if grid is not None:
            return grid
        return (latents.shape[2], latents.shape[3] // self.cfg.patch_size[1],
                latents.shape[4] // self.cfg.patch_size[2])

    def _rope_pair(self, q_freqs, kv_freqs, grid, device):
        """Normalize optional complex rope tables to the kernel-facing pair."""
        if q_freqs is None:
            q_freqs = rope_cs(rope_table(self.cfg.dim // self.cfg.num_heads,
                                         *grid, device=device))
        elif torch.is_tensor(q_freqs) and torch.is_complex(q_freqs):
            q_freqs = rope_cs(q_freqs)
        if kv_freqs is None:
            kv_freqs = q_freqs
        elif torch.is_tensor(kv_freqs) and torch.is_complex(kv_freqs):
            kv_freqs = rope_cs(kv_freqs)
        return q_freqs, kv_freqs

    def _camera_conditioning(self, camera, grid, cam, cam_mod):
        """Resolve precomputed/grouped camera inputs for one chunk."""
        if (self.cam_group is not None
                and torch.is_tensor(self._cam_mod_buf)):
            # The persistent FiLM buffer is authoritative. Do not thread the
            # same large tensor through forward inputs: CUDA graphs copy
            # non-static inputs on every replay.
            cam_mod = self._cam_mod_buf
        if cam is None:
            cam = (self.camera_features(camera, grid)
                   if camera is not None else None)
        if cam_mod is None and cam is not None and self.cam_group is not None:
            cam_mod = self._cam_mod(cam).reshape(
                -1, *cam.shape[:-1], cam.shape[-1] * 2)
        return cam, cam_mod

    @staticmethod
    def _cross_input(block, cross_kv, index):
        """Pick the raw cross-KV input unless persistent quantized KV owns it."""
        if cross_kv is None or block.cross_attn.has_preq:
            return None
        return cross_kv[index]

    @staticmethod
    def _record_block_outputs(blk_kv, blk_canon, new_kv, capture):
        if new_kv is not None:
            new_kv.append(blk_kv[0])
        if capture is not None:
            capture.keys.append(blk_canon[0][0])
            capture.values.append(blk_canon[0][1])

    def forward(self, latents, context, timesteps, *, camera=None, kv=None,
                q_freqs=None, kv_freqs=None, self_mask=None, grid=None,
                new_kv=None, capture=None, cross_kv=None, cam=None,
                cam_mod=None,
):
        """One chunk: ``latents`` [B,36,F,H,W] (F=4), ``context`` [B,512,D],
        ``timesteps`` [B] float, ``camera`` [B,384,F,H/8,W/8] or None.

        ``kv``: a KVCache whose K/V prepend the new tokens' K/V (caller keeps
        it updated); ``q_freqs``/``kv_freqs`` rope for new/cached tokens.
        ``new_kv``: optional list filled with per-layer ``(k, v)`` of this
        chunk (post-rope), which the caller persists via ``kv.append``.
        ``capture``: optional ``DiTCapture`` filled with the side outputs the
        refiner and pixel decoder consume — ``features`` (pre-head hidden ``[B, L, D]``
        FP32), ``embedding`` (per-frame time emb ``[B, F, 1, D]`` FP32) and
        ``keys``/``values`` (canonical pre-RoPE ``[layers, B, L, heads, hd]``).
        """
        grid = self._chunk_grid(latents, grid)
        # bf16 compute under autocast with fp32 weights, mirroring upstream;
        # on CPU the autocast context is a no-op.
        amp = (torch.autocast("cuda", dtype=torch.bfloat16)
               if latents.is_cuda else contextlib.nullcontext())
        q_freqs, kv_freqs = self._rope_pair(
            q_freqs, kv_freqs, grid, latents.device)
        with amp:
            x = self.patchify(latents)
            cam, cam_mod = self._camera_conditioning(
                camera, grid, cam, cam_mod)
            with torch.autocast("cuda", dtype=torch.float32) if latents.is_cuda \
                    else contextlib.nullcontext():
                temb = self.time_embedding(
                    self.sinusoidal(timesteps, self.cfg.freq_dim))  # [B, D] FP32
                modulation = self.time_projection(temb).unflatten(
                    -1, (6, self.cfg.dim))  # [B, 6, D]
            if cross_kv is None:
                context = self.text_embedding(context)
            for i, block in enumerate(self.blocks):
                blk_kv = [] if new_kv is not None else None
                blk_canon = [] if capture is not None else None
                x = block(x, context, modulation,
                          cam=None if cam_mod is not None else cam,
                          cam_mod=None if cam_mod is None else cam_mod[i],
                          q_freqs=q_freqs,
                          kv_freqs=kv_freqs, self_mask=self_mask, kv_out=blk_kv,
                          canon_out=blk_canon,
                          cross_kv=self._cross_input(block, cross_kv, i),
                          kv_cache=None if kv is None else
                          kv.attention_view(i))
                self._record_block_outputs(blk_kv, blk_canon, new_kv, capture)
        # head: fp32 modulation from the raw time embedding (upstream parity)
        he = (self.head.modulation.unsqueeze(0).float()
              + temb.unsqueeze(1).unsqueeze(2).float()).unbind(2)  # 2 x [B,1,D]
        head_amp = (torch.autocast("cuda", dtype=torch.float32)
                    if latents.is_cuda else contextlib.nullcontext())
        if capture is not None:
            capture.features = x.float()
            capture.embedding = temb[:, None, None, :].expand(
                temb.shape[0], grid[0], 1, temb.shape[-1]).contiguous()
        with head_amp:
            out = self.norm_out(x.float()) * (1 + he[1]) + he[0]
            out = self.head.head(out)
        return self.unpatchify(out, grid)
