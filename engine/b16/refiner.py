# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Apple-Sample-Code
#
# This file contains code derived from Apple Inc.'s FastFrames. Original Apple
# code remains under the Apple Sample Code License (see the packaged copy at
# `b16/licenses/AppleSampleCode.txt`); modifications by origami-65537 are
# licensed under Apache-2.0.
"""KV refinement network: maps the DiT's *noisy* chunk K/V to refined K/V.

After a chunk's final denoising step the DiT has written noisy keys/values into the
rolling cache. This network repairs them from the clean latent instead of a second
clean DiT pass:

  * shared per-frame stem ``phi = stem(patch_embed(x0))`` (small adaLN transformer);
  * one light grouped-GEMM head per DiT layer:
    ``K' = renorm_per_head(K + dK)`` (pre-RoPE canonical keys; caller rotates after),
    ``V' = (V + dV) * exp(v_logscale)``.

Derived from Apple's FastFrames KV-refinement implementation (see the file
header). Weight keys match ``kv_refiner.safetensors``:
``stem_in``, ``stem_norm``, ``stem_blocks.{qkv,proj,mlp,mod.lin}``, ``t_embed.mlp``,
``heads_grouped.gemms.0.{proj_k,proj_v,fuse,m0,m2,mod,dK,dV}_{w,b}`` + ``v_logscale``,
``heads_grouped.phi_proj.<d_a>``.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import flags, fp8gmm

__all__ = ["KVRefinementNetwork", "KVRefiner", "sinusoidal_embedding_1d"]


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    position = position.type(torch.float64)
    div = torch.arange(half, dtype=torch.float64, device=position.device).div(half)
    sinusoid = torch.outer(position, torch.pow(10000.0, -div))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).float()


def _sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)


def _refiner_gemm_mode():
    return flags.enum("B16_REFINER_GEMM")


class TimestepEmbedder(nn.Module):

    def __init__(self, d_a: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, d_a), nn.SiLU(), nn.Linear(d_a, d_a))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_embedding_1d(self.freq_dim, t.flatten().float())
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class Modulation(nn.Module):
    """adaLN: ``e [B, d]`` -> ``n`` vectors ``[B, 1, d]``."""

    def __init__(self, d_a: int, n: int):
        super().__init__()
        self.n = n
        self.lin = nn.Linear(d_a, n * d_a)

    def forward(self, e: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return self.lin(F.silu(e)).unsqueeze(1).chunk(self.n, dim=-1)


class StemBlock(nn.Module):
    """Pre-norm transformer block with adaLN (shift/scale/gate per branch)."""

    def __init__(self, d_a: int, n_heads: int = 8, mlp_mult: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_a // n_heads
        self.qkv = nn.Linear(d_a, 3 * d_a)
        self.proj = nn.Linear(d_a, d_a)
        self.mlp = nn.Sequential(
            nn.Linear(d_a, d_a * mlp_mult), nn.GELU(approximate="tanh"), nn.Linear(d_a * mlp_mult, d_a))
        self.mod = Modulation(d_a, 6)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(e)
        h = F.layer_norm(x, (x.shape[-1],)) * (1 + sc1) + sh1
        q, k, v = self.qkv(h).reshape(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + g1 * self.proj(_sdpa(q, k, v).transpose(1, 2).reshape(b, s, -1))
        h = F.layer_norm(x, (x.shape[-1],)) * (1 + sc2) + sh2
        return x + g2 * self.mlp(h)


class GroupGEMM(nn.Module):
    """Refinement heads for a group of layers sharing one width ``(d_v, d_k)``.

    Weights of all members are stacked on a leading dimension; modulation and the
    V log-scale remain per layer.
    """

    def __init__(self, num_members: int, dim: int, d_a: int, d_v: int, d_k: int,
                 num_heads: int, head_dim: int, mlp_mult: int = 2):
        super().__init__()
        self.dim, self.d_a, self.d_v, self.d_k = dim, d_a, d_v, d_k
        self.num_heads, self.head_dim = num_heads, head_dim
        n = int(num_members)

        def weight(i, o, zero=False):
            return nn.Parameter(torch.zeros(n, i, o) if zero else torch.randn(n, i, o) * (i ** -0.5))

        def bias(o):
            return nn.Parameter(torch.zeros(n, 1, o))

        self.proj_k_w, self.proj_k_b = weight(dim, d_k), bias(d_k)
        self.proj_v_w, self.proj_v_b = weight(dim, d_v), bias(d_v)
        self.fuse_w, self.fuse_b = weight(d_k + 2 * d_v, d_v), bias(d_v)
        self.m0_w, self.m0_b = weight(d_v, d_v * mlp_mult), bias(d_v * mlp_mult)
        self.m2_w, self.m2_b = weight(d_v * mlp_mult, d_v), bias(d_v)
        self.mod_w, self.mod_b = weight(d_a, 2 * d_v, zero=True), bias(2 * d_v)
        self.dK_w, self.dK_b = weight(d_v, dim, zero=True), bias(dim)
        self.dV_w, self.dV_b = weight(d_v, dim, zero=True), bias(dim)
        self.v_logscale = nn.Parameter(torch.zeros(n, 1, dim))
        self._vexp = None

    def _renorm_per_head(self, x, ref):
        b, s, _ = x.shape
        xh = x.reshape(b, s, self.num_heads, self.head_dim)
        rh = ref.reshape(b, s, self.num_heads, self.head_dim)
        xh = xh * (rh.norm(dim=-1, keepdim=True) / (xh.norm(dim=-1, keepdim=True) + 1e-6))
        return xh.reshape(b, s, -1)

    # ---- quantized fast path (B16_REFINER_GEMM) ------------------------------
    # torch._scaled_mm is 2D-only and sm_120 lacks _scaled_grouped_mm, so the
    # stacked baddbmm becomes a per-layer fp8 loop: weights are quantized once
    # (per-layer tensor scale), activations use a per-layer amax scale.
    _FP8_GEMMS = ("proj_k", "proj_v", "fuse", "m0", "m2", "dK", "dV")

    def _fp8_weights(self):
        if getattr(self, "_w8", None) is None:
            # quantize only the variant the active mode consumes — the other
            # mode's copy would sit unused at ~half a bf16 weight's footprint.
            mode = _refiner_gemm_mode()
            rowwise = mode == "fp8-rowwise"
            int8_available = (fp8gmm._HAS_TRITON
                              and getattr(fp8gmm, "gmm_i8", None) is not None
                              and flags.bool_("B16_TRITON_MM"))
            if mode == "int8" and not int8_available:
                raise RuntimeError(
                    "B16_REFINER_GEMM=int8 requires the Triton grouped int8 "
                    "kernel and B16_TRITON_MM!=0")
            self._i8 = (mode == "int8"
                        or (mode == "auto" and not rowwise and int8_available))
            w8 = {}
            fold = self._i8
            for name in self._FP8_GEMMS:
                if fold and name in ("proj_k", "proj_v", "fuse"):
                    continue
                w = getattr(self, f"{name}_w")  # [n, K, N]
                wf = w.detach().float()
                if rowwise:
                    # per-output-channel (rowwise-B) scale: [n, N]
                    sw = wf.abs().amax(dim=1).clamp_min(1e-12) / 448.0
                    q = (wf / sw[:, None, :]).to(torch.float8_e4m3fn)
                elif self._i8:
                    # int8 grouped kernel: exact int32 accumulate
                    sw = wf.abs().amax(dim=(1, 2)).clamp_min(1e-12) / 127.0
                    q = (wf / sw[:, None, None]).round().clamp(
                        -127, 127).to(torch.int8)
                else:
                    # per-tensor scale
                    sw = wf.abs().amax(dim=(1, 2)).clamp_min(1e-12) / 448.0
                    q = (wf / sw[:, None, None]).to(torch.float8_e4m3fn)
                # _scaled_mm wants mat2 [K,N] column-major == [N,K] contiguous .t()
                w8[name] = (q.transpose(1, 2).contiguous().transpose(1, 2),
                            sw.to(torch.float32))
            if fold:
                # proj_k/proj_v feed only the linear fuse GEMM, so fold the
                # affine chain offline instead of running two extra GEMMs:
                # [nK,nV,phi] @ [Pk@F1; Pv@F2; F3] + folded bias.
                pk = self.proj_k_w.detach().float()
                pv = self.proj_v_w.detach().float()
                fw = self.fuse_w.detach().float()
                k1 = self.d_v
                f1, f2, f3 = fw[:, :k1], fw[:, k1:2 * k1], fw[:, 2 * k1:]
                wf = torch.cat([torch.bmm(pk, f1), torch.bmm(pv, f2), f3], dim=1)
                bf = (self.fuse_b.detach().float()
                      + torch.bmm(self.proj_k_b.detach().float(), f1)
                      + torch.bmm(self.proj_v_b.detach().float(), f2))
                sw = wf.abs().amax(dim=(1, 2)).clamp_min(1e-12) / 127.0
                q = (wf / sw[:, None, None]).round().clamp(
                    -127, 127).to(torch.int8)
                w8["fusefold"] = (q.transpose(1, 2).contiguous().transpose(1, 2),
                                  sw.to(torch.float32))
                self._fold_b = bf.to(self.fuse_b.dtype)
            self._w8 = w8
            if not flags.bool_("B16_REFINER_KEEP_BF16"):
                # Quantized inference never reads the bf16 grouped weights
                # again; release the duplicate copy (~0.5 GiB at cf18).
                for name in self._FP8_GEMMS:
                    w = getattr(self, f"{name}_w")
                    w.data = torch.empty(0, device=w.device, dtype=w.dtype)
        return self._w8

    @staticmethod
    def _fp8_mm(x, w8, sw, bias, w8n=None, swn=None, sa=None, amax_out=None,
                gelu=False):
        """x: [g, S, K] -> [g, S, N] fp8 GEMM.
        Per-tensor mode uses the fused-quant Triton grouped kernel (fp8gmm)
        when available, else a per-layer scaled_mm loop. ``sa`` skips the
        input amax pass when a producer already emitted it; ``amax_out``
        fills a buffer with this output's amax for the next GEMM; ``gelu``
        applies GELU in the epilogue. RowWise mode (w8n given): per-token
        act scale [S,1] + per-col weight scale [1,N]."""
        if w8n is None and fp8gmm._HAS_TRITON:
            if w8.dtype == torch.int8:
                if sa is None:
                    sa = fp8gmm.act_scales(x, 127.0)
                xq = fp8gmm.quant_i8(x, sa)
                sc = (sa * sw).float()
                return fp8gmm.gmm_i8(xq, w8.transpose(1, 2), None, sc,
                                     bias.reshape(bias.shape[0], -1),
                                     gelu=gelu, amax_out=amax_out)
            if sa is None:
                sa = fp8gmm.act_scales(x)
            sc = (sa * sw).float()
            return fp8gmm.gmm_fp8(x, w8.transpose(1, 2), (1.0 / sa).float(),
                                  sc, bias.reshape(bias.shape[0], -1),
                                  gelu=gelu, amax_out=amax_out)
        g, s, k = x.shape
        n = w8.shape[2]
        out = torch.empty(g, s, n, device=x.device, dtype=x.dtype)
        if w8n is None:
            if sa is None:
                sa = x.detach().float().abs().amax(dim=(1, 2)).clamp_min(1e-12) / 448.0
            xq = (x / sa[:, None, None]).to(torch.float8_e4m3fn)
            for i in range(g):
                out[i] = torch._scaled_mm(
                    xq[i], w8[i], sa[i].float(), sw[i].float(),
                    bias=bias[i].reshape(-1), out_dtype=x.dtype)
        else:
            sa = x.detach().float().abs().amax(dim=-1, keepdim=True
                                             ).clamp_min(1e-12) / 448.0
            xq = (x / sa).to(torch.float8_e4m3fn)
            for i in range(g):
                out[i] = torch._scaled_mm(
                    xq[i], w8n[i], sa[i].contiguous(),
                    swn[i].reshape(1, -1).contiguous(),
                    bias=bias[i].reshape(-1), out_dtype=x.dtype)
        if gelu:
            out = F.gelu(out, approximate="tanh")
        if amax_out is not None:
            amax_out.copy_(out.detach().abs().amax(dim=(1, 2)).float())
        return out

    def forward(self, nK, nV, phi_v, e, layers=slice(None)):
        """nK, nV: ``[M, S, dim]``; phi_v: ``[M, S, d_v]``; e: ``[*, d_a]``."""
        b = nK.shape[0]
        mode = _refiner_gemm_mode()
        fp8 = (mode != "bf16" and nK.is_cuda and isinstance(layers, slice))
        rowwise = mode == "fp8-rowwise"

        # fused = per-tensor fp8 through the Triton kernel, whose epilogue
        # emits each output's amax so downstream GEMMs need no amax pass.
        fused = fp8 and not rowwise and fp8gmm._HAS_TRITON

        def _mm(x, name, sa=None, amax_out=None, gelu=False):
            q, sw = (t[layers] for t in self._w8[name])
            if rowwise:
                return self._fp8_mm(x, q, sw, getattr(self, f"{name}_b")[layers],
                                    w8n=q, swn=sw)
            return self._fp8_mm(x, q, sw, getattr(self, f"{name}_b")[layers],
                                sa=sa, amax_out=amax_out, gelu=gelu)

        if fp8:
            self._fp8_weights()
            lim = 127.0 if getattr(self, "_i8", False) else 448.0
            if fused and getattr(self, "_i8", False):
                nk_amax, nv_amax = fp8gmm.act_amax(nK), fp8gmm.act_amax(nV)
                phi_amax = fp8gmm.act_amax(phi_v[:1].contiguous()).expand_as(nk_amax)
                fuse_amax = torch.maximum(
                    torch.maximum(nk_amax, nv_amax), phi_amax)
                sa = fp8gmm.amax_to_scale(fuse_amax, 127.0)
                xq = fp8gmm.quant_i8_cat3(nK, nV, phi_v, sa)
                q, sw = (t[layers] for t in self._w8["fusefold"])
                fb = self._fold_b[layers]
                h = fp8gmm.gmm_i8(xq, q.transpose(1, 2), None,
                                  (sa * sw).float(),
                                  fb.reshape(fb.shape[0], -1))
            elif fused:
                pk_amax, pv_amax = fp8gmm.empty_amax(nK), fp8gmm.empty_amax(nV)
                pk = _mm(nK, "proj_k", amax_out=pk_amax)
                pv = _mm(nV, "proj_v", amax_out=pv_amax)
                phi_amax = fp8gmm.act_amax(phi_v[:1].contiguous()).expand_as(pk_amax)
                fuse_amax = torch.maximum(
                    torch.maximum(pk_amax, pv_amax), phi_amax)
                h = _mm(torch.cat([pk, pv, phi_v], dim=-1), "fuse",
                        sa=fp8gmm.amax_to_scale(fuse_amax, lim))
            else:
                pk = _mm(nK, "proj_k")
                pv = _mm(nV, "proj_v")
                h = _mm(torch.cat([pk, pv, phi_v], dim=-1), "fuse")
        else:
            pk = torch.baddbmm(self.proj_k_b[layers], nK, self.proj_k_w[layers])
            pv = torch.baddbmm(self.proj_v_b[layers], nV, self.proj_v_w[layers])
            # split the fused GEMM by input block instead of materializing
            # the [G,S,3K] cat: h = pk@W1 + pv@W2 + phi@W3 + b (same math)
            K1 = self.d_v
            fw = self.fuse_w[layers]
            h = torch.baddbmm(self.fuse_b[layers], pk, fw[:, :K1])
            h = torch.baddbmm(h, pv, fw[:, K1:2 * K1])
            h = torch.baddbmm(h, phi_v, fw[:, 2 * K1:])
        e1 = F.silu(e).reshape(1, 1, self.d_a).expand(b, 1, self.d_a).contiguous()
        shift, scale = torch.baddbmm(self.mod_b[layers], e1, self.mod_w[layers]).chunk(2, dim=-1)
        if fused:
            h, h_amax = fp8gmm.ln_adaln(h, shift, scale)
            m2_amax, h2_amax = fp8gmm.empty_amax(h), fp8gmm.empty_amax(h)
            h = _mm(h, "m0", sa=fp8gmm.amax_to_scale(h_amax, lim),
                    gelu=True, amax_out=m2_amax)
            h = _mm(h, "m2", sa=fp8gmm.amax_to_scale(m2_amax, lim),
                    amax_out=h2_amax)
            h2_sa = fp8gmm.amax_to_scale(h2_amax, lim)
            if self._vexp is None:
                self._vexp = torch.exp(self.v_logscale)
            if getattr(self, "_i8", False):
                # dK/dV consume the same activation; quantize it once.
                h2q = fp8gmm.quant_i8(h, h2_sa)

                def _dq(name, residual, mode, gscale=None):
                    q, sw = (t[layers] for t in self._w8[name])
                    bias = getattr(self, f"{name}_b")[layers]
                    return fp8gmm.gmm_i8_res(
                        h2q, q.transpose(1, 2),
                        (h2_sa * sw).float(), bias, residual, mode,
                        gscale=gscale)

                k = _dq("dK", nK, 1)
                v = _dq("dV", nV, 2,
                        gscale=self._vexp[layers].squeeze(1))
            else:
                dk = _mm(h, "dK", sa=h2_sa)
                dv = _mm(h, "dV", sa=h2_sa)
                k = fp8gmm.add_renorm(nK, dk, self.num_heads, self.head_dim)
                v = fp8gmm.add_gscale(nV, dv, self._vexp[layers].squeeze(1))
        elif fp8:
            h = F.layer_norm(h, (self.d_v,)) * (1 + scale) + shift
            h = _mm(h, "m0")
            h = _mm(F.gelu(h, approximate="tanh"), "m2")
            k = self._renorm_per_head(nK + _mm(h, "dK"), ref=nK)
            v = (nV + _mm(h, "dV")) * torch.exp(self.v_logscale[layers])
        else:
            use_triton = fp8gmm._HAS_TRITON and h.is_cuda
            if use_triton:
                h, _ = fp8gmm.ln_adaln(h, shift, scale)
            else:
                h = F.layer_norm(h, (self.d_v,)) * (1 + scale) + shift
            if use_triton:
                h = fp8gmm.gmm_bf16(h, self.m0_w[layers],
                                    self.m0_b[layers].squeeze(1), gelu=True)
                h = fp8gmm.gmm_bf16(h, self.m2_w[layers],
                                    self.m2_b[layers].squeeze(1))
            else:
                h = torch.baddbmm(self.m0_b[layers], h, self.m0_w[layers])
                h = torch.baddbmm(self.m2_b[layers], F.gelu(h, approximate="tanh"), self.m2_w[layers])
            dK = torch.baddbmm(self.dK_b[layers], h, self.dK_w[layers])
            if self._vexp is None:
                self._vexp = torch.exp(self.v_logscale)
            if use_triton:
                k = fp8gmm.add_renorm(nK, dK, self.num_heads, self.head_dim)
                v = fp8gmm.gmm_bf16(
                    h, self.dV_w[layers], self.dV_b[layers].squeeze(1),
                    res=nV, gscale=self._vexp[layers].squeeze(1))
            else:
                k = self._renorm_per_head(nK + dK, ref=nK)
                v = (nV + torch.baddbmm(self.dV_b[layers], h, self.dV_w[layers])) * self._vexp[layers]
        return k, v


class GroupedKVRepairHeads(nn.Module):
    """The refinement heads of all layers, evaluated together as one stacked ``GroupGEMM``.

    ``gemms`` and ``phi_proj`` keep the layout of the released state dicts
    (``heads_grouped.gemms.0.*``, ``heads_grouped.phi_proj.<d_a>.*``).
    """

    def __init__(self, num_blocks: int, dim: int, d_a: int, num_heads: int, head_dim: int,
                 mlp_mult: int = 2):
        super().__init__()
        self.num_blocks = num_blocks
        self.gemms = nn.ModuleList(
            [GroupGEMM(num_blocks, dim, d_a, d_a, d_a, num_heads, head_dim, mlp_mult)])
        self.phi_proj = nn.ModuleDict({str(d_a): nn.Linear(d_a, d_a, bias=False)})

    def forward(self, nK_all, nV_all, phi, e):
        """nK_all, nV_all: ``[L, S, dim]``; phi: ``[1, S, d_a]`` or ``[S, d_a]``."""
        phi2 = phi[0] if phi.dim() == 3 else phi
        gemm = self.gemms[0]
        phi_v = self.phi_proj[str(gemm.d_v)](phi2).unsqueeze(0).expand(self.num_blocks, -1, -1)
        return gemm(nK_all, nV_all, phi_v, e)

    def forward_group(self, nK_all, nV_all, phi, e, l0, l1, *, layers=None):
        """Same as ``forward`` for the layer slice ``[l0, l1)`` — bounds the
        grouped-GEMM intermediates (each ``[G, S, dim]`` tensor is ~0.5GB at
        L=30) so the repair fits beside a compiled DiT workspace.
        ``nK_all``/``nV_all`` must already hold exactly those layers; the
        ``layers`` argument only selects this group's weights and may be a
        contiguous slice or an explicit index list/tensor."""
        phi2 = phi[0] if phi.dim() == 3 else phi
        gemm = self.gemms[0]
        sl = slice(l0, l1) if layers is None else layers
        phi_v = self.phi_proj[str(gemm.d_v)](phi2).unsqueeze(0).expand(
            nK_all.shape[0], -1, -1)
        return gemm(nK_all, nV_all, phi_v, e, layers=sl)


class KVRefinementNetwork(nn.Module):
    """Shared clean-latent stem plus one refinement head per DiT layer.

    Per chunk::

        e = net.embed_timestep(t_ref, batch, device, dtype)
        phi = net.compute_phi(patch_embed(x0), e)          # [1, chunk_tokens, d_a]
        K, V = net.repair_all(K_noisy, V_noisy, phi, e)    # [layers, tokens, dim]
    """

    def __init__(self, dim: int = 1536, num_heads: int = 12, head_dim: int = 128,
                 num_blocks: int = 30, d_a: int = 768, n_stem: int = 4,
                 stem_n_heads: int = 8, stem_mlp_mult: int = 4, head_mlp_mult: int = 2,
                 freq_dim: int = 256):
        super().__init__()
        assert dim == num_heads * head_dim, (dim, num_heads, head_dim)
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.num_blocks, self.d_a, self.n_stem = num_blocks, d_a, n_stem
        self.t_embed = TimestepEmbedder(d_a, freq_dim)
        self.stem_in = nn.Linear(dim, d_a)
        self.stem_blocks = nn.ModuleList(
            [StemBlock(d_a, stem_n_heads, stem_mlp_mult) for _ in range(n_stem)])
        self.stem_norm = nn.LayerNorm(d_a, elementwise_affine=True)
        self.heads_grouped = GroupedKVRepairHeads(
            num_blocks, dim, d_a, num_heads, head_dim, head_mlp_mult)

    def embed_timestep(self, timestep, batch_size: int, device, dtype) -> torch.Tensor:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([float(timestep)], device=device)
        timestep = timestep.to(device).float().reshape(-1)
        if timestep.numel() == 1:
            timestep = timestep.expand(batch_size)
        return self.t_embed(timestep).to(dtype)

    def compute_phi(self, stem_tokens: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """stem_tokens: ``[B, S, dim]`` patch-embedded clean latent -> ``[B, S, d_a]``."""
        x = self.stem_in(stem_tokens)
        for block in self.stem_blocks:
            x = block(x, e)
        return self.stem_norm(x)

    def repair_all(self, nK_all, nV_all, phi, e):
        return self.heads_grouped(nK_all, nV_all, phi, e)

    def repair_group(self, nK_all, nV_all, phi, e, l0, l1):
        return self.heads_grouped.forward_group(nK_all, nV_all, phi, e,
                                                l0, l1)



class KVRefiner:
    """Repair the noisy K/V of the current chunk in the rolling cache.

    Single-GPU eager runtime: computes ``phi`` of the clean latent through the
    refiner stem (reusing the DiT's patch projection), repairs the canonical
    keys/values of every layer, rotates the repaired keys with the chunk's
    absolute RoPE, and overwrites the tail cache slots. CUDA-stream
    parallelization and graph capture are optimization-phase work.

    ``x0``: ``[16, F, H, W]`` clean latent of the chunk; ``y``: ``[20, F, H, W]``
    image condition; ``keys``/``values``: ``[layers, 1, S, heads, hd]`` canonical
    (pre-RoPE) K/V captured by the DiT's final denoising step; ``freqs``:
    ``[S, hd/2]`` complex absolute rope table of the chunk.
    """

    def __init__(self, net: KVRefinementNetwork, patch_embedding, kv_cache,
                 timestep, *, frames: int = 4, repair_group: int = 5):
        # repair_group = layers per grouped-GEMM call; bigger batches cut
        # launch overhead at the cost of intermediate memory.
        device = next(net.parameters()).device
        self.net, self.kv = net, kv_cache
        self.repair_group = repair_group
        gemm = net.heads_grouped.gemms[0]
        if (_refiner_gemm_mode() != "bf16"
                and device.type == "cuda"):
            # pre-quantize the stacked head weights before any compiled call
            gemm._fp8_weights()
        # v_logscale is static. Expand it outside compiled/captured calls:
        # caching the torch.exp output lazily inside a reduce-overhead graph
        # makes cudagraph-trees reject the next invocation as overwritten.
        gemm._vexp = torch.exp(gemm.v_logscale)
        self.patch_w = patch_embedding.weight.detach().flatten(1)  # [dim,144]
        self.patch_b = patch_embedding.bias.detach()
        self.embedding = net.embed_timestep(timestep, frames, device,
                                            self.patch_w.dtype)

    @torch.no_grad()
    def __call__(self, x0, y, keys, values, freqs):
        """Repair the tail cache slots in place."""
        self._run(x0, y, keys, values, freqs)

    def _run(self, x0, y, keys, values, freqs):
        from .rope import rope_real

        frames = x0.shape[1]
        grid_h, grid_w = x0.shape[2] // 2, x0.shape[3] // 2
        value = torch.cat((x0, y), 0).to(self.patch_w.dtype)
        columns = value.reshape(value.shape[0], frames, grid_h, 2, grid_w, 2)
        columns = columns.permute(0, 3, 5, 1, 2, 4).reshape(-1, frames * grid_h * grid_w)
        stem = self.patch_w @ columns + self.patch_b[:, None]
        stem = stem.T.reshape(frames, grid_h * grid_w, -1)
        phi = self.net.compute_phi(stem, self.embedding[:frames])
        phi = phi.reshape(1, frames * grid_h * grid_w, self.net.d_a)
        layers = len(keys)
        heads, head_dim = self.net.num_heads, self.net.head_dim
        s = (keys[0][0].shape[-3] if isinstance(keys[0], tuple)
             else keys[0].shape[-3])
        # group the repair and commit per layer inside the group loop: the
        # grouped-GEMM intermediates and the fp32 rope rotation stay bounded
        # (each [G or 1, S, dim] instead of [30, S, dim]). Keys/values arrive
        # as per-layer lists and are stacked per group — no full [30, S, dim]
        # copy is ever materialized.
        GROUP = self.repair_group
        for t0 in range(0, layers, GROUP):
            tl = list(range(t0, min(t0 + GROUP, layers)))
            g = len(tl)
            if isinstance(keys[tl[0]], tuple):
                # Compact capture: dequantize directly into the grouped
                # activation layout, avoiding per-layer temporaries plus the
                # stack copy. The persistent CUDA-graph outputs stay
                # int8+scale instead of pinning full bf16 canonical K/V.
                n_k = torch.empty((g, s, self.net.dim), device=x0.device,
                                  dtype=torch.bfloat16)
                n_v = torch.empty_like(n_k)
                for j, layer in enumerate(tl):
                    torch.ops.b16.kv_read_q_into(
                        keys[layer][0], keys[layer][1], values[layer][0], values[layer][1],
                        n_k[j], n_v[j], keys[layer][0].shape[1])
            else:
                kparts = [keys[layer][0] for layer in tl]
                vparts = [values[layer][0] for layer in tl]
                n_k = (torch.stack(kparts)
                       .reshape(g, -1, self.net.dim)
                       .to(self.patch_w.dtype))
                n_v = (torch.stack(vparts)
                       .reshape(g, -1, self.net.dim)
                       .to(self.patch_w.dtype))
            # go through net.repair_group so the caller's torch.compile
            # wrapping applies (calling heads_grouped.forward_group
            # directly bypasses it)
            k_r, v_r = self.net.repair_group(
                n_k, n_v, phi, self.embedding[0], tl[0], tl[-1] + 1)
            # rotate and commit the whole group at once: cos/sin broadcast
            # over the leading layer dim, so one rope call and one slice
            # write per group replace five.
            kh = k_r.reshape(g, s, heads, head_dim)
            vh = v_r.reshape(g, s, heads, head_dim)
            if getattr(self.kv, "i8", False) and not torch.is_tensor(freqs):
                self.kv.write_repair(t0, kh, vh, rope=freqs)
            else:
                if torch.is_tensor(freqs):  # legacy complex table
                    k_rot = rope_real(kh, freqs)
                else:
                    k_rot = rope_real(kh, freqs[0], freqs[1])
                self.kv.write_repair(t0, k_rot, vh)
