# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Grouped quantized camera-FiLM execution.

This module contains the grouped-GEMM implementation details that used to live
inside ``CausalVideoDiT``. The persistent CUDA-graph output buffer is still
owned by the DiT module because compiled-module buffer lifetime is part of the
runtime contract; this class owns only the arithmetic and the scratch-layout
rules within that buffer.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import fp8gmm


@dataclass
class GroupedCameraFiLM:
    """Stacked camera-injector/FiLM weights for all DiT blocks.

    Tensor shapes follow the previous dictionary representation: projection
    weights are ``[G, in, out]`` and scales/biases are their grouped
    counterparts. ``i8`` selects the Triton int8 path; otherwise inputs are
    consumed by the fp8 grouped kernel in bf16/fp8 form.
    """

    w1: torch.Tensor
    s1: torch.Tensor
    b1: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    b2: torch.Tensor
    wss: torch.Tensor
    ss: torch.Tensor
    bss: torch.Tensor
    i8: bool

    @property
    def groups(self):
        return self.w1.shape[0]

    @property
    def output_width(self):
        return self.wss.shape[1]

    def _quantize_input(self, value, scale):
        if not self.i8:
            return value
        return fp8gmm.quant_i8(value, scale.reshape(-1))

    def _mm(self, x, w, sa, sw, bias, out=None):
        sc = (sa * sw).float()
        if self.i8:
            return fp8gmm.gmm_i8(x, w, None, sc, bias, out=out)
        return fp8gmm.gmm_fp8(x, w, 1.0 / sa, sc, bias, out=out)

    def compute(self, cam, out):
        """Compute grouped FiLM parameters into ``out``.

        ``cam`` is ``[B, S, D]`` or ``[S, D]``; ``out`` is the persistent
        grouped view ``[G, B*S, 2D]``. The first part of ``out`` is reused as
        hidden-GEMM scratch before the final projection. That aliasing is safe
        for the same reason documented at the call site: the scratch is dead
        before the final GEMM, and the int8 path materializes a separate
        quantized input before overwriting it.
        """
        limit = 127.0 if self.i8 else 448.0
        groups = self.groups
        with torch.autocast("cuda", enabled=False):
            x = (cam.reshape(-1, cam.shape[-1])
                 .to(torch.bfloat16).unsqueeze(0))
            hshape = (groups, x.shape[1], self.w1.shape[1])
            hbuf = out.reshape(-1)[: hshape[0] * hshape[1] * hshape[2]]
            hbuf = hbuf.view(hshape)
            sa = x.abs().amax().clamp_min(1e-12) / limit
            h = self._mm(self._quantize_input(x, sa.reshape(1)), self.w1,
                         sa.reshape(1).expand(groups), self.s1, self.b1,
                         out=hbuf)
            h = F.silu(h, inplace=True)
            sa = h.abs().amax(dim=(1, 2)).clamp_min(1e-12) / limit
            hq = self._quantize_input(h, sa)
            # int8 quantizes to a separate input tensor before the GEMM, so
            # hbuf may be overwritten. The fp8 fallback reads its bf16 input
            # inside the GEMM itself and therefore needs a separate output.
            h = self._mm(hq, self.w2, sa, self.s2, self.b2,
                         out=hbuf if self.i8 else None)
            h += x
            sa = h.abs().amax(dim=(1, 2)).clamp_min(1e-12) / limit
            self._mm(self._quantize_input(h, sa), self.wss, sa, self.ss,
                     self.bss, out=out)
        return out
