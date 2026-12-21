# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Apple-Sample-Code
#
# This file contains code derived from Apple Inc.'s FastFrames. Original Apple
# code remains under the Apple Sample Code License (see the packaged copy at
# `b16/licenses/AppleSampleCode.txt`); modifications by origami-65537 are
# licensed under Apache-2.0.
"""Causal pixel decoder: DiT hidden states -> RGB frames, replacing the VAE decoder.

Derived from Apple's FastFrames pixel-decoder implementation (see the file
header). Weight keys match ``pixel_decoder.safetensors``:
``entry_norm``/``entry_pw`` -> ConvNeXt ``conv_low.{0..n-1}``/``conv_high.*`` -> ``fc_out``,
with a non-affine LN + ``modulation`` parameter for the time-conditioned adaLN input.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PixelDecoder", "StreamingDecoder", "unpatchify_tokens", "align_frames"]


def unpatchify_tokens(tokens, grid_sizes, patch_size, out_dim):
    """``[B, F, H*W, prod(patch)*C]`` -> ``[B, F*p_t, C, H*p_h, W*p_w]`` (Wan layout)."""
    p_t, p_h, p_w = patch_size
    out = []
    for item, (f, h, w) in zip(tokens, grid_sizes.tolist()):
        u = torch.einsum("fhwpqrc->cfphqwr", item.reshape(f, h, w, p_t, p_h, p_w, out_dim))
        out.append(u.reshape(out_dim, f * p_t, h * p_h, w * p_w))
    return torch.stack(out).permute(0, 2, 1, 3, 4).contiguous()


def align_frames(pixels: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Keep the trailing ``num_frames`` frames of a decoded sequence."""
    if pixels.shape[1] < num_frames:
        raise ValueError(f"decoder produced {pixels.shape[1]} < {num_frames} frames")
    return pixels[:, pixels.shape[1] - num_frames:]


class _CausalConv3d(nn.Conv3d):
    """Conv3d with left-only temporal padding and symmetric spatial padding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pad_t, pad_h, pad_w = self.padding
        self._pad = (pad_w, pad_w, pad_h, pad_h, 2 * pad_t, 0)
        self.padding = (0, 0, 0)

    def forward(self, x):
        return super().forward(F.pad(x, self._pad))


class _ChannelLayerNorm3d(nn.Module):
    """LayerNorm over the channel dim of a ``[B, C, T, H, W]`` tensor."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = float(eps)

    def forward(self, x):
        x = x.movedim(1, -1)
        x = F.layer_norm(x, x.shape[-1:], self.weight, self.bias, self.eps)
        return x.movedim(-1, 1).contiguous()


class _CausalResDWBlock3d(nn.Module):
    """Causal depthwise conv -> channel LN -> pointwise MLP."""

    def __init__(self, dim: int, kernel: Tuple[int, int, int] = (3, 3, 3), ffn_mult: int = 4):
        super().__init__()
        self.dw = _CausalConv3d(dim, dim, kernel_size=kernel,
                                padding=tuple(k // 2 for k in kernel), groups=dim)
        self.norm = _ChannelLayerNorm3d(dim)
        self.pw1 = nn.Conv3d(dim, dim * ffn_mult, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(dim * ffn_mult, dim, kernel_size=1)

    def forward(self, x):
        return x + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class PixelDecoder(nn.Module):
    """AdaLN -> channel LN + 1x1 mixer -> causal ConvNeXt blocks -> linear unpatchify."""

    def __init__(self, dim: int = 1536, pixel_patch_size: Tuple[int, int, int] = (4, 16, 16),
                 out_dim: int = 3, n_low_blocks: int = 2, n_high_blocks: int = 1,
                 ffn_mult: int = 4, eps: float = 1e-6):
        super().__init__()
        self.dim, self.out_dim = int(dim), int(out_dim)
        self.patch_size = tuple(pixel_patch_size)
        self.eps = float(eps)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)
        self.entry_norm = _ChannelLayerNorm3d(dim)
        self.entry_pw = nn.Conv3d(dim, dim, kernel_size=1)
        self.conv_low = nn.Sequential(
            *[_CausalResDWBlock3d(dim, ffn_mult=ffn_mult) for _ in range(n_low_blocks)])
        self.conv_high = nn.Sequential(
            *[_CausalResDWBlock3d(dim, ffn_mult=ffn_mult) for _ in range(n_high_blocks)])
        self.fc_out = nn.Linear(dim, math.prod(self.patch_size) * self.out_dim)

    def forward(self, x, e_mod, grid_sizes):
        """x: ``[B, F*L, dim]``; e_mod: ``[B, F, 1, dim]``; grid_sizes: ``[B, 3]`` token grid."""
        num_frames, frame_tokens = e_mod.shape[1], x.shape[1] // e_mod.shape[1]
        shift, scale = (self.modulation.unsqueeze(1) + e_mod).chunk(2, dim=2)
        x = F.layer_norm(x, (self.dim,), eps=self.eps)
        x = x.unflatten(1, (num_frames, frame_tokens)) * (1 + scale) + shift
        f, h, w = grid_sizes[0].tolist()
        value = x.reshape(x.shape[0], f, h, w, self.dim).permute(0, 4, 1, 2, 3).contiguous()
        value = self.entry_pw(self.entry_norm(value))
        value = self.conv_high(self.conv_low(value))
        b, c, f, h, w = value.shape
        tokens = self.fc_out(value.permute(0, 2, 3, 4, 1).contiguous().view(b, f, h * w, c))
        grid = torch.tensor([[f, h, w]] * b, dtype=torch.long, device=tokens.device)
        return unpatchify_tokens(tokens, grid, self.patch_size, self.out_dim)


class StreamingDecoder(nn.Module):
    """Chunk-wise causal pixel decoding with per-block input history.

    Evaluates one chunk of latent frames per call; every causal block keeps its
    last ``kernel_t - 1`` input frames between calls, which equals the left-only
    temporal zero padding at stream start. ``features``: ``[1, chunk*rows*width,
    dim]`` pre-head DiT hidden states of the final denoising step;
    ``modulation``: ``[1, chunk, 1, dim]`` per-frame time embedding. Returns
    ``[1, 4*chunk, 3, 16*rows, 16*width]`` pixels in [-1, 1].
    """

    def __init__(self, decoder: PixelDecoder, *, chunk=4, rows=29, width=52):
        super().__init__()
        self.decoder = decoder
        self.rows, self.width, self.dim = rows, width, decoder.dim
        self.chunk = chunk
        self.blocks = list(decoder.conv_low) + list(decoder.conv_high)
        weight = next(decoder.parameters())
        for i, block in enumerate(self.blocks):
            keep = block.dw.kernel_size[0] - 1
            self.register_buffer(
                f"history_{i}",
                torch.zeros(1, decoder.dim, keep, rows, width,
                            device=weight.device, dtype=weight.dtype),
                persistent=False)

    def reset(self):
        for i in range(len(self.blocks)):
            getattr(self, f"history_{i}").zero_()

    def forward(self, features, modulation):
        head = self.decoder
        dtype = head.modulation.dtype
        features, modulation = features.to(dtype), modulation.to(dtype)
        shift, scale = (head.modulation.unsqueeze(1) + modulation).chunk(2, dim=2)
        value = F.layer_norm(features, (self.dim,), eps=head.eps)
        value = value.unflatten(1, (self.chunk, self.rows * self.width)) \
            * (1 + scale) + shift
        current = value.reshape(1, self.chunk, self.rows, self.width, self.dim)
        current = current.permute(0, 4, 1, 2, 3).contiguous()
        current = head.entry_pw(head.entry_norm(current))
        for i, block in enumerate(self.blocks):
            history = getattr(self, f"history_{i}")
            keep = history.shape[2]
            inputs = torch.cat((history, current), dim=2)
            hidden = F.conv3d(F.pad(inputs, (1, 1, 1, 1, 0, 0)), block.dw.weight,
                              block.dw.bias, stride=block.dw.stride,
                              dilation=block.dw.dilation, groups=block.dw.groups)
            hidden = block.pw2(block.act(block.pw1(block.norm(hidden))))
            history.copy_(inputs[:, :, -keep:])
            current = current + hidden
        tokens = current.permute(0, 2, 3, 4, 1).contiguous().view(
            1, self.chunk, self.rows * self.width, self.dim)
        pixels = head.fc_out(tokens).reshape(1, self.chunk, self.rows, self.width,
                                             *head.patch_size, head.out_dim)
        p_t, p_h, p_w = head.patch_size
        return pixels.permute(0, 1, 4, 7, 2, 5, 3, 6).reshape(
            1, p_t * self.chunk, head.out_dim, p_h * self.rows, p_w * self.width)
