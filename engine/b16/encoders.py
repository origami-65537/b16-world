# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""HF-backed text and image encoders (Apache-2.0 components).

``T5TextEncoder`` wraps ``transformers.UMT5EncoderModel`` (kept on CPU: the
22 GB fp32 encoder must not sit on a 16 GB GPU); ``WanVAEEncoder`` wraps
``diffusers.AutoencoderKLWan``. Both stay optional: the pipeline consumes the
plain callables ``encode([prompt]) -> [L, 4096]`` and
``encode([3,F,H,W]) -> [16, latents, 58, 104]``.
"""
from __future__ import annotations

import torch

__all__ = ["T5TextEncoder", "WanVAEEncoder"]

T5_MODEL = "65537k/umt5-xxl-encoder-bf16"


class T5TextEncoder:
    """umT5-XXL prompt encoder, evaluated on CPU."""

    def __init__(self, model_id=T5_MODEL, *, dtype=torch.bfloat16):
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = UMT5EncoderModel.from_pretrained(
            model_id, torch_dtype=dtype).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, texts):
        """``list[str]`` -> list of ``[L_i, 4096]`` embeddings (real tokens only)."""
        batch = self.tokenizer(texts, padding=True, return_tensors="pt")
        out = self.model(input_ids=batch.input_ids,
                         attention_mask=batch.attention_mask).last_hidden_state
        return [out[i, :int(n)] for i, n in
                enumerate(batch.attention_mask.sum(-1).tolist())]


class WanVAEEncoder:
    """Wan2.1 VAE image/video encoder via ``diffusers.AutoencoderKLWan``.

    ``vae_dir``/``vae_id`` points at a Wan2.1 VAE (e.g. the ``vae`` subfolder
    of ``Wan-AI/Wan2.1-T2V-1.3B-Diffusers`` or a local snapshot). ``encode`` normalizes
    with the model's ``latents_mean``/``latents_std`` like the Wan pipeline.
    """

    def __init__(self, vae_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", *, subfolder="vae",
                 device="cuda", dtype=torch.bfloat16):
        from diffusers import AutoencoderKLWan

        self.vae = AutoencoderKLWan.from_pretrained(vae_id, subfolder=subfolder)
        self.vae.to(device, dtype).eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def encode(self, video):
        """``[3, F, H, W]`` [-1,1] video -> ``[16, latents, H/8, W/8]`` latents."""
        latents = self.vae.encode(
            video.unsqueeze(0).to(self.device, self.vae.dtype)).latent_dist.mode()
        mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(
            latents.device, latents.dtype)
        std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1).to(
            latents.device, latents.dtype)
        return ((latents - mean) * std)[0]
