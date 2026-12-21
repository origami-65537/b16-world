# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint loader strictness tests."""

import pytest
import torch
from b16.dit import CausalVideoDiT, DiTConfig
from b16.weights import load_weights
from safetensors.torch import save_file


def _tiny_model():
    cfg = DiTConfig(dim=128, ffn_dim=256, num_heads=4, num_layers=1,
                    freq_dim=64, text_dim=64, text_len=8)
    return CausalVideoDiT(cfg)


def test_load_weights_rejects_missing_checkpoint_keys(tmp_path):
    model = _tiny_model()
    sd = {k: v.detach().clone().contiguous()
          for k, v in model.state_dict().items()}
    removed = sorted(sd)[-1]
    del sd[removed]
    save_file(sd, str(tmp_path / "model.safetensors"))

    with pytest.raises(RuntimeError, match="Missing key"):
        load_weights(model, tmp_path)


def test_load_weights_rejects_unexpected_checkpoint_keys(tmp_path):
    model = _tiny_model()
    sd = {k: v.detach().clone().contiguous()
          for k, v in model.state_dict().items()}
    sd["unexpected.weight"] = torch.zeros(1)
    save_file(sd, str(tmp_path / "model.safetensors"))

    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_weights(model, tmp_path)
