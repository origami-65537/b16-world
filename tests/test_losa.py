# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for LoSA mask selection."""
import pytest
import torch
from b16 import losa_mass


def test_select_mask_full_permutation_and_counts():
    mass = torch.tensor([[[[1.0, 3.0, 6.0]]]], device="cpu")
    idx, cnt = losa_mass.select_mask(mass, 0.75)
    assert idx.tolist() == [[[[2, 1, 0]]]]
    assert cnt.tolist() == [[[2]]]


def test_select_mask_threshold_validation_and_boundary():
    mass = torch.rand((1, 1, 2, 7))
    idx, cnt = losa_mass.select_mask(mass, 1.0)
    assert idx.shape[-1] == 7
    assert int(cnt.max()) <= 7
    for bad in (0.0, -0.1, 1.1, 97.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            losa_mass.select_mask(mass, bad)
