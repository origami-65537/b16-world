# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Validation for benchmark-local environment parsing."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from bench_env import env_int  # noqa: E402


def test_env_int_empty_is_rejected(monkeypatch):
    monkeypatch.setenv("B16_TEST_INT", "")
    with pytest.raises(ValueError, match="invalid B16_TEST_INT"):
        env_int("B16_TEST_INT", 3)


def test_env_int_missing_uses_default(monkeypatch):
    monkeypatch.delenv("B16_TEST_INT", raising=False)
    assert env_int("B16_TEST_INT", 3) == 3
