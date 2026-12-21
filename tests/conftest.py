# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared test fixtures."""
import pytest
from b16 import flags


@pytest.fixture(autouse=True)
def reset_frozen_flags():
    flags._reset_for_tests()
    yield
    flags._reset_for_tests()
