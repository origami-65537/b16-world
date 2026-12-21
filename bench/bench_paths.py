# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared filesystem defaults for benchmark harnesses.

Defaults follow docs/INSTALL.md: checkpoints live in the repository's
checkpoints/ directory, the compact benchmark fixture in bench/, and generated
outputs in the gitignored outputs/ directory. Environment variables always
override these defaults.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOT = Path(os.environ.get("B16_CHECKPOINT_ROOT", ROOT / "checkpoints"))

DEFAULT_DIT = str(CHECKPOINT_ROOT / "lingbot-world-v2-1.3b-causal-fast/transformers")
DEFAULT_AUX = str(CHECKPOINT_ROOT / "lingbot-1.3b")
DEFAULT_IO = str(ROOT / "bench" / "stonehenge_preset.pt.xz")


def env_path(env_name, default):
    return os.environ.get(env_name, default)


def input_path(env_name="B16_IO", default=DEFAULT_IO):
    return os.environ.get(env_name, default)


def output_path(env_name, filename):
    path = Path(os.environ.get(env_name, str(ROOT / "outputs" / filename)))
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)
