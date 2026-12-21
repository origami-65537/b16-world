# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Strict parsing helpers for benchmark-local environment variables."""
import os


def env_str(name, default=""):
    return os.environ.get(name, default)


def env_int(name, default, *, minimum=0):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"invalid {name}={raw!r}: expected an integer") from exc
    if value < minimum:
        raise ValueError(f"invalid {name}={raw!r}: expected >= {minimum}")
    return value


def env_float(name, default, *, lo=0.0, hi=1.0):
    raw = os.environ.get(name, default)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"invalid {name}={raw!r}: expected a float") from exc
    if not lo < value <= hi:
        raise ValueError(f"invalid {name}={raw!r}: expected {lo} < value <= {hi}")
    return value


def env_bool(name, default):
    raw = os.environ.get(name, default)
    if raw not in ("0", "1"):
        raise ValueError(f"invalid {name}={raw!r}: expected 0 or 1")
    return raw == "1"


def env_int_list(name, default):
    raw = os.environ.get(name, default)
    try:
        values = [int(x.strip()) for x in raw.split(",")]
    except ValueError as exc:
        raise ValueError(f"invalid {name}={raw!r}: expected comma-separated integers") from exc
    if not values or any(x < 0 for x in values):
        raise ValueError(f"invalid {name}={raw!r}: expected non-negative integers")
    return values
