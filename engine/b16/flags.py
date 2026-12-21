# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Central parser/schema for demo, server, and engine-runtime ``B16_*`` flags.

Benchmark harness flags may still be local while they are being triaged,
but demo/server code must use this module instead of
reading ``os.environ`` directly. Values are strictly validated; there are no
silent aliases or fallback spellings.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from .config import CACHE_FRAMES, CHUNK, SINK_FRAMES

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Flag:
    kind: str
    default: object
    status: str
    owner: str
    description: str
    choices: tuple | None = None
    minimum: object = None
    maximum: object = None
    minimum_exclusive: bool = False


def _flag(kind, default, status, owner, description, choices=None,
          minimum=None, maximum=None, minimum_exclusive=False):
    return Flag(kind, default, status, owner, description, choices,
                minimum, maximum, minimum_exclusive)


ATTENTION_BACKENDS = ("auto", "sdpa", "sage", "tri8")
QUANT_GEMM_SCOPES = ("0", "1", "all", "ffn", "attention")
RENAMED_FLAGS = {
    "B16_FP8": "B16_QUANT_GEMM",
    "B16_FP8_STATIC": "B16_QUANT_GEMM_STATIC",
}
REMOVED_FLAGS = {
    "B16_LOSA_FI_LAYOUT":
        "LoSA always uses the FlashInfer-primary cache layout",
}
COMPILE_MODES = ("0", "1", "default", "reduce-overhead", "max-autotune",
                 "max-autotune-no-cudagraphs")
REFINER_GEMM_MODES = ("auto", "bf16", "int8", "fp8", "fp8-rowwise")
LOSA_MODES = ("0", "dense", "oracle", "online")
PROFILE_NAMES = ("reference", "demo", "demo-losa")

_DEMO_PROFILE = {
    "B16_STEPS": 3,
    "B16_CACHE": CACHE_FRAMES,
    "B16_RING_CACHE": True,
    "B16_SAGE_PREQ": True,
    "B16_SAGE_DIRECT": True,
    "B16_KV_I8": "1",
    "B16_CAPTURE_I8": True,
    "B16_ATTN": "sage",
    "B16_QUANT_GEMM": "1",
    "B16_QUANT_GEMM_STATIC": True,
    "B16_COMPILE": "reduce-overhead",
    "B16_COMPILE_AUX": "1",
}
PROFILE_DEFAULTS = {
    "reference": {},
    "demo": _DEMO_PROFILE,
    "demo-losa": {
        **_DEMO_PROFILE,
        "B16_LOSA": "online",
        "B16_LOSA_START": 6,
        "B16_LOSA_REFRESH_EVERY": 4,
    },
}

FLAGS = {
    "B16_PROFILE": _flag("enum", "reference", "demo", "launcher",
                         "validated runtime profile", PROFILE_NAMES),
    # Demo engine path.
    "B16_ATTN": _flag("enum", "auto", "demo", "engine", "attention backend", ATTENTION_BACKENDS),
    "B16_QUANT_GEMM": _flag("enum", "0", "demo", "engine", "DiT quantized GEMM scope", QUANT_GEMM_SCOPES),
    "B16_QUANT_GEMM_STATIC": _flag("bool", False, "demo", "engine", "use calibrated static scales"),
    "B16_COMPILE": _flag("enum", "0", "demo", "engine", "DiT compile mode", COMPILE_MODES),
    "B16_COMPILE_AUX": _flag("enum", "0", "demo", "engine", "auxiliary compile mode", COMPILE_MODES),
    "B16_STEPS": _flag("int", 4, "demo", "engine", "denoise steps per chunk",
                       minimum=1),
    "B16_CACHE": _flag("int", CACHE_FRAMES, "demo", "engine", "KV cache frames",
                       minimum=1),
    "B16_RING_CACHE": _flag("bool", False, "demo", "engine", "fixed-position ring cache"),
    "B16_SAGE_PREQ": _flag("bool", False, "demo", "engine", "prequantized Sage cache"),
    "B16_SAGE_DIRECT": _flag("bool", True, "debug", "engine", "direct Sage path"),
    "B16_KV_I8": _flag("enum", "auto", "demo", "engine", "compact int8 KV master", ("auto", "0", "1")),
    "B16_CAPTURE_I8": _flag("bool", True, "demo", "engine", "int8 canonical capture"),
    "B16_FFN_GELUQ": _flag("bool", True, "debug", "engine", "fused FFN GELU quantization"),
    "B16_REFINER_GEMM": _flag("enum", "auto", "debug", "engine",
                              "refiner GEMM implementation", REFINER_GEMM_MODES),
    "B16_ROPE_QMASTER": _flag("bool", True, "debug", "engine", "fused RoPE qmaster quantization"),
    "B16_ROPE_TRITON": _flag("bool", True, "debug", "engine", "Triton RoPE implementation"),
    "B16_QK_TRITON": _flag("bool", True, "debug", "engine", "Triton QK/RoPE implementation"),
    "B16_TRITON_MM": _flag("bool", True, "debug", "engine", "Triton grouped GEMM implementation"),
    # Engine runtime/quality-tradeoff controls.
    "B16_KV_FP8EMU": _flag("bool", False, "debug", "engine", "emulate fp8 KV storage"),
    "B16_REFINER_EVERY": _flag("int", 1, "debug", "engine", "refiner interval in chunks",
                               minimum=1),
    "B16_DEBUG_NAN": _flag("bool", False, "debug", "engine", "extra NaN logging"),
    "B16_VRAM_TRIM_GB": _flag("float", 1.25, "demo", "engine", "VRAM trim threshold in GiB",
                              minimum=0.0),
    "B16_AGE_CACHE": _flag("enum", "0", "debug", "engine", "temporal keyframe cache mode", ("0", "timesparse")),
    "B16_REFINER_KEEP_BF16": _flag("bool", False, "debug", "engine", "retain duplicate bf16 refiner weights"),

    # Server-visible LoSA configuration.
    "B16_LOSA": _flag("enum", "0", "demo", "server", "LoSA attention mode", LOSA_MODES),
    "B16_LOSA_START": _flag("int", 0, "demo", "server", "first LoSA chunk",
                            minimum=0),
    "B16_LOSA_MASK": _flag("optional-str", None, "demo", "server", "oracle mask list"),
    "B16_LOSA_MASS_THRESHOLD": _flag("float", 0.975, "demo", "server",
                                     "online attention mass threshold",
                                     minimum=0.0, maximum=1.0,
                                     minimum_exclusive=True),
    "B16_LOSA_REFRESH_EVERY": _flag("int", 4, "demo", "server", "online mask refresh period",
                                    minimum=0),
    # Launcher/checkpoint configuration (consumed by shell scripts and bench paths).
    "B16_CHECKPOINT_ROOT": _flag("str", str(_REPO_ROOT / "checkpoints"),
                             "demo", "launcher", "shared checkpoint root"),
    "B16_PYTHON": _flag("str", str(_REPO_ROOT / ".venv/bin/python"), "demo", "launcher", "Python executable"),

    # Server/application configuration.
    "B16_DEVICE": _flag("str", "cuda", "demo", "server", "torch device"),
    "B16_HOST": _flag("str", "127.0.0.1", "demo", "server", "bind host"),
    "B16_PORT": _flag("int", 8160, "demo", "server", "bind port",
                      minimum=0, maximum=65535),
    "B16_DIT_DIR": _flag("optional-str", None, "demo", "server", "DiT checkpoint directory"),
    "B16_AUX_DIR": _flag("optional-str", None, "demo", "server", "auxiliary checkpoint directory"),
    "B16_T5_ID": _flag("str", "65537k/umt5-xxl-encoder-bf16", "demo", "server", "T5 model id/path"),
    "B16_VAE_ID": _flag("str", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "demo", "server", "VAE model id/path"),
    "B16_VAE_SUBFOLDER": _flag("str", "vae", "demo", "server", "VAE subfolder"),
    "B16_CAL_PROMPT": _flag("str", "a cozy living room", "demo", "server", "calibration prompt"),
    "B16_SERVER_WARMUP_CHUNKS": _flag("optional-int", None, "demo", "server",
                                      "server warmup chunk override", minimum=1),
    "B16_STONEHENGE_PRESET": _flag("optional-str", None, "demo", "server", "Stonehenge preset override"),
    "B16_IMAGE_PRESET": _flag("optional-str", None, "demo", "server", "precomputed custom image preset"),
    "B16_PRESET_DIR": _flag("optional-str", None, "demo", "server", "named custom image preset directory"),
    "B16_CAMERA_TURN_DEG": _flag("float", 3.0, "demo", "server",
                                  "keyboard turn degrees per latent frame",
                                  minimum=0.1, maximum=20.0),
    "B16_MOCK_MS": _flag("float", 800.0, "debug", "server", "mock server artificial delay in ms",
                         minimum=0.0),
}


def _parse(name, value, flag):
    try:
        if flag.kind == "bool":
            if value not in ("0", "1"):
                raise ValueError("expected 0 or 1")
            return value != "0"
        if flag.kind == "int":
            return int(value)
        if flag.kind == "optional-int":
            return None if value is None else int(value)
        if flag.kind == "int-list":
            if not value:
                return ()
            return tuple(int(x.strip()) for x in value.split(","))
        if flag.kind == "float":
            return float(value)
        if flag.kind == "enum":
            if value not in flag.choices:
                raise ValueError(f"expected one of {list(flag.choices)}")
            return value
        if flag.kind in ("str", "optional-str"):
            return value
    except ValueError as exc:
        raise ValueError(f"invalid {name}={value!r}: {exc}") from exc
    raise AssertionError(f"unhandled flag kind {flag.kind}")


def _check_range(name, value, flag):
    if value is None:
        return
    items = value if flag.kind == "int-list" else (value,)
    for item in items:
        if flag.kind == "float" and not math.isfinite(item):
            raise ValueError(f"invalid {name}={value!r}: expected a finite float")
        if flag.minimum is not None:
            too_small = (item <= flag.minimum if flag.minimum_exclusive
                         else item < flag.minimum)
            if too_small:
                op = ">" if flag.minimum_exclusive else ">="
                raise ValueError(
                    f"invalid {name}={value!r}: expected {op} {flag.minimum}")
        if flag.maximum is not None and item > flag.maximum:
            raise ValueError(
                f"invalid {name}={value!r}: expected <= {flag.maximum}")


_VALUES = {}
_SOURCES = {}


def _reject_renamed(name):
    for old, replacement in RENAMED_FLAGS.items():
        if name == replacement and os.environ.get(old) is not None:
            raise ValueError(
                f"{old} was renamed to {replacement}; use {replacement} instead")


def _profile_name():
    flag = FLAGS["B16_PROFILE"]
    value = os.environ.get("B16_PROFILE")
    parsed = flag.default if value is None else _parse("B16_PROFILE", value, flag)
    _check_range("B16_PROFILE", parsed, flag)
    return parsed


def _read(name):
    _reject_renamed(name)
    flag = FLAGS[name]
    value = os.environ.get(name)
    if value is not None:
        parsed = _parse(name, value, flag)
    elif name == "B16_PROFILE":
        parsed = flag.default
    else:
        parsed = PROFILE_DEFAULTS[_profile_name()].get(name, flag.default)
    _check_range(name, parsed, flag)
    return parsed


def _current_source(name):
    if os.environ.get(name) is not None:
        return "environment"
    profile = _profile_name()
    if name != "B16_PROFILE" and name in PROFILE_DEFAULTS[profile]:
        return f"profile:{profile}"
    return "registry-default"


def value_source(name):
    """Return the frozen/effective provenance for ``name`` when available."""
    if name not in FLAGS:
        raise KeyError(f"unregistered runtime flag {name}")
    return _SOURCES.get(name, _current_source(name))


def get(name):
    if name not in FLAGS:
        raise KeyError(f"unregistered runtime flag {name}")
    if name not in _VALUES:
        # Environment variables are process configuration. Freeze each value
        # at first use so chunk N cannot observe a different configuration
        # from chunk 0.
        _VALUES[name] = _read(name)
        _SOURCES[name] = _current_source(name)
    return _VALUES[name]


def _cuda_device(values):
    return values["B16_DEVICE"].split(":", 1)[0] == "cuda"


def _validate_quant_device(values, cuda_device):
    if values["B16_QUANT_GEMM"] != "0" and not cuda_device:
        raise ValueError("B16_QUANT_GEMM requires B16_DEVICE=cuda")


def _validate_ring_geometry(values):
    if not values["B16_RING_CACHE"]:
        return
    local_frames = values["B16_CACHE"] - SINK_FRAMES
    if local_frames < CHUNK or local_frames % CHUNK:
        raise ValueError(
            "B16_RING_CACHE requires the rolling local window to contain "
            f"whole chunks: B16_CACHE={values['B16_CACHE']}, "
            f"sink_frames={SINK_FRAMES}, chunk={CHUNK}")


def _missing_sage_cache_requirements(values):
    missing = []
    if not values["B16_RING_CACHE"]:
        missing.append("B16_RING_CACHE=1")
    if not values["B16_SAGE_PREQ"]:
        missing.append("B16_SAGE_PREQ=1")
    if not values["B16_SAGE_DIRECT"]:
        missing.append("B16_SAGE_DIRECT=1")
    if values["B16_KV_I8"] == "0":
        missing.append("B16_KV_I8!=0")
    return missing


def _validate_age_cache(values, cuda_device):
    if values["B16_AGE_CACHE"] != "timesparse":
        return
    if not cuda_device:
        raise ValueError("B16_AGE_CACHE=timesparse requires B16_DEVICE=cuda")
    missing = _missing_sage_cache_requirements(values)
    if values["B16_ATTN"] in ("sdpa", "tri8"):
        missing.append("B16_ATTN=auto|sage")
    if missing:
        raise ValueError(
            "B16_AGE_CACHE=timesparse requires " + ", ".join(missing))
    if values["B16_CACHE"] != CACHE_FRAMES:
        raise ValueError(
            "B16_AGE_CACHE=timesparse currently requires "
            f"B16_CACHE={CACHE_FRAMES}")


def _validate_losa(values, cuda_device):
    losa = values["B16_LOSA"]
    if losa == "0":
        return
    if not cuda_device:
        raise ValueError("B16_LOSA requires B16_DEVICE=cuda")
    if values["B16_ATTN"] in ("sdpa", "tri8"):
        raise ValueError("B16_LOSA requires B16_ATTN=auto or sage")
    missing = _missing_sage_cache_requirements(values)
    if missing:
        raise ValueError("B16_LOSA requires " + ", ".join(missing))
    if values["B16_AGE_CACHE"] != "0":
        raise ValueError("B16_LOSA requires B16_AGE_CACHE=0")
    if losa == "oracle":
        if not values["B16_LOSA_MASK"]:
            raise ValueError("B16_LOSA=oracle requires B16_LOSA_MASK")
        if values["B16_AGE_CACHE"] != "0":
            raise ValueError("B16_LOSA=oracle requires B16_AGE_CACHE=0")


def validate_compatibility(values):
    """Validate cross-flag constraints that are knowable before model load."""
    cuda_device = _cuda_device(values)
    _validate_quant_device(values, cuda_device)
    _validate_ring_geometry(values)
    _validate_age_cache(values, cuda_device)
    _validate_losa(values, cuda_device)


def validate_all(*, check_compatibility=True):
    """Validate every registered flag and freeze the complete configuration."""
    for replacement in RENAMED_FLAGS.values():
        _reject_renamed(replacement)
    for removed, message in REMOVED_FLAGS.items():
        if os.environ.get(removed) is not None:
            raise ValueError(f"{removed} was removed: {message}")
    values = {name: _read(name) for name in sorted(FLAGS)}
    if check_compatibility:
        validate_compatibility(values)
    _VALUES.clear()
    _VALUES.update(values)
    _SOURCES.clear()
    _SOURCES.update({name: _current_source(name) for name in sorted(FLAGS)})
    return dict(values)


def validate_effective(overrides):
    """Validate compatibility after caller-specific effective-value overrides.

    Benchmark harnesses may deliberately override a few registry values when
    constructing a config (for example graph-compile attention fallback or an
    eager fixed cache length). Compatibility is checked against the values the
    pipeline will actually receive, and those effective values/provenance are
    frozen for the rest of the process rather than only the raw environment.
    """
    for name in overrides:
        if name not in FLAGS:
            raise KeyError(f"unregistered runtime flag {name}")
    values = validate_all(check_compatibility=False)
    values.update(overrides)
    validate_compatibility(values)
    _VALUES.clear()
    _VALUES.update(values)
    for name in overrides:
        _SOURCES[name] = "harness-override"
    return dict(values)


def _reset_for_tests():
    _VALUES.clear()
    _SOURCES.clear()


def bool_(name):
    return bool(get(name))


def int_(name):
    value = get(name)
    return None if value is None else int(value)


def float_(name):
    return float(get(name))


def enum(name):
    return str(get(name))


def str_(name):
    value = get(name)
    return None if value is None else str(value)


def choices(name):
    return FLAGS[name].choices


def snapshot():
    return {name: get(name) for name in sorted(FLAGS)}


def effective_snapshot():
    """Frozen effective configuration plus the layer that supplied each value."""
    values = snapshot()
    return {
        "profile": get("B16_PROFILE"),
        "values": values,
        "sources": {name: value_source(name) for name in sorted(FLAGS)},
    }


def resolve_effective(overrides=None):
    """Validate, freeze, and return the complete effective configuration."""
    values = validate_effective(overrides or {})
    return {
        "profile": values["B16_PROFILE"],
        "values": values,
        "sources": {name: value_source(name) for name in sorted(FLAGS)},
    }
