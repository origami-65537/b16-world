# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Central demo/server flag schema tests."""
from pathlib import Path

import pytest
from b16 import flags


def test_bool_is_strict(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    assert flags.bool_("B16_RING_CACHE") is True
    flags._reset_for_tests()
    monkeypatch.setenv("B16_RING_CACHE", "yes")
    with pytest.raises(ValueError, match="B16_RING_CACHE"):
        flags.bool_("B16_RING_CACHE")


def test_enum_is_strict(monkeypatch):
    monkeypatch.setenv("B16_ATTN", "sage")
    assert flags.enum("B16_ATTN") == "sage"
    flags._reset_for_tests()
    monkeypatch.setenv("B16_ATTN", "sage3")
    with pytest.raises(ValueError, match="B16_ATTN"):
        flags.enum("B16_ATTN")


def test_compile_mode_is_strict(monkeypatch):
    monkeypatch.setenv("B16_COMPILE", "reduce-overhead")
    assert flags.enum("B16_COMPILE") == "reduce-overhead"
    flags._reset_for_tests()
    monkeypatch.setenv("B16_COMPILE", "sometimes")
    with pytest.raises(ValueError, match="B16_COMPILE"):
        flags.enum("B16_COMPILE")


def test_optional_server_override(monkeypatch):
    monkeypatch.delenv("B16_SERVER_WARMUP_CHUNKS", raising=False)
    assert flags.get("B16_SERVER_WARMUP_CHUNKS") is None
    flags._reset_for_tests()
    monkeypatch.setenv("B16_SERVER_WARMUP_CHUNKS", "10")
    assert flags.int_("B16_SERVER_WARMUP_CHUNKS") == 10


def test_snapshot_uses_defaults():
    snap = flags.snapshot()
    assert snap["B16_ATTN"] == "auto"
    assert snap["B16_REFINER_GEMM"] == "auto"
    assert snap["B16_CACHE"] == 18


def test_demo_modules_do_not_bypass_registry():
    roots = [Path("engine/b16"), Path("app/b16_app")]
    hits = []
    for root in roots:
        for path in root.glob("*.py"):
            if path.name == "flags.py":
                continue
            for lineno, line in enumerate(path.read_text().splitlines(), 1):
                if "os.environ" not in line:
                    continue
                if any(name in line for name in flags.FLAGS):
                    hits.append(f"{path}:{lineno}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_validate_all_freezes_configuration(monkeypatch):
    monkeypatch.setenv("B16_CACHE", "18")
    snap = flags.validate_all()
    assert snap["B16_CACHE"] == 18
    monkeypatch.setenv("B16_CACHE", "14")
    assert flags.int_("B16_CACHE") == 18
    assert flags.snapshot()["B16_CACHE"] == 18


@pytest.mark.parametrize(("name", "value"), [
    ("B16_STEPS", "0"),
    ("B16_REFINER_EVERY", "0"),
    ("B16_VRAM_TRIM_GB", "nan"),
    ("B16_LOSA_START", "-1"),
    ("B16_LOSA_MASS_THRESHOLD", "0"),
    ("B16_LOSA_MASS_THRESHOLD", "1.5"),
    ("B16_LOSA_REFRESH_EVERY", "-1"),
    ("B16_SERVER_WARMUP_CHUNKS", "0"),
    ("B16_PORT", "65536"),
    ("B16_MOCK_MS", "-1"),
])
def test_numeric_ranges_are_validated(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        flags.get(name)


def _valid_losa_env(monkeypatch):
    for name, value in {
        "B16_LOSA": "online",
        "B16_ATTN": "sage",
        "B16_RING_CACHE": "1",
        "B16_SAGE_PREQ": "1",
        "B16_SAGE_DIRECT": "1",
        "B16_KV_I8": "1",
        "B16_AGE_CACHE": "0",
    }.items():
        monkeypatch.setenv(name, value)


def test_valid_losa_combination_passes(monkeypatch):
    _valid_losa_env(monkeypatch)
    assert flags.validate_all()["B16_LOSA"] == "online"


def test_quant_gemm_requires_cuda_device(monkeypatch):
    monkeypatch.setenv("B16_QUANT_GEMM", "1")
    monkeypatch.setenv("B16_DEVICE", "cpu")
    with pytest.raises(ValueError, match="B16_QUANT_GEMM"):
        flags.validate_all()


@pytest.mark.parametrize(("old", "replacement"), [
    ("B16_FP8", "B16_QUANT_GEMM"),
    ("B16_FP8_STATIC", "B16_QUANT_GEMM_STATIC"),
])
def test_renamed_quant_gemm_flags_fail_explicitly(monkeypatch, old, replacement):
    monkeypatch.setenv(old, "1")
    with pytest.raises(ValueError, match=old):
        flags.validate_all()


def test_removed_losa_layout_flag_fails_explicitly(monkeypatch):
    monkeypatch.setenv("B16_LOSA_FI_LAYOUT", "0")
    with pytest.raises(ValueError, match="B16_LOSA_FI_LAYOUT"):
        flags.validate_all()


@pytest.mark.parametrize(("overrides", "message"), [
    ({"B16_DEVICE": "cpu"}, "B16_DEVICE"),
    ({"B16_ATTN": "sdpa"}, "B16_ATTN"),
    ({"B16_ATTN": "tri8"}, "B16_ATTN"),
    ({"B16_RING_CACHE": "0"}, "B16_RING_CACHE"),
    ({"B16_SAGE_PREQ": "0"}, "B16_SAGE_PREQ"),
    ({"B16_SAGE_DIRECT": "0"}, "B16_SAGE_DIRECT"),
    ({"B16_KV_I8": "0"}, "B16_KV_I8"),
    ({"B16_AGE_CACHE": "timesparse"}, "B16_AGE_CACHE"),
])
def test_invalid_losa_combinations_fail_fast(monkeypatch, overrides, message):
    _valid_losa_env(monkeypatch)
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        flags.validate_all()


def test_oracle_losa_requires_mask_and_dense_layout(monkeypatch):
    _valid_losa_env(monkeypatch)
    monkeypatch.setenv("B16_LOSA", "oracle")
    monkeypatch.delenv("B16_LOSA_MASK", raising=False)
    with pytest.raises(ValueError, match="B16_LOSA_MASK"):
        flags.validate_all()

    monkeypatch.setenv("B16_LOSA_MASK", "mask.pt")
    monkeypatch.setenv("B16_AGE_CACHE", "timesparse")
    with pytest.raises(ValueError, match="B16_AGE_CACHE"):
        flags.validate_all()




def _valid_agecache_env(monkeypatch):
    for name, value in {
        "B16_AGE_CACHE": "timesparse",
        "B16_ATTN": "sage",
        "B16_RING_CACHE": "1",
        "B16_SAGE_PREQ": "1",
        "B16_SAGE_DIRECT": "1",
        "B16_KV_I8": "1",
        "B16_CACHE": "18",
    }.items():
        monkeypatch.setenv(name, value)


def test_valid_timesparse_agecache_combination_passes(monkeypatch):
    _valid_agecache_env(monkeypatch)
    assert flags.validate_all()["B16_AGE_CACHE"] == "timesparse"


@pytest.mark.parametrize(("overrides", "message"), [
    ({"B16_DEVICE": "cpu"}, "B16_DEVICE"),
    ({"B16_ATTN": "sdpa"}, "B16_ATTN"),
    ({"B16_RING_CACHE": "0"}, "B16_RING_CACHE"),
    ({"B16_SAGE_PREQ": "0"}, "B16_SAGE_PREQ"),
    ({"B16_SAGE_DIRECT": "0"}, "B16_SAGE_DIRECT"),
    ({"B16_KV_I8": "0"}, "B16_KV_I8"),
    ({"B16_CACHE": "14"}, "B16_CACHE"),
])
def test_invalid_timesparse_agecache_combinations_fail_fast(
        monkeypatch, overrides, message):
    _valid_agecache_env(monkeypatch)
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        flags.validate_all()


def test_ring_cache_rejects_non_chunk_aligned_window(monkeypatch):
    monkeypatch.setenv("B16_RING_CACHE", "1")
    monkeypatch.setenv("B16_CACHE", "17")
    with pytest.raises(ValueError, match="B16_RING_CACHE"):
        flags.validate_all()


def test_port_zero_is_valid_autoport(monkeypatch):
    monkeypatch.setenv("B16_PORT", "0")
    assert flags.int_("B16_PORT") == 0


def test_mock_validation_skips_gpu_compatibility(monkeypatch):
    monkeypatch.setenv("B16_DEVICE", "cpu")
    monkeypatch.setenv("B16_QUANT_GEMM", "1")
    with pytest.raises(ValueError, match="B16_QUANT_GEMM"):
        flags.validate_all()
    assert flags.validate_all(check_compatibility=False)["B16_DEVICE"] == "cpu"


def test_demo_losa_profile_resolves_validated_bundle(monkeypatch):
    monkeypatch.setenv("B16_PROFILE", "demo-losa")
    snap = flags.validate_all()
    assert snap["B16_STEPS"] == 3
    assert snap["B16_ATTN"] == "sage"
    assert snap["B16_COMPILE"] == "reduce-overhead"
    assert snap["B16_RING_CACHE"] is True
    assert snap["B16_SAGE_PREQ"] is True
    assert snap["B16_KV_I8"] == "1"
    assert snap["B16_QUANT_GEMM"] == "1"
    assert snap["B16_LOSA"] == "online"
    assert snap["B16_LOSA_START"] == 6


def test_environment_overrides_profile_and_sources_are_tracked(monkeypatch):
    monkeypatch.setenv("B16_PROFILE", "demo-losa")
    monkeypatch.setenv("B16_LOSA", "0")
    snap = flags.validate_all()
    assert snap["B16_LOSA"] == "0"
    assert snap["B16_RING_CACHE"] is True
    effective = flags.effective_snapshot()
    assert effective["profile"] == "demo-losa"
    assert effective["sources"]["B16_PROFILE"] == "environment"
    assert effective["sources"]["B16_LOSA"] == "environment"
    assert effective["sources"]["B16_RING_CACHE"] == "profile:demo-losa"
    assert effective["sources"]["B16_HOST"] == "registry-default"


def test_explicit_invalid_override_still_fails_profile_validation(monkeypatch):
    monkeypatch.setenv("B16_PROFILE", "demo-losa")
    monkeypatch.setenv("B16_ATTN", "tri8")
    with pytest.raises(ValueError, match="B16_LOSA"):
        flags.validate_all()


def test_invalid_profile_name_fails(monkeypatch):
    monkeypatch.setenv("B16_PROFILE", "fastest")
    with pytest.raises(ValueError, match="B16_PROFILE"):
        flags.validate_all()


def test_server_bind_defaults_to_loopback(monkeypatch):
    monkeypatch.delenv("B16_HOST", raising=False)
    flags._reset_for_tests()
    assert flags.str_("B16_HOST") == "127.0.0.1"
    flags._reset_for_tests()


def test_validate_effective_freezes_override_and_provenance(monkeypatch):
    monkeypatch.setenv("B16_COMPILE", "reduce-overhead")
    monkeypatch.delenv("B16_ATTN", raising=False)
    flags._reset_for_tests()
    values = flags.validate_effective({"B16_ATTN": "tri8"})
    assert values["B16_ATTN"] == "tri8"
    assert flags.enum("B16_ATTN") == "tri8"
    assert flags.value_source("B16_ATTN") == "harness-override"
    resolved = flags.effective_snapshot()
    assert resolved["sources"]["B16_COMPILE"] == "environment"
    assert resolved["sources"]["B16_ATTN"] == "harness-override"
    flags._reset_for_tests()


def test_resolve_effective_returns_complete_snapshot(monkeypatch):
    monkeypatch.setenv("B16_PROFILE", "demo")
    flags._reset_for_tests()
    resolved = flags.resolve_effective()
    assert resolved["profile"] == "demo"
    assert resolved["values"]["B16_STEPS"] == 3
    assert resolved["sources"]["B16_STEPS"] == "profile:demo"
    assert resolved["sources"]["B16_HOST"] == "registry-default"
    flags._reset_for_tests()
