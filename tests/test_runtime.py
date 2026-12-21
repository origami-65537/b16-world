# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared runtime assembly helper tests."""
from b16.runtime import (
    compile_warmup_chunks,
    needs_sage_vscale_calibration,
    quant_gemm_calibration,
    static_scale_calibration,
    torch_compile_mode,
    validate_sage_vscale_calibration,
)


def test_torch_compile_mode_spelling():
    assert torch_compile_mode("0") == "0"
    assert torch_compile_mode("1") is None
    assert torch_compile_mode("reduce-overhead") == "reduce-overhead"


def test_compile_warmup_covers_ring_and_losa_reuse():
    assert compile_warmup_chunks(
        18, 4, 6, losa_mode="0", losa_start=0) == 6
    assert compile_warmup_chunks(
        18, 4, 6, losa_mode="online", losa_start=6) == 10
    assert compile_warmup_chunks(
        18, 4, 6, losa_mode="online", losa_start=6, override=12) == 12


def test_quant_calibration_restores_state_on_error(monkeypatch):
    import pytest

    calls = []
    monkeypatch.setattr("b16.fp8.set_quant_gemm_calibrate",
                        lambda dit, enabled: calls.append((dit, enabled)))
    dit = object()
    with pytest.raises(RuntimeError, match="calibration failed"):
        with quant_gemm_calibration(dit):
            raise RuntimeError("calibration failed")
    assert calls == [(dit, True), (dit, False)]


def test_static_scale_calibration_composes_independent_phases(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "b16.fp8.set_quant_gemm_calibrate",
        lambda dit, enabled: calls.append(("quant", enabled)))
    monkeypatch.setattr(
        "b16.fp8.set_sage_vscale_calibrate",
        lambda dit, enabled: calls.append(("sage", enabled)))

    with static_scale_calibration(object(), quant_gemm=True, sage_vscale=True):
        pass

    assert calls == [
        ("quant", True), ("sage", True), ("sage", False), ("quant", False)]


def test_sage_vscale_calibration_tracks_preq_fast_path(monkeypatch):
    from b16 import flags

    monkeypatch.setenv("B16_SAGE_PREQ", "1")
    monkeypatch.setenv("B16_SAGE_DIRECT", "1")
    assert needs_sage_vscale_calibration("auto")
    assert needs_sage_vscale_calibration("sage")
    assert not needs_sage_vscale_calibration("sdpa")
    assert not needs_sage_vscale_calibration("tri8")

    monkeypatch.setenv("B16_SAGE_DIRECT", "0")
    flags._reset_for_tests()
    assert not needs_sage_vscale_calibration("sage")

    monkeypatch.setenv("B16_SAGE_DIRECT", "1")
    monkeypatch.setenv("B16_SAGE_PREQ", "0")
    flags._reset_for_tests()
    assert not needs_sage_vscale_calibration("sage")


def test_sage_vscale_calibration_validation_reports_missing_blocks():
    from types import SimpleNamespace

    import pytest

    def block(value):
        return SimpleNamespace(
            self_attn=SimpleNamespace(
                sage_vscale=SimpleNamespace(value=value)))

    with pytest.raises(RuntimeError, match="blocks \\[0, 2\\]"):
        validate_sage_vscale_calibration(SimpleNamespace(
            blocks=[block(None), block(object()), block(None)]))
    validate_sage_vscale_calibration(SimpleNamespace(
        blocks=[block(object()), block(object())]))
