# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Shared benchmark harness configuration tests."""
import contextlib
import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def _harness():
    path = Path(__file__).resolve().parents[1] / "bench" / "harness.py"
    spec = importlib.util.spec_from_file_location("bench_harness", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_config_uses_demo_defaults():
    harness = _harness()
    cfg = harness.HarnessConfig.from_env()
    assert cfg.compile_mode == "0"
    assert cfg.compile_aux == "0"
    assert cfg.attn == "auto"
    assert cfg.cross_attn is None
    assert cfg.quant_gemm == "0"
    assert cfg.steps == 4
    assert cfg.cache == 18
    assert cfg.chunks == 10
    assert cfg.warmup == 2
    assert cfg.refiner_group == 5
    assert cfg.step_indices is None


def test_eager_config_is_parity_baseline(monkeypatch):
    harness = _harness()
    monkeypatch.setenv("B16_COMPILE", "reduce-overhead")
    monkeypatch.setenv("B16_QUANT_GEMM", "1")
    monkeypatch.setenv("B16_STEPS", "2")
    cfg = harness.HarnessConfig.eager(
        dit_dir="dit", aux_dir="aux", device="cuda:1", chunks=3)
    assert cfg.compile_mode == "0"
    assert cfg.compile_aux == "0"
    assert cfg.quant_gemm == "0"
    assert cfg.steps == 4
    assert cfg.cache == 18
    assert cfg.device == "cuda:1"
    assert cfg.chunks == 3


def test_graph_compile_default_attention_is_tri8(monkeypatch):
    harness = _harness()
    monkeypatch.setenv("B16_COMPILE", "reduce-overhead")
    assert harness.HarnessConfig.from_env().attn == "tri8"


def test_explicit_attention_wins_over_graph_default(monkeypatch):
    harness = _harness()
    monkeypatch.setenv("B16_COMPILE", "reduce-overhead")
    monkeypatch.setenv("B16_ATTN", "sage")
    assert harness.HarnessConfig.from_env().attn == "sage"


def test_cross_attention_is_strict(monkeypatch):
    harness = _harness()
    monkeypatch.setenv("B16_CROSS_ATTN", "sdpa")
    assert harness.HarnessConfig.from_env().cross_attn == "sdpa"
    monkeypatch.setenv("B16_CROSS_ATTN", "sage3")
    with pytest.raises(ValueError, match="B16_CROSS_ATTN"):
        harness.HarnessConfig.from_env()


def test_harness_counts_are_strict(monkeypatch):
    harness = _harness()
    monkeypatch.setenv("B16_CHUNKS", "0")
    with pytest.raises(ValueError, match="B16_CHUNKS"):
        harness.HarnessConfig.from_env()


def test_step_indices_parse_as_tuple(monkeypatch):
    harness = _harness()
    monkeypatch.setenv("B16_STEP_IDX", "0,2")
    assert harness.HarnessConfig.from_env().step_indices == (0, 2)
    monkeypatch.setenv("B16_STEP_IDX", "0,-1")
    with pytest.raises(ValueError, match="B16_STEP_IDX"):
        harness.HarnessConfig.from_env()


def test_explicit_cuda_index_becomes_current_device(monkeypatch):
    harness = _harness()
    selected = []
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    assert str(harness.select_device("cuda:1")) == "cuda:1"
    assert selected == [1]
    harness.select_device("cuda")
    harness.select_device("cpu")
    assert selected == [1]


def test_torch_compile_mode_spelling():
    harness = _harness()
    assert harness.torch_compile_mode("1") is None
    assert harness.torch_compile_mode("reduce-overhead") == "reduce-overhead"


def test_migrated_benchmarks_use_shared_pipeline_builder():
    bench = Path(__file__).resolve().parents[1] / "bench"
    migrated = [
        "profile_b16.py", "quality.py", "render_mp4.py", "vram.py",
        "make_losa_phase_masks.py",
    ]
    for name in migrated:
        text = (bench / name).read_text()
        assert "build_pipeline" in text, name
        assert "from b16.load import" not in text, name
        for duplicated in ("_LazyRefiner", "StreamingDecoder", "set_calibrate"):
            assert duplicated not in text, f"{name}: {duplicated}"



def test_configure_dynamo_cache_limit_raises_default_only(monkeypatch):
    import torch
    from b16.dynamo_config import configure_dynamo_cache_limit

    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    configure_dynamo_cache_limit()
    assert torch._dynamo.config.cache_size_limit == 128
    torch._dynamo.config.cache_size_limit = 256
    configure_dynamo_cache_limit()
    assert torch._dynamo.config.cache_size_limit == 256


def _losa_mask_harness():
    path = Path(__file__).resolve().parents[1] / "bench" / "make_losa_phase_masks.py"
    spec = importlib.util.spec_from_file_location("make_losa_phase_masks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_losa_mask_quant_scope_defaults_and_rejects_legacy_name(monkeypatch):
    module = _losa_mask_harness()
    monkeypatch.delenv("B16_QUANT_GEMM", raising=False)
    assert module._quant_gemm_scope() == "1"
    module.flags._reset_for_tests()
    monkeypatch.setenv("B16_QUANT_GEMM", "attention")
    assert module._quant_gemm_scope() == "attention"
    module.flags._reset_for_tests()
    monkeypatch.delenv("B16_QUANT_GEMM")
    monkeypatch.setenv("B16_FP8", "0")
    with pytest.raises(ValueError, match="B16_FP8"):
        module._quant_gemm_scope()


@pytest.mark.parametrize("chunks", [1, 2])
def test_preq_calibration_runs_without_quant_gemm(monkeypatch, chunks):
    harness = _harness()
    monkeypatch.setenv("B16_SAGE_PREQ", "1")
    monkeypatch.setenv("B16_SAGE_DIRECT", "1")
    cfg = harness.HarnessConfig.eager(
        dit_dir="dit", aux_dir="aux", device="cpu", chunks=2)

    steps = []

    class FakePipeline:
        def __init__(self, dit, **kwargs):
            assert dit == "dit-object"
            assert kwargs["steps"] == cfg.steps
            self.num_chunks = chunks

        def start(self, cond, ctx, *, seed):
            assert seed == 0

        def step(self, ray):
            steps.append(ray)

    captured = {}

    def fake_calibration(dit, **kwargs):
        captured.update(kwargs)
        return contextlib.nullcontext()

    validated = []
    monkeypatch.setattr("b16.pipeline.Pipeline", FakePipeline)
    monkeypatch.setattr("b16.runtime.static_scale_calibration", fake_calibration)
    monkeypatch.setattr("b16.runtime.validate_sage_vscale_calibration",
                        validated.append)
    rays = [torch.zeros(1) for _ in range(chunks)]
    harness.calibrate_static_scales("dit-object", cfg, "cond", "ctx", rays)

    assert captured == {"quant_gemm": False, "sage_vscale": True}
    assert validated == ["dit-object"]
    assert len(steps) == chunks


def test_build_pipeline_validates_registry_before_model_load(monkeypatch):
    harness = _harness()
    cfg = harness.HarnessConfig.eager(
        dit_dir="missing-dit", aux_dir="missing-aux", device="cpu", chunks=1)

    def fail_validation(_overrides):
        raise RuntimeError("validation sentinel")

    monkeypatch.setattr(harness.flags, "validate_effective", fail_validation)
    with pytest.raises(RuntimeError, match="validation sentinel"):
        harness.build_pipeline(cfg, None, None, None)


def test_validation_uses_graph_attention_override(monkeypatch):
    harness = _harness()
    for name, value in {
        "B16_COMPILE": "reduce-overhead",
        "B16_LOSA": "online",
        "B16_RING_CACHE": "1",
        "B16_SAGE_PREQ": "1",
        "B16_SAGE_DIRECT": "1",
        "B16_KV_I8": "1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("B16_ATTN", raising=False)
    cfg = harness.HarnessConfig.from_env()
    assert cfg.attn == "tri8"
    with pytest.raises(ValueError, match="B16_LOSA"):
        harness.validate_flags_for_config(cfg)


def test_validation_uses_eager_fixed_cache_length(monkeypatch):
    harness = _harness()
    monkeypatch.setenv("B16_RING_CACHE", "1")
    monkeypatch.setenv("B16_CACHE", "17")
    cfg = harness.HarnessConfig.eager(
        dit_dir="dit", aux_dir="aux", device="cpu", chunks=1)
    assert cfg.cache == 18
    harness.validate_flags_for_config(cfg)


def test_profile_attention_is_not_replaced_by_graph_fallback(monkeypatch):
    harness = _harness()
    module = harness
    monkeypatch.setenv("B16_PROFILE", "demo")
    monkeypatch.delenv("B16_ATTN", raising=False)
    module.flags._reset_for_tests()
    cfg = module.HarnessConfig.from_env()
    assert cfg.compile_mode == "reduce-overhead"
    assert cfg.attn == "sage"
    module.flags._reset_for_tests()


def test_default_fixture_generates_stonehenge_rays():
    from dataclasses import replace

    harness = _harness()
    cfg = replace(
        harness.HarnessConfig.eager(
            dit_dir="dit", aux_dir="aux", device="cpu", chunks=1),
        io=str(Path(__file__).resolve().parents[1] / "bench" / "stonehenge_preset.pt.xz"))
    data, cond, ctx, rays = harness.load_fixture(cfg)
    assert "rays" not in data
    assert data["frames"] == 560
    assert tuple(cond.shape) == (20, 140, 58, 104)
    assert tuple(ctx.shape) == (512, 4096)
    assert len(rays) == 35
    assert tuple(rays[0].shape) == (1, 384, 4, 58, 104)
    assert rays[0].dtype == torch.bfloat16
    assert torch.isfinite(rays[0].float()).all()
