import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from b16_app.make_preset import (  # noqa: E402
    default_t5_id,
    extend_condition,
    prepare_image,
    rounded_latents,
    save_preset,
)
from b16_app.make_preset import (
    main as make_preset_main,
)
from b16_app.server import Session, _load_torch_file, _preset_condition  # noqa: E402


def test_rounded_latents_requires_complete_chunk():
    assert rounded_latents(512) == 128
    assert rounded_latents(17) == 4
    with pytest.raises(ValueError):
        rounded_latents(1)
    with pytest.raises(ValueError, match="maximum is 1024"):
        rounded_latents(4800)


def test_prepare_image_center_crops_to_demo_aspect():
    import PIL.Image

    image = PIL.Image.new("RGB", (1000, 500), "white")
    prepared = prepare_image(image)
    assert prepared.height == 500
    assert prepared.width == round(500 * (832 / 464))


def test_preset_roundtrip_and_padding(tmp_path):
    cond = torch.ones(20, 8, 58, 104)
    ctx = torch.ones(512, 4096, dtype=torch.bfloat16)
    path = save_preset(tmp_path / "nested" / "preset.pt.xz",
                       {"cond": cond, "ctx": ctx})
    loaded = _load_torch_file(path)
    assert torch.equal(loaded["cond"], cond)

    got_cond, got_ctx = _preset_condition(path, 4, "cpu")
    assert got_cond.shape == (20, 4, 58, 104)
    assert torch.equal(got_cond, cond[:, :4])
    assert torch.equal(got_ctx, ctx)

    got_cond, _ = _preset_condition(path, 12, "cpu")
    assert got_cond.shape == (20, 12, 58, 104)
    assert torch.equal(got_cond[:, :8], cond)
    assert got_cond[:, 8:].eq(0).all()



def test_extend_condition_repeats_converged_black_latent():
    cond = torch.zeros(20, 32, 2, 3)
    cond[:4, 0] = 1
    cond[4:] = torch.randn(16, 32, 2, 3)
    extended = extend_condition(cond, 40)
    assert extended.shape == (20, 40, 2, 3)
    assert torch.equal(extended[:, :32], cond)
    assert extended[:4, 32:].eq(0).all()
    assert torch.equal(extended[4:, 32:], cond[4:, 31:32].repeat(1, 8, 1, 1))
    with pytest.raises(ValueError, match="at least 32"):
        extend_condition(cond[:, :8], 12)


def test_session_uses_custom_image_preset(tmp_path, monkeypatch):
    path = save_preset(tmp_path / "preset.pt.xz", {
        "cond": torch.ones(20, 8, 58, 104),
        "ctx": torch.ones(512, 4096, dtype=torch.bfloat16),
        "latents": 8,
    })

    import b16_app.server as server

    def fake_str(name):
        if name == "B16_IMAGE_PRESET":
            return str(path)
        return None

    monkeypatch.setattr(server.flags, "str_", fake_str)

    class Pipe:
        chunk = 4
        refiner = object()

        def start(self, cond, ctx, seed):
            self.cond, self.ctx, self.seed = cond, ctx, seed

    pipe = Pipe()
    session = Session(pipe, t5=None, vae=None, device="cpu")
    session.start("preset:custom", frames=17, seed=7)
    assert pipe.cond.shape == (20, 8, 58, 104)  # preset length wins over browser frames
    assert torch.equal(pipe.cond, torch.ones(20, 8, 58, 104))
    assert pipe.ctx.shape == (512, 4096)
    assert pipe.seed == 7



def test_default_t5_id_prefers_prepared_checkpoint(tmp_path):
    prepared = tmp_path / "umt5-xxl-bf16-hf"
    prepared.mkdir()
    values = {"B16_T5_ID": "65537k/umt5-xxl-encoder-bf16", "B16_CHECKPOINT_ROOT": str(tmp_path)}
    assert default_t5_id(values, {"B16_T5_ID": "registry-default"}) == str(prepared)
    assert default_t5_id(values, {"B16_T5_ID": "environment"}) == "65537k/umt5-xxl-encoder-bf16"
    prepared.rmdir()
    assert default_t5_id(values, {"B16_T5_ID": "registry-default"}) == "65537k/umt5-xxl-encoder-bf16"



def test_session_uses_named_image_preset(tmp_path, monkeypatch):
    preset_dir = tmp_path / "presets"
    save_preset(preset_dir / "GreatWall.pt.xz", {
        "cond": torch.full((20, 8, 58, 104), 2.0),
        "ctx": torch.ones(512, 4096, dtype=torch.bfloat16),
        "latents": 8,
    })

    import b16_app.server as server

    def fake_str(name):
        if name == "B16_PRESET_DIR":
            return str(preset_dir)
        return None

    monkeypatch.setattr(server.flags, "str_", fake_str)

    class Pipe:
        chunk = 4
        refiner = object()

        def start(self, cond, ctx, seed):
            self.cond, self.ctx, self.seed = cond, ctx, seed

    pipe = Pipe()
    session = Session(pipe, t5=None, vae=None, device="cpu")
    session.start("preset:GreatWall", frames=17, seed=7)
    assert pipe.cond.shape == (20, 8, 58, 104)
    assert pipe.cond.eq(2).all()
    assert pipe.seed == 7

    with pytest.raises(ValueError, match="letters"):
        session.start("preset:../outside", frames=17)


def test_named_preset_missing_file_error(tmp_path, monkeypatch):
    import b16_app.server as server
    monkeypatch.setattr(server.flags, "str_", lambda name: str(tmp_path) if name == "B16_PRESET_DIR" else None)
    with pytest.raises(FileNotFoundError, match="named preset 'missing'"):
        server._named_preset_path("missing")


def test_packaged_named_presets_resolve(monkeypatch):
    import b16_app.server as server
    monkeypatch.setattr(server.flags, "str_", lambda name: None)
    for name in ("greatwall",):
        path = server._named_preset_path(name)
        assert path.endswith(f"presets/{name}.pt.xz")
        assert "b16_app" in path


def test_stonehenge_preset_does_not_fall_through_to_named_presets(tmp_path, monkeypatch):
    path = save_preset(tmp_path / "stonehenge.pt.xz", {
        "cond": torch.full((20, 8, 58, 104), 3.0),
        "ctx": torch.ones(512, 4096, dtype=torch.bfloat16),
        "latents": 8,
    })

    import b16_app.server as server
    monkeypatch.setattr(server.flags, "str_",
                        lambda name: str(path) if name == "B16_STONEHENGE_PRESET" else None)

    class Pipe:
        chunk = 4
        refiner = object()

        def start(self, cond, ctx, seed):
            self.cond, self.ctx, self.seed = cond, ctx, seed

    pipe = Pipe()
    session = Session(pipe, t5=None, vae=None, device="cpu")
    session.start("preset:stonehenge", frames=17, seed=7)
    assert pipe.cond.shape == (20, 4, 58, 104)
    assert pipe.cond.eq(3).all()

def test_extend_without_frames_preserves_source_length(tmp_path):
    src = save_preset(tmp_path / "src.pt.xz", {
        "cond": torch.zeros(20, 240, 2, 3),
        "ctx": torch.ones(512, 4096, dtype=torch.bfloat16),
        "frames": 960,
        "latents": 240,
    })
    out = tmp_path / "out.pt.xz"
    make_preset_main(["--extend", str(src), "--output", str(out)])
    loaded = _load_torch_file(out)
    assert loaded["frames"] == 960
    assert loaded["latents"] == 240
    assert loaded["cond"].shape[1] == 240


def test_empty_prompt_is_an_explicit_prompt(tmp_path, monkeypatch):
    import b16_app.make_preset as mp
    seen = {}

    def fake_build(image, prompt, frames, device, t5_id, vae_id, vae_subfolder):
        seen.update(prompt=prompt, frames=frames)
        return {"cond": torch.zeros(20, 4, 58, 104), "ctx": torch.ones(512, 4096),
                "frames": frames, "latents": 4}

    monkeypatch.setattr(mp, "build_preset", fake_build)
    make_preset_main([str(tmp_path / "image.jpg"), "--prompt", "",
                      "--output", str(tmp_path / "out.pt.xz")])
    assert seen == {"prompt": "", "frames": 512}


def test_load_torch_file_uses_weights_only(tmp_path, monkeypatch):
    path = save_preset(tmp_path / "preset.pt.xz", {"cond": torch.zeros(1)})
    calls = []
    real_load = torch.load

    def spy_load(*args, **kwargs):
        calls.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)
    assert torch.equal(_load_torch_file(path)["cond"], torch.zeros(1))
    assert calls == [True]

