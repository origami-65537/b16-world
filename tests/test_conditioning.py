import numpy as np
import pytest
import torch
from b16.conditioning import KeyboardCamera, LiveCamera, Trajectory, image_condition, latent_count, text_context
from b16.config import LATENT_H, LATENT_W, TEXT_LEN


def test_text_context_pads():
    ctx = text_context(lambda prompts: [torch.randn(7, 4096)], "p", "cpu")
    assert ctx.shape == (TEXT_LEN, 4096)
    assert ctx[7:].abs().sum() == 0


def test_image_condition_mask_and_shape():
    def fake_vae(video):
        assert video.shape == (3, 1 + 4 * (8 - 1), 464, 832)
        return torch.zeros(16, 8, LATENT_H, LATENT_W)

    class Img:
        width, height = 832, 464

        def convert(self, mode):
            return self

    import PIL.Image
    img = PIL.Image.fromarray(np.zeros((464, 832, 3), dtype=np.uint8))
    cond = image_condition(fake_vae, img, 8, "cpu")
    assert cond.shape == (20, 8, LATENT_H, LATENT_W)
    assert cond[:4, 0].eq(1).all() and cond[:4, 1:].eq(0).all()


def test_image_condition_maps_pil_pixels_like_to_tensor():
    def fake_vae(video):
        expected = torch.tensor([-1.0, 2 * 127 / 255 - 1, 1.0])
        assert torch.allclose(video[:, 0, 0, 0], expected)
        return torch.zeros(16, 8, LATENT_H, LATENT_W)

    import PIL.Image
    arr = np.zeros((464, 832, 3), dtype=np.uint8)
    arr[0, 0] = (0, 127, 255)
    img = PIL.Image.fromarray(arr)
    image_condition(fake_vae, img, 8, "cpu")


def test_image_condition_oom_falls_back_to_halfres_latent():
    calls = []

    def fake_vae(video):
        calls.append(video.shape)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("simulated")
        assert video.shape[-2:] == (232, 416)
        return torch.zeros(16, 8, LATENT_H // 2, LATENT_W // 2)

    import PIL.Image
    img = PIL.Image.fromarray(np.zeros((464, 832, 3), dtype=np.uint8))
    cond = image_condition(fake_vae, img, 8, "cpu")
    assert len(calls) == 2
    assert cond.shape == (20, 8, LATENT_H, LATENT_W)


def test_image_condition_oom_can_reject_halfres_fallback():
    def fake_vae(video):
        raise torch.OutOfMemoryError("simulated")

    import PIL.Image
    img = PIL.Image.fromarray(np.zeros((464, 832, 3), dtype=np.uint8))
    with pytest.raises(torch.OutOfMemoryError):
        image_condition(fake_vae, img, 8, "cpu", allow_halfres_fallback=False)


def test_image_condition_transfer_oom_falls_back(monkeypatch):
    calls = []

    def fake_vae(video):
        calls.append(video.shape)
        assert video.shape[-2:] == (232, 416)
        return torch.zeros(16, 8, LATENT_H // 2, LATENT_W // 2)

    orig_to = torch.Tensor.to
    failed = False

    def flaky_to(self, *args, **kwargs):
        nonlocal failed
        if not failed and self.shape == (3, 29, 464, 832):
            failed = True
            raise torch.OutOfMemoryError("simulated transfer")
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", flaky_to)
    import PIL.Image
    img = PIL.Image.fromarray(np.zeros((464, 832, 3), dtype=np.uint8))
    cond = image_condition(fake_vae, img, 8, "cpu")
    assert failed
    assert len(calls) == 1
    assert cond.shape == (20, 8, LATENT_H, LATENT_W)


def test_latent_count():
    assert latent_count(77) == 20
    assert latent_count(1) == 0


def test_keyboard_camera_actions():
    cam = KeyboardCamera()
    first = cam.chunk("idle")
    assert first.shape == (4, 4, 4)
    after = cam.chunk("forward")
    assert not np.allclose(first[-1], after[0])
    with pytest.raises(ValueError):
        cam.chunk("fly")


def test_keyboard_camera_combined_actions():
    single = KeyboardCamera().chunk("forward")
    combined_cam = KeyboardCamera()
    combined = combined_cam.chunk(["forward", "yaw_right", "right"])
    assert not np.allclose(single[-1], combined[-1])
    assert combined[-1][0, 3] > 0  # right strafe participates
    assert combined[-1][2, 3] > 0  # forward motion participates
    assert not np.allclose(combined[-1][:3, :3], np.eye(3))

    idle = KeyboardCamera().chunk(("idle", "forward"))
    assert idle[1][2, 3] != 0  # idle is ignored when real actions are present
    assert KeyboardCamera().chunk([])[0][2, 3] == 0


def test_keyboard_camera_extended_actions_are_available():
    assert KeyboardCamera.normalize(["up", "down", "pitch_up", "pitch_down"]) == (
        "up", "down", "pitch_up", "pitch_down")
    poses = KeyboardCamera().chunk(["up", "pitch_down"])
    assert poses.shape == (4, 4, 4)
    assert poses[-1][1, 3] != 0
    assert not np.allclose(poses[-1][:3, :3], np.eye(3))


def test_trajectory_and_live_camera():
    n = 33  # frames -> 9 usable latents -> 8 -> 2 chunks
    poses = np.repeat(np.eye(4)[None], n, 0)
    poses[:, 0, 3] = np.linspace(0, 1, n)
    traj = Trajectory(poses, (500, 500, 400, 240), n, device="cpu")
    assert traj.num_chunks == 2
    rays = traj.rays(0)
    assert rays.shape == (1, 384, 4, 58, 104)
    assert rays.dtype == torch.bfloat16

    live = LiveCamera(device="cpu")
    c2ws = torch.eye(4).repeat(4, 1, 1)
    c2ws[:, 0, 3] = torch.arange(4) * 0.1
    out = live.rays(c2ws)
    assert out.shape == (1, 384, 4, 58, 104)
    assert live.previous.eq(c2ws[-1]).all()
