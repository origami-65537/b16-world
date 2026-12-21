import torch
from b16.encoders import WanVAEEncoder


class _LatentDist:
    def __init__(self, latents):
        self._latents = latents

    def mode(self):
        return self._latents


class _EncodeResult:
    def __init__(self, latents):
        self.latent_dist = _LatentDist(latents)


class _Config:
    latents_mean = [1.0, 2.0]
    latents_std = [2.0, 4.0]


class _FakeVAE:
    dtype = torch.float32
    config = _Config()

    def encode(self, video):
        latents = torch.tensor([4.0, 8.0]).view(1, 2, 1, 1, 1)
        return _EncodeResult(latents)


def test_wan_vae_encoder_normalizes_config_lists():
    enc = object.__new__(WanVAEEncoder)
    enc.vae = _FakeVAE()
    enc.device = "cpu"

    out = enc.encode(torch.zeros(3, 1, 1, 1))

    assert out.shape == (2, 1, 1, 1)
    assert torch.allclose(out.flatten(), torch.tensor([1.5, 1.5]))
