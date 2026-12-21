import torch
from b16.camera_film import GroupedCameraFiLM


def test_grouped_camera_film_matches_reference(monkeypatch):
    torch.manual_seed(0)
    groups, tokens, dim, hidden, outdim = 2, 3, 4, 5, 8

    def weight(n, k):
        return torch.randn(groups, n, k) * 0.1

    def bias(n):
        return torch.randn(groups, 1, n) * 0.01

    film = GroupedCameraFiLM(
        weight(hidden, dim), torch.ones(groups), bias(hidden),
        weight(dim, hidden), torch.ones(groups), bias(dim),
        weight(outdim, dim), torch.ones(groups), bias(outdim),
        i8=False)

    def fake_gmm_fp8(x, w, xinv, sc, b, out=None):
        result = (torch.einsum("bsk,gnk->gsn", x.float(), w.float())
                  + b.float()).to(torch.bfloat16)
        if out is not None:
            out.copy_(result)
            return out
        return result

    monkeypatch.setattr("b16.camera_film.fp8gmm.gmm_fp8", fake_gmm_fp8)
    cam = torch.randn(1, tokens, dim)
    out = torch.empty(groups, tokens, outdim)
    film.compute(cam, out)

    x = cam.reshape(1, tokens, dim)
    h1 = torch.einsum("bsk,gnk->gsn", x, film.w1) + film.b1
    h1 = torch.nn.functional.silu(h1)
    h2 = torch.einsum("bsk,gnk->gsn", h1, film.w2) + film.b2 + x
    expected = torch.einsum("bsk,gnk->gsn", h2, film.wss) + film.bss
    torch.testing.assert_close(out, expected, rtol=0, atol=5e-3)
