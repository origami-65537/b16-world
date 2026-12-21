import torch
from b16.dit import KVCache
from b16.pixel_decoder import PixelDecoder, StreamingDecoder
from b16.refiner import KVRefinementNetwork, KVRefiner


def test_streaming_decoder_matches_full_pass():
    torch.manual_seed(0)
    dec = PixelDecoder(dim=32, n_low_blocks=1, n_high_blocks=1, ffn_mult=2)
    dec.eval()
    rows, width, chunk = 3, 4, 2
    stream = StreamingDecoder(dec, chunk=chunk, rows=rows, width=width)
    features = torch.randn(1, 2 * chunk * rows * width, 32)
    e_mod = torch.randn(1, 2 * chunk, 1, 32)

    # full pass through PixelDecoder.forward on the whole sequence
    grid = torch.tensor([[2 * chunk, rows, width]])
    full = dec(features, e_mod, grid)
    # two streaming chunks of the same sequence
    out = torch.cat([stream(features[:, i * chunk * rows * width:
                                          (i + 1) * chunk * rows * width],
                            e_mod[:, i * chunk:(i + 1) * chunk])
                     for i in range(2)], dim=1)
    assert full.shape == out.shape
    torch.testing.assert_close(full, out, atol=1e-4, rtol=1e-4)


def test_refiner_commits_tail_slots():
    torch.manual_seed(0)
    dim, heads, hd, layers, ft = 32, 2, 16, 2, 4
    net = KVRefinementNetwork(dim=dim, num_heads=heads, head_dim=hd,
                              num_blocks=layers, d_a=16, n_stem=1,
                              stem_n_heads=2)
    net.eval()
    patch = torch.nn.Conv3d(36, dim, (1, 2, 2), (1, 2, 2))
    kv = KVCache(layers, 1, cache_frames=3, frame_tokens=ft, num_heads=heads,
                 head_dim=hd, dtype=torch.float32, sink_frames=1)
    kv.written = 2                                    # pretend 2 frames cached
    ref = KVRefiner(net, patch, kv, timestep=0.0, frames=1)
    x0, y = torch.randn(16, 1, 4, 4), torch.randn(20, 1, 4, 4)
    keys = torch.randn(layers, 1, ft, heads, hd)
    values = torch.randn(layers, 1, ft, heads, hd)
    freqs = torch.polar(torch.ones(ft, hd // 2, dtype=torch.float64),
                        torch.randn(ft, hd // 2, dtype=torch.float64))
    ref(x0, y, keys, values, freqs)
    tail = kv.k[:, :, (2 - 1) * ft:2 * ft]
    assert tail.abs().sum() > 0                      # tail slots got refined k/v
    assert torch.isfinite(kv.k).all() and torch.isfinite(kv.v).all()
