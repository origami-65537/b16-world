"""Numeric parity test: b16 DiT vs upstream WanModelFast.

This GPU-only verification test requires a checkout of the LingBot upstream
source (CC BY-NC-SA — never vendored) and the causal-fast transformer
checkpoint. It generates deterministic synthetic inputs in-test, so no large
reference bundle needs to be stored or distributed.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "1895d300d8ac936401689b26389f51cbd36530eb"
CHECKPOINT_ROOT = Path(os.environ.get("B16_CHECKPOINT_ROOT", ROOT / "checkpoints"))
UPSTREAM = Path(os.environ.get(
    "B16_UPSTREAM_DIR", Path.home() / "b16-upstream/lingbot-world-v2"))
CKPT = Path(os.environ.get(
    "B16_CKPT_DIR",
    CHECKPOINT_ROOT / "lingbot-world-v2-1.3b-causal-fast" / "transformers"))

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not (UPSTREAM / "wan/modules/model_fast.py").exists(),
                       reason="upstream checkout not present"),
    pytest.mark.skipif(not (CKPT / "model.safetensors.index.json").exists(),
                       reason="checkpoint not present"),
]


def _inputs(device):
    gen = torch.Generator(device="cpu").manual_seed(0)
    shape = (4, 58, 104)
    x = torch.randn((16, *shape), generator=gen, dtype=torch.float32)
    y = torch.randn((20, *shape), generator=gen, dtype=torch.float32)
    ctx = torch.randn((512, 4096), generator=gen, dtype=torch.float32)
    cam = torch.randn((1, 384, *shape), generator=gen, dtype=torch.float32)
    return (x.to(device, torch.bfloat16), y.to(device, torch.bfloat16),
            ctx.to(device, torch.bfloat16), cam.to(device, torch.bfloat16))


def _weight_files(dit_dir):
    for index in ("model.safetensors.index.json",
                  "diffusion_pytorch_model.safetensors.index.json"):
        if (dit_dir / index).is_file():
            weight_map = json.loads((dit_dir / index).read_text())["weight_map"]
            return [dit_dir / name for name in sorted(set(weight_map.values()))]
    for name in ("model.safetensors", "diffusion_pytorch_model.safetensors"):
        if (dit_dir / name).is_file():
            return [dit_dir / name]
    raise FileNotFoundError(f"no DiT safetensors in {dit_dir}")


# Architecture values of the pinned upstream i2v-1.3B config. Keeping them
# here avoids importing upstream's image2video module (and its demo-only
# torchvision/scipy/tqdm dependencies) just to construct the reference DiT.
UPSTREAM_DIT_KWARGS = dict(
    model_type="i2v", patch_size=(1, 2, 2), text_len=512, in_dim=36,
    dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096, out_dim=16,
    num_heads=12, num_layers=30, local_attn_size=18, sink_size=6,
    qk_norm=True, cross_attn_norm=True, eps=1e-6,
)


def _resolve_dit_dir(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    candidate = ckpt_dir / "transformers"
    return candidate if candidate.is_dir() else ckpt_dir


def _prepare_upstream_namespace():
    """Make ``wan.modules`` importable without upstream's broad package __init__.

    The pinned upstream top-level package eagerly imports its demo pipeline,
    tokenizer and VAE, which require torchvision/scipy/tqdm/ftfy/regex/easydict.
    The numeric reference only needs ``wan.modules.model_fast`` and its local
    attention/model modules, so expose lightweight package shells instead.
    """
    import types

    for name, path in (
        ("wan", UPSTREAM / "wan"),
        ("wan.modules", UPSTREAM / "wan" / "modules"),
    ):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(path)]
            sys.modules[name] = package


def _load_upstream_dit(ckpt_dir, device):
    from safetensors import safe_open
    from wan.modules.model_fast import WanModelFast

    with torch.device("meta"):
        model = WanModelFast(**UPSTREAM_DIT_KWARGS)
    state = {}
    for path in _weight_files(_resolve_dit_dir(ckpt_dir)):
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            for name in shard.keys():
                tensor = shard.get_tensor(name)
                if name.startswith(("time_embedding.", "time_projection.")):
                    state[name] = tensor.float()
                else:
                    state[name] = tensor.to(torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


def _upstream_reference(x, y, ctx, cam, monkeypatch):
    _prepare_upstream_namespace()
    sys.path.insert(0, str(UPSTREAM))
    head = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(
            f"upstream parity requires {UPSTREAM_COMMIT}, got {head}")
    ckpt_root = CKPT.parent if CKPT.name == "transformers" else CKPT
    model = _load_upstream_dit(ckpt_root, x.device)
    # ``load_dit`` builds on meta and ``freqs`` is a plain non-state attribute,
    # so assign=True leaves it as a meta tensor. Rebuild the deterministic RoPE
    # table exactly as WanModelFast.__init__ does.
    import wan.modules.model_fast as model_fast_mod
    from wan.modules.attention import attention
    from wan.modules.model_fast import rope_params
    # The upstream cross-attention path calls FlashAttention directly. The
    # verification environment uses PyTorch SDPA instead; batch size is one and
    # the context is unpadded, so the fallback is numerically equivalent here.
    monkeypatch.setattr(model_fast_mod, "flash_attention", attention)
    d = model.dim // model.num_heads
    model.freqs = torch.cat([
        rope_params(1024, d - 4 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
    ], dim=1)
    seq_len = x.shape[1] * (x.shape[2] // 2) * (x.shape[3] // 2)
    frame_tokens = seq_len // x.shape[1]
    heads, hd = model.num_heads, model.dim // model.num_heads
    cache_tokens = model.local_attn_size * frame_tokens

    def scalar():
        return torch.zeros((), dtype=torch.long, device=x.device)

    kv_cache = [{
        "k": torch.zeros((1, cache_tokens, heads, hd), dtype=torch.bfloat16, device=x.device),
        "v": torch.zeros((1, cache_tokens, heads, hd), dtype=torch.bfloat16, device=x.device),
        "global_end_index": scalar(),
        "local_end_index": scalar(),
    } for _ in range(model.num_layers)]
    crossattn_cache = [{
        "k": torch.zeros((1, ctx.shape[0], heads, hd), dtype=torch.bfloat16, device=x.device),
        "v": torch.zeros((1, ctx.shape[0], heads, hd), dtype=torch.bfloat16, device=x.device),
        "is_init": scalar(),
    } for _ in range(model.num_layers)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            [x], torch.zeros(1, device=x.device), [ctx], seq_len,
            y=[y], dit_cond_dict={"c2ws_plucker_emb": cam.unsqueeze(0)},
            kv_cache=kv_cache, crossattn_cache=crossattn_cache)[0]
    del model
    torch.cuda.empty_cache()
    return out.float()


def test_full_forward_parity(monkeypatch):
    sys.path.insert(0, str(ROOT / "engine"))
    from b16.dit import CausalVideoDiT, DiTConfig
    from b16.weights import load_weights

    x, y, ctx, cam = _inputs("cuda")
    ref = _upstream_reference(x, y, ctx, cam, monkeypatch)

    model = CausalVideoDiT(DiTConfig()).to("cuda", torch.bfloat16)
    load_weights(model, str(CKPT), dtype=torch.bfloat16)
    model.eval()

    latents = torch.cat([x, y], 0).unsqueeze(0)
    with torch.no_grad():
        out = model(latents.to(torch.bfloat16),
                    ctx.unsqueeze(0).to(torch.bfloat16),
                    torch.zeros(1, device="cuda"),
                    camera=cam.to(torch.bfloat16),
                    new_kv=[])
    got = out.squeeze(0).float()
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"forward parity cos={cos}"
