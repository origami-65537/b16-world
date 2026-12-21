"""Checkpoint loading for CausalVideoDiT.

Module attribute names in ``b16.dit`` deliberately match the weight names in
the causal-fast checkpoint index, so loading is a near-identity map plus a
dtype cast. Loading is strict: silently missing or unexpected checkpoint keys
are configuration/version errors and must fail fast.
"""

import json
from pathlib import Path

import torch

__all__ = ["load_weights"]


def load_weights(model, ckpt_dir, *, dtype=None, device="cpu"):
    """Load sharded safetensors weights into ``model``.

    ``ckpt_dir`` is the transformers dir inside the downloaded checkpoint
    (the one containing ``model.safetensors.index.json``). By default the
    checkpoint's stored dtype is kept (the released weights are fp32; bf16
    compute happens via autocast in the model's forward, mirroring upstream).
    Pass ``dtype`` to force a cast of every matching tensor. Returns the
    strict ``load_state_dict`` result (both key lists are empty on success).
    """
    ckpt_dir = Path(ckpt_dir)
    index = ckpt_dir / "model.safetensors.index.json"
    from safetensors.torch import load_file
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        sd = {}
        for shard in shards:
            sd.update(load_file(str(ckpt_dir / shard), device=str(device)))
    else:
        sd = load_file(str(ckpt_dir / "model.safetensors"),
                       device=str(device))
    own = {k: v for k, v in model.state_dict().items()}
    # upstream keeps the time-embedding/projection params in fp32 under bf16
    # autocast — keep their original (pre-cast) checkpoint values.
    keep = {k: sd[k] for k in sd
            if k.startswith(("time_embedding.", "time_projection."))}
    for k in sd:
        if k in own and sd[k].shape == own[k].shape and dtype is not None:
            sd[k] = sd[k].to(dtype)
    res = model.load_state_dict(sd, strict=True)
    for n, p in model.named_parameters():
        if n in keep:
            p.data = keep[n].to(device=p.device, dtype=torch.float32)
    return res
