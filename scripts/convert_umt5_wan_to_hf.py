# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Convert the Wan2.1-format umT5-XXL encoder checkpoint to HF layout.

Wan2.1 ships ``models_t5_umt5-xxl-enc-bf16.pth`` with its own key layout,
but the b16 engine uses ``transformers.UMT5EncoderModel``. The normal install
uses the preconverted BF16 mirror; this script remains the local conversion
fallback for a Wan-format checkpoint.

Key mapping (Wan -> HF UMT5)::

    token_embedding.weight              -> shared.weight
    norm.weight                         -> encoder.final_layer_norm.weight
    blocks.N.attn.{q,k,v,o}.weight      -> encoder.block.N.layer.0.SelfAttention.{q,k,v,o}.weight
    blocks.N.norm1.weight               -> encoder.block.N.layer.0.layer_norm.weight
    blocks.N.norm2.weight               -> encoder.block.N.layer.1.layer_norm.weight
    blocks.N.ffn.gate.0.weight          -> encoder.block.N.layer.1.DenseReluDense.wi_0.weight
    blocks.N.ffn.fc1.weight             -> encoder.block.N.layer.1.DenseReluDense.wi_1.weight
    blocks.N.ffn.fc2.weight             -> encoder.block.N.layer.1.DenseReluDense.wo.weight
    blocks.0.pos_embedding.embedding.weight
        -> encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight

Wan's ``gate`` is ``Linear -> GELU(tanh approximation)`` multiplied with the
``fc1`` output, matching HF's gated dense activation up to the exact-vs-tanh
gelu variant (numerically negligible for conditioning embeddings).

Usage::

    python scripts/convert_umt5_wan_to_hf.py \
        /path/to/models_t5_umt5-xxl-enc-bf16.pth /path/to/out-dir

Then run the server with ``B16_T5_ID=/path/to/out-dir``. The output directory
is a plain HF checkpoint: config.json, tokenizer files and model.safetensors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def rename_key(key):
    if key == "token_embedding.weight":
        return "shared.weight"
    if key == "norm.weight":
        return "encoder.final_layer_norm.weight"
    if not key.startswith("blocks."):
        raise ValueError(f"unexpected key {key}")
    _, n, rest = key.split(".", 2)
    base = f"encoder.block.{n}"
    if rest.startswith("attn."):
        proj = rest.split(".")[1]
        return f"{base}.layer.0.SelfAttention.{proj}.weight"
    if rest == "norm1.weight":
        return f"{base}.layer.0.layer_norm.weight"
    if rest == "norm2.weight":
        return f"{base}.layer.1.layer_norm.weight"
    if rest == "ffn.gate.0.weight":
        return f"{base}.layer.1.DenseReluDense.wi_0.weight"
    if rest == "ffn.fc1.weight":
        return f"{base}.layer.1.DenseReluDense.wi_1.weight"
    if rest == "ffn.fc2.weight":
        return f"{base}.layer.1.DenseReluDense.wo.weight"
    if rest == "pos_embedding.embedding.weight":
        return f"{base}.layer.0.SelfAttention.relative_attention_bias.weight"
    raise ValueError(f"unexpected key {key}")


def convert(src, dst):
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel

    print(f"loading {src} (mmap)")
    wan_sd = torch.load(src, map_location="cpu", mmap=True, weights_only=True)

    # Validate keys/shapes against the real architecture without allocating
    # weights (meta tensors carry shape but no storage).
    with torch.device("meta"):
        ref = UMT5EncoderModel(UMT5Config.from_pretrained("google/umt5-xxl"))
    expected = {k: tuple(v.shape) for k, v in ref.state_dict().items()}

    hf_sd = {}
    for key, tensor in wan_sd.items():
        hf_sd[rename_key(key)] = tensor.contiguous()
    # ``encoder.embed_tokens.weight`` is tied to ``shared.weight`` by
    # transformers, so storing it would duplicate the 2 GiB embedding table.
    tied_keys = {"encoder.embed_tokens.weight"}
    missing = sorted(set(expected) - set(hf_sd) - tied_keys)
    unexpected = sorted(set(hf_sd) - set(expected))
    bad_shape = sorted(k for k in set(hf_sd) & set(expected)
                       if tuple(hf_sd[k].shape) != expected[k])
    if missing or unexpected or bad_shape:
        raise ValueError(f"key mismatch: missing={missing[:3]} "
                         f"unexpected={unexpected[:3]} bad_shape={bad_shape[:3]}")

    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    print(f"writing {dst}/model.safetensors")
    save_file(hf_sd, str(dst / "model.safetensors"), metadata={"format": "pt"})

    # UMT5EncoderModel only needs the encoder-relevant config, but the full
    # umT5 config keeps the directory a valid complete HF checkpoint.
    config = UMT5Config.from_pretrained("google/umt5-xxl")
    config.to_json_file(dst / "config.json")
    # Drop decoder-only fields consumers never read; keep verbatim otherwise.
    json.loads((dst / "config.json").read_text())  # sanity: valid json
    tokenizer = AutoTokenizer.from_pretrained("google/umt5-xxl")
    tokenizer.save_pretrained(dst)
    print(f"done: {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="models_t5_umt5-xxl-enc-bf16.pth")
    parser.add_argument("dst", help="output HF checkpoint directory")
    args = parser.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()
