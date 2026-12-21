# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Create a precomputed image+prompt conditioning preset for the demo server.

Run before starting the server, then point ``B16_IMAGE_PRESET`` at the output
and use prompt ``preset:custom`` in the browser. Keeping VAE/T5 encoding out of
server startup avoids the interactive pipeline's transient memory spike.
"""
from __future__ import annotations

import argparse
import io
import lzma
from pathlib import Path

import torch
from b16 import flags
from b16.conditioning import image_condition, latent_count, text_context
from b16.config import CHUNK, HEIGHT, MAX_LATENTS, WIDTH
from b16.encoders import T5TextEncoder, WanVAEEncoder


def rounded_latents(frames):
    latents = latent_count(frames)
    latents = -(-latents // CHUNK) * CHUNK
    if latents < CHUNK:
        raise ValueError(f"frames={frames} produces no complete chunks")
    if latents > MAX_LATENTS:
        raise ValueError(
            f"frames={frames} produces {latents} latents; maximum is {MAX_LATENTS}")
    return latents


def save_preset(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = io.BytesIO()
    torch.save(payload, raw)
    data = raw.getvalue()
    if str(path).endswith(".xz"):
        data = lzma.compress(data, preset=6)
    path.write_bytes(data)
    return path


def prepare_image(image):
    """Convert to RGB on white and center-crop to the demo aspect ratio."""
    import PIL.Image

    if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = PIL.Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = PIL.Image.alpha_composite(background, rgba).convert("RGB")
    else:
        image = image.convert("RGB")
    aspect = WIDTH / HEIGHT
    current = image.width / image.height
    if current > aspect:
        width = round(image.height * aspect)
        left = (image.width - width) // 2
        image = image.crop((left, 0, left + width, image.height))
    elif current < aspect:
        height = round(image.width / aspect)
        top = (image.height - height) // 2
        image = image.crop((0, top, image.width, top + height))
    return image


def default_t5_id(values, sources):
    """Match the launcher's prepared local T5 when no explicit override exists."""
    configured = values["B16_T5_ID"]
    if sources.get("B16_T5_ID") != "registry-default":
        return configured
    prepared = Path(values["B16_CHECKPOINT_ROOT"]) / "umt5-xxl-bf16-hf"
    return str(prepared) if prepared.exists() else configured


STEADY_LATENTS = 32


def extend_condition(cond, latents):
    """Extend image conditioning by repeating the converged black-frame latent.

    The input video is the first image followed by constant black frames. Wan's
    causal VAE reaches a bit-exact constant latent for those black frames by
    latent index 31, so repeating it is exact rather than an approximation.
    """
    current = cond.shape[1]
    if current >= latents:
        return cond[:, :latents]
    if current < STEADY_LATENTS:
        raise ValueError(
            f"extending requires at least {STEADY_LATENTS} source latents, got {current}")
    extra = latents - current
    mask = torch.zeros(4, extra, *cond.shape[-2:], dtype=cond.dtype)
    steady = cond[4:, STEADY_LATENTS - 1:STEADY_LATENTS].repeat(1, extra, 1, 1)
    return torch.cat([cond, torch.cat([mask, steady], dim=0)], dim=1)


def build_preset(image_path, prompt, frames, device, t5_id, vae_id, vae_subfolder):
    import PIL.Image

    latents = rounded_latents(frames)
    encode_latents = min(latents, STEADY_LATENTS)
    with PIL.Image.open(image_path) as opened:
        image = prepare_image(opened.copy())
    vae = WanVAEEncoder(vae_id, subfolder=vae_subfolder, device=device,
                        dtype=torch.float32)
    cond = image_condition(vae.encode, image, encode_latents, device,
                           allow_halfres_fallback=False).cpu()
    cond = extend_condition(cond, latents)
    del vae
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    t5 = T5TextEncoder(t5_id)
    ctx = text_context(t5, prompt, "cpu")
    return {
        "cond": cond,
        "ctx": ctx.cpu(),
        "frames": int(frames),
        "latents": int(latents),
        "prompt": prompt,
        "image": str(image_path),
        "format": "b16-image-preset-v1",
        "vae_dtype": "fp32",
    }


def main(argv=None):
    resolved = flags.resolve_effective()
    values = resolved["values"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?",
                        help="input image; 832x464 or similar landscape aspect is best")
    parser.add_argument("--extend", type=Path,
                        help="extend an existing preset instead of encoding an image")
    parser.add_argument("--prompt", help="text prompt embedded into the preset")
    parser.add_argument("--output", type=Path, required=True, help="output .pt or .pt.xz preset")
    parser.add_argument("--frames", type=int, help="target RGB frame count (default: 512 for new presets)")
    parser.add_argument("--device", default=values["B16_DEVICE"])
    parser.add_argument("--t5-id", default=default_t5_id(values, resolved["sources"]))
    parser.add_argument("--vae-id", default=values["B16_VAE_ID"])
    parser.add_argument("--vae-subfolder", default=values["B16_VAE_SUBFOLDER"])
    args = parser.parse_args(argv)
    if args.extend:
        import b16_app.server as server
        payload = server._load_torch_file(args.extend)
        frames = args.frames if args.frames is not None else int(payload.get("frames", 512))
        latents = rounded_latents(frames)
        payload["cond"] = extend_condition(payload["cond"], latents)
        payload["frames"] = int(frames)
        payload["latents"] = int(latents)
    else:
        if args.image is None or args.prompt is None:
            parser.error("image and --prompt are required unless --extend is used")
        frames = args.frames if args.frames is not None else 512
        payload = build_preset(args.image, args.prompt, frames, args.device,
                               args.t5_id, args.vae_id, args.vae_subfolder)
    path = save_preset(args.output, payload)
    print(f"wrote {path} ({payload['latents']} latents, {payload['frames']} frames)")
    print("start the server with:")
    print(f"  B16_IMAGE_PRESET={path} ./scripts/run_interactive_server.sh")
    print("then use prompt: preset:custom")


if __name__ == "__main__":
    main()
