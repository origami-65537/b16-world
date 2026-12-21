# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Interactive demo server: websocket JSON control -> JPEG frames.

Protocol (one JSON message per client->server action)::

    {"type": "start", "prompt": "...", "image": <optional b64 image>,
     "seed": 0, "frames": 512}
    {"type": "input", "actions": ["forward", "yaw_right"]}  # held actions/idle
    {"type": "input", "action": "forward"}          # legacy single action
    {"type": "displayed", "chunk": n, "epoch": e}   # playback backpressure
    {"type": "stop"}

The server samples the latest input once at each chunk boundary. There is no
input queue: stale key states are naturally coalesced while a chunk is being
generated, and releasing every key makes the next chunk continue as ``idle``.
The next chunk starts only after the browser acknowledges playback of the
current one, so generation cannot run far ahead into a stale future.

Server->client::

    {"type": "status", "stage": "preparing"}
    {"type": "started"}
    {"type": "applied", "actions": ["forward"], "action": "forward", "chunk": n}
    binary frame packet: uint16 JSON length + JSON metadata + raw JPEG bytes
    {"type": "stats", "chunk": c, "gen_ms": n, "gpu_ms": n,
     "jpeg_ms": n, "send_ms": n, "vram_alloc": g, "vram_total": g}
    {"type": "done"} / {"type": "error", "message": ...}

Env: B16_DIT_DIR (transformers dir), B16_AUX_DIR (refiner/decoder),
B16_T5_ID, B16_VAE_ID, B16_VAE_SUBFOLDER (default "vae"), B16_PORT (8160),
B16_HOST (127.0.0.1), B16_STEPS (4), B16_DEVICE (cuda).
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import gc
import io
import json
import lzma
import os
import threading
import time
from collections import deque

import torch
from b16 import flags
from b16.conditioning import KeyboardCamera, LiveCamera, image_condition, latent_count, text_context
from b16.encoders import T5TextEncoder, WanVAEEncoder
from b16.load import build_pipeline

MAX_WS_MESSAGE = 16 * 1024 * 1024


def _jpeg_bytes(frame_chw):
    import PIL.Image

    arr = (((frame_chw.clamp(-1, 1) * 0.5 + 0.5) * 255).byte()
           .permute(1, 2, 0).contiguous())
    buf = io.BytesIO()
    PIL.Image.fromarray(arr.cpu().numpy()).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _frame_packet(meta, jpg):
    """Pack small JSON metadata followed by raw JPEG bytes in one WS frame."""
    head = json.dumps(meta, separators=(",", ":")).encode()
    return len(head).to_bytes(2, "big") + head + jpg


def _load_torch_file(path):
    if str(path).endswith(".xz"):
        with lzma.open(path, "rb") as f:
            return torch.load(io.BytesIO(f.read()), map_location="cpu",
                              weights_only=True)
    return torch.load(path, map_location="cpu", weights_only=True)


def _preset_condition(path, latents, device, *, use_preset_length=False):
    data = _load_torch_file(path)
    if use_preset_length:
        available = data["cond"].shape[1]
        latents = min(int(data.get("latents", available)), available)
    cond = data["cond"][:, :latents]
    if cond.shape[1] < latents:
        pad = torch.zeros(20, latents - cond.shape[1], 58, 104)
        cond = torch.cat([cond, pad], dim=1)
    return cond.to(device), data["ctx"].to(device)


def _named_preset_path(name):
    import re
    from pathlib import Path

    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("named presets may use only letters, digits, '_' and '-'")
    root = Path(__file__).resolve().parents[2]
    configured = flags.str_("B16_PRESET_DIR")
    user_directory = Path(configured) if configured else root / "outputs" / "presets"
    packaged_directory = Path(__file__).resolve().parent / "presets"
    directories = [user_directory]
    if packaged_directory != user_directory:
        directories.append(packaged_directory)
    for directory in directories:
        for suffix in (".pt.xz", ".pt"):
            path = directory / f"{name}{suffix}"
            if path.exists():
                return str(path)
    raise FileNotFoundError(
        f"named preset '{name}' not found in {user_directory} or {packaged_directory} "
        f"(expected {name}.pt.xz)")


class Session:
    """One interactive generation session (pipeline + camera state)."""

    def __init__(self, pipe, t5, vae, device, vae_factory=None, camera_turn_deg=3.0):
        self.pipe, self.t5, self.vae = pipe, t5, vae
        self.vae_factory = vae_factory
        self.device = torch.device(device)
        self.camera = KeyboardCamera(turn_degrees=camera_turn_deg)
        self.live = LiveCamera(device=device)
        self.started = False
        self._lock = threading.Lock()

    def start(self, prompt, image=None, seed=0, frames=512):
        import PIL.Image

        with self._lock:
            if isinstance(image, str):
                image = PIL.Image.open(io.BytesIO(base64.b64decode(image)))
            latents = latent_count(frames)
            # round up to a whole number of chunks
            latents = -(-latents // self.pipe.chunk) * self.pipe.chunk
            cond = None
            context = None
            if image is None and prompt.strip().lower() in ("stonehenge", "preset:stonehenge"):
                from pathlib import Path
                root = Path(__file__).resolve().parents[2]
                env_path = flags.str_("B16_STONEHENGE_PRESET")
                if env_path:
                    if not os.path.exists(env_path):
                        raise FileNotFoundError(
                            f"B16_STONEHENGE_PRESET does not exist: {env_path}")
                    candidates = [env_path]
                else:
                    candidates = [
                        str(root / "bench" / "stonehenge_preset.pt.xz"),
                        str(root / "bench" / "stonehenge_preset.pt"),
                    ]
                preset_path = next((p for p in candidates if os.path.exists(p)),
                                   None)
                if preset_path is not None:
                    cond, context = _preset_condition(preset_path, latents,
                                                      self.device)
            custom_names = ("preset", "preset:image", "preset:custom")
            raw_prompt = prompt.strip()
            preset_prompt = raw_prompt.lower()
            if (image is None and cond is None and
                    (preset_prompt in custom_names or preset_prompt.startswith("preset:"))):
                if preset_prompt in custom_names:
                    preset_path = flags.str_("B16_IMAGE_PRESET")
                    if not preset_path:
                        raise ValueError(
                            "custom image preset requested but B16_IMAGE_PRESET is not set")
                    if not os.path.exists(preset_path):
                        raise FileNotFoundError(
                            f"B16_IMAGE_PRESET does not exist: {preset_path}")
                else:
                    preset_path = _named_preset_path(raw_prompt[len("preset:"):])
                cond, context = _preset_condition(preset_path, latents,
                                                  self.device,
                                                  use_preset_length=True)
            if image is not None:
                transient_vae = self.vae is None
                if transient_vae:
                    if self.vae_factory is None:
                        raise ValueError("image conditioning unavailable: "
                                         "Wan VAE not loaded")
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    self.vae = self.vae_factory()
                try:
                    cond = image_condition(self.vae.encode, image, latents,
                                           self.device)
                finally:
                    if transient_vae:
                        # The Wan VAE is only needed to encode the initial
                        # image. Keeping it resident plus the CUDA-graph
                        # pipeline exceeds a 16 GB card.
                        self.vae = None
                        gc.collect()
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
            cond = cond if cond is not None else torch.zeros(20, latents, 58, 104)
            if context is None:
                context = text_context(self.t5, prompt, "cpu").to(self.device)
            self.camera.reset()
            self.live.reset()
            self.pipe.start(cond, context, seed=seed)
            if hasattr(self.pipe.refiner, "prime"):
                # allocate refiner weights before CUDA-graph pools grow;
                # the cache only exists after pipe.start
                self.pipe.refiner.prime()
            self.started = True

    def step(self, actions):
        with self._lock:
            rays = self.live.rays(self.camera.chunk(actions))
            return self.pipe.step(rays)[0]  # [T, 3, H, W]


_GEN_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1)


def _vram_stats(device):
    """GPU memory allocated/total in GiB, empty when not generating on CUDA."""
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return {}
    try:
        dev = torch.device(device).index
        if dev is None:
            dev = torch.cuda.current_device()
        total = torch.cuda.get_device_properties(dev).total_memory
        return {"vram_alloc": round(torch.cuda.memory_allocated(dev) / 2**30, 2),
                "vram_total": round(total / 2**30, 2)}
    except Exception:
        return {}


class Runner:
    """Continuous generation loop with latest-input sampling at chunk edges."""

    def __init__(self, session):
        self.session = session
        self.actions = ("idle",)
        self.stop_requested = False
        self.task = None
        self.ack_event = asyncio.Event()
        self.acks = set()
        self.epoch = 0

    def set_input(self, actions):
        self.actions = KeyboardCamera.normalize(actions)

    async def start(self, ws, prompt, image=None, seed=0, frames=512):
        await self.stop(wait=True)
        await ws.send(json.dumps({"type": "status", "stage": "preparing"}))
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_GEN_EXECUTOR, self.session.start, prompt,
                                   image, seed, frames)
        self.stop_requested = False
        self.epoch += 1
        self.acks.clear()
        self.ack_event.clear()
        await ws.send(json.dumps({"type": "started"}))
        self.task = asyncio.create_task(self._generate(ws))

    def mark_displayed(self, chunk=None, epoch=None):
        if epoch == self.epoch:
            self.acks.add((epoch, chunk))
            self.ack_event.set()

    async def stop(self, *, wait=False):
        self.stop_requested = True
        self.ack_event.set()
        if wait and self.task is not None:
            await self.task

    async def _generate(self, ws):
        outstanding = deque()
        try:
            while not self.stop_requested and self.session.started:
                pipe = self.session.pipe
                if pipe.chunk_index >= pipe.num_chunks:
                    await ws.send(json.dumps({"type": "done"}))
                    break
                # Keep at most one generated chunk ahead of playback. This
                # overlaps the next chunk with browser display (generation is
                # otherwise serialized: generate -> watch -> generate) without
                # letting input race far into a stale future.
                while len(outstanding) >= 2:
                    if outstanding[0] in self.acks:
                        outstanding.popleft()
                        continue
                    self.ack_event.clear()
                    try:
                        await asyncio.wait_for(self.ack_event.wait(), timeout=30)
                    except asyncio.TimeoutError:
                        await ws.send(json.dumps(
                            {"type": "error",
                             "message": "generation stopped: no playback ack for 30s"}))
                        return
                    if self.stop_requested:
                        break
                if self.stop_requested:
                    break
                actions = self.actions
                chunk = pipe.chunk_index
                await ws.send(json.dumps(
                    {"type": "applied", "actions": list(actions),
                     "action": ",".join(actions), "chunk": chunk,
                     "epoch": self.epoch}))
                started = time.monotonic()
                # run generation on the event loop thread itself: CUDA graph
                # trees (reduce-overhead compile) do not work from worker
                # threads. The loop being busy for one chunk is harmless —
                # inputs are only sampled at chunk edges and display acks
                # are only awaited after the frames are sent.
                pixels = self.session.step(actions)
                device = getattr(self.session, "device", "cpu")
                # JPEG conversion immediately forces the same synchronization;
                # doing it explicitly here only separates GPU wait from encode
                # cost in the reported timing breakdown.
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                gpu_ms = round((time.monotonic() - started) * 1000)
                encode_started = time.monotonic()
                jpegs = [_jpeg_bytes(pixels[t]) for t in range(pixels.shape[0])]
                jpeg_ms = round((time.monotonic() - encode_started) * 1000)
                gen_ms = round((time.monotonic() - started) * 1000)
                send_started = time.monotonic()
                for t, jpg in enumerate(jpegs):
                    await ws.send(_frame_packet(
                        {"type": "frame", "chunk": chunk, "epoch": self.epoch,
                         "index": chunk * len(jpegs) + t,
                         "last": t == len(jpegs) - 1}, jpg))
                send_ms = round((time.monotonic() - send_started) * 1000)
                await ws.send(json.dumps(
                    {"type": "stats", "chunk": chunk, "gen_ms": gen_ms,
                     "gpu_ms": gpu_ms, "jpeg_ms": jpeg_ms, "send_ms": send_ms,
                     **_vram_stats(device)}))
                outstanding.append((self.epoch, chunk))
            if self.stop_requested:
                await ws.send(json.dumps({"type": "done"}))
        except Exception as e:  # noqa: BLE001 — report, keep serving
            import traceback
            traceback.print_exc()
            try:
                await ws.send(json.dumps({"type": "error", "message": str(e)}))
            except Exception:
                pass
        finally:
            self.task = None


async def handle(ws, session):
    runner = Runner(session)
    async for raw in ws:
        try:
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "start":
                await runner.start(ws, msg["prompt"], msg.get("image"),
                                   msg.get("seed", 0), msg.get("frames", 512))
            elif kind in ("input", "action"):
                # "action" is accepted for compatibility; input messages carry
                # the current held action set, not a request to generate a chunk.
                runner.set_input(msg.get("actions", msg.get("action",
                                                             msg.get("name", "idle"))))
            elif kind == "displayed":
                runner.mark_displayed(msg.get("chunk"), msg.get("epoch"))
            elif kind == "stop":
                await runner.stop()
        except Exception as e:  # noqa: BLE001 — report, keep serving
            await ws.send(json.dumps({"type": "error", "message": str(e)}))
    await runner.stop()


def _http(connection, request):
    """Serve ``static/index.html`` for plain GETs; None -> websocket upgrade."""
    if request.headers.get("Upgrade"):
        return None
    from pathlib import Path

    from websockets.datastructures import Headers
    from websockets.http11 import Response

    page = Path(__file__).resolve().parents[1] / "static" / "index.html"
    return Response(200, "OK", Headers({"Content-Type": "text/html"}),
                    page.read_bytes())


def main():
    import websockets

    values = flags.resolve_effective()["values"]
    from b16.runtime import (
        compile_auxiliary_if_enabled,
        compile_dit_if_enabled,
        compile_warmup_chunks,
        configure_compile,
        needs_sage_vscale_calibration,
        quantize_dit_if_enabled,
        static_scale_calibration,
        validate_sage_vscale_calibration,
    )
    device = values["B16_DEVICE"]
    dit_dir = values["B16_DIT_DIR"]
    aux_dir = values["B16_AUX_DIR"]
    if not dit_dir or not aux_dir:
        raise RuntimeError("B16_DIT_DIR and B16_AUX_DIR must be set")
    pipe = build_pipeline(dit_dir, aux_dir,
                          steps=values["B16_STEPS"],
                          cache_frames=values["B16_CACHE"],
                          attn_backend=values["B16_ATTN"],
                          device=device)
    t5 = T5TextEncoder(values["B16_T5_ID"])
    quant_gemm = values["B16_QUANT_GEMM"]
    if quant_gemm != "0":
        quantize_dit_if_enabled(pipe.dit, quant_gemm)
    quant_static = quant_gemm != "0" and values["B16_QUANT_GEMM_STATIC"]
    sage_vscale = needs_sage_vscale_calibration(values["B16_ATTN"])
    if quant_static or sage_vscale:
        # Bake static scales with two eager warmup chunks, mirroring the bench
        # harness. Sage preq needs its V-scale even when quantized GEMMs are
        # off; otherwise ring+preq/LoSA would silently remain on dense paths.
        # Uses a real prompt embedding and the same zero conditioning as
        # text-only sessions; state is reset by the next pipe.start, so no
        # separate pipeline is needed.
        cal_ctx = text_context(
            t5, values["B16_CAL_PROMPT"],
            "cpu").to(device)
        lat = 2 * pipe.chunk
        cond = torch.zeros(20, lat, 58, 104)
        cam, live = KeyboardCamera(), LiveCamera(device=device)
        with static_scale_calibration(
                pipe.dit, quant_gemm=quant_static, sage_vscale=sage_vscale):
            pipe.start(cond, cal_ctx, seed=0)
            pipe.step(live.rays(cam.chunk("idle")))
            pipe.step(live.rays(cam.chunk("idle")))
        if sage_vscale:
            validate_sage_vscale_calibration(pipe.dit)
        # drop the warmup KV cache so the first world's pipe.start does
        # not transiently double the ring allocation
        pipe.cache = None
        torch.cuda.empty_cache()
        # Scale calibration is eager pre-compilation setup, not part of the
        # compile-phase fragmentation window that total_chunks protects against.
        pipe.total_chunks = 0
    compile_mode = values["B16_COMPILE"]
    aux_mode = values["B16_COMPILE_AUX"]
    configure_compile(compile_mode, aux_mode)
    pipe.dit = compile_dit_if_enabled(pipe.dit, compile_mode)
    pipe.decoder = compile_auxiliary_if_enabled(
        pipe.refiner.net, pipe.decoder, aux_mode)
    if compile_mode != "0" or aux_mode != "0":
        # Warm the compiled graphs before accepting clients: compilation and
        # CUDA-graph capture happen inside the first generation chunks and
        # would otherwise freeze the event loop for minutes mid-session.
        warm_ctx = text_context(
            t5, values["B16_CAL_PROMPT"],
            "cpu").to(device)
        # cover every attention length: fill the ring and step past the
        # first eviction, or those graphs compile mid-session instead
        # Online LoSA compiles additional mass-selection and sparse-attention
        # graphs when it first activates, then when the first measured physical
        # ring slot is reused. Cover that first sparse reuse in warmup rather
        # than stalling a user session mid-stream.
        chunks = compile_warmup_chunks(
            pipe.cache_frames, pipe.chunk, pipe.sink_frames,
            losa_mode=values["B16_LOSA"],
            losa_start=values["B16_LOSA_START"],
            override=values["B16_SERVER_WARMUP_CHUNKS"])
        lat = chunks * pipe.chunk
        pipe.start(torch.zeros(20, lat, 58, 104), warm_ctx, seed=0)
        cam, live = KeyboardCamera(), LiveCamera(device=device)
        for _ in range(chunks):
            pipe.step(live.rays(cam.chunk("idle")))
        # Keep the warmup cache/refiner alive: CUDA graphs capture their
        # backing storage by address, and subsequent pipe.start calls reuse
        # that storage after resetting only the logical cache state.
        torch.cuda.empty_cache()

    def vae_factory():
        return WanVAEEncoder(values["B16_VAE_ID"],
                             subfolder=values["B16_VAE_SUBFOLDER"],
                             device=device)
    session = Session(pipe, t5, None, device, vae_factory=vae_factory,
                      camera_turn_deg=values["B16_CAMERA_TURN_DEG"])

    async def serve():
        async with websockets.serve(lambda ws: handle(ws, session),
                                    values["B16_HOST"],
                                    values["B16_PORT"],
                                    process_request=_http,
                                    # generation blocks the loop for a whole
                                    # chunk, so keepalive pings would time out
                                    ping_interval=None,
                                    max_size=MAX_WS_MESSAGE):
            await asyncio.Future()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
