# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""GPU-free mock server for developing the interactive browser UI.

Run with ``B16_MOCK_MS=800 PYTHONPATH=engine:app python -m b16_app.mock_server``.
It speaks the same websocket protocol as ``b16_app.server`` but emits moving
flat-color frames instead of world-model output.
"""
from __future__ import annotations

import asyncio
import time

import torch
from b16 import flags
from b16.conditioning import latent_count

from .server import MAX_WS_MESSAGE, _http, handle

_WIDTH, _HEIGHT = 416, 232
_VEC = {
    "idle": (0, 0, 0), "forward": (0, 0, 1), "backward": (0, 0, -1),
    "left": (-1, 0, 0), "right": (1, 0, 0),
    "up": (0, -1, 0), "down": (0, 1, 0),
    "yaw_left": (-1, 0, 0), "yaw_right": (1, 0, 0),
    "pitch_up": (0, -0.7, 0), "pitch_down": (0, 0.7, 0),
}


class MockPipe:
    chunk = 4

    def __init__(self):
        self.chunk_index = 0
        self.num_chunks = 16


class MockSession:
    def __init__(self):
        self.pipe = MockPipe()
        self.started = False
        self.device = "cpu"
        self.delay = flags.float_("B16_MOCK_MS") / 1000.0

    def start(self, prompt, image=None, seed=0, frames=256):
        del prompt, image, seed
        self.pipe.chunk_index = 0
        latents = latent_count(frames)
        latents = -(-latents // self.pipe.chunk) * self.pipe.chunk
        if latents < self.pipe.chunk:
            raise ValueError("frames is shorter than one chunk")
        self.pipe.num_chunks = latents // self.pipe.chunk
        self.started = True

    def step(self, actions):
        if self.pipe.chunk_index >= self.pipe.num_chunks:
            raise RuntimeError("horizon reached")
        time.sleep(self.delay)
        chunk = self.pipe.chunk_index
        self.pipe.chunk_index += 1
        if isinstance(actions, str):
            actions = (actions,)
        dx = sum(_VEC.get(action, (0, 0, 0))[0] for action in actions)
        dy = sum(_VEC.get(action, (0, 0, 0))[1] for action in actions)
        dz = sum(_VEC.get(action, (0, 0, 0))[2] for action in actions)
        frames = torch.zeros(16, 3, _HEIGHT, _WIDTH)
        yy = torch.linspace(0, 1, _HEIGHT).view(1, 1, _HEIGHT, 1)
        xx = torch.linspace(0, 1, _WIDTH).view(1, 1, 1, _WIDTH)
        frames[:, 0] = 0.15 + 0.35 * xx
        frames[:, 1] = 0.12 + 0.30 * yy
        frames[:, 2] = 0.25 + 0.25 * (1 - xx)
        for t in range(16):
            travel = chunk * 16 + t
            size = max(12, int(30 + dz * (travel % 32)))
            cx = int(_WIDTH // 2 + dx * (t - 8) * 5)
            cy = int(_HEIGHT // 2 + dy * (t - 8) * 5)
            x0, x1 = max(0, cx - size), min(_WIDTH, cx + size)
            y0, y1 = max(0, cy - size), min(_HEIGHT, cy + size)
            if x0 < x1 and y0 < y1:
                frames[t, :, y0:y1, x0:x1] = 0.85
        return frames.sub_(0.5).mul_(2.0)


def main():
    import websockets

    flags.validate_all(check_compatibility=False)
    session = MockSession()

    async def serve():
        async with websockets.serve(lambda ws: handle(ws, session),
                                    flags.str_("B16_HOST"),
                                    flags.int_("B16_PORT"),
                                    process_request=_http,
                                    max_size=MAX_WS_MESSAGE):
            await asyncio.Future()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
