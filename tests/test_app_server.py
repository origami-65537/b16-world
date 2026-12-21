import asyncio
import io
import json
import lzma
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from b16_app.mock_server import MockSession  # noqa: E402
from b16_app.server import Runner, _load_torch_file  # noqa: E402


class FakePipe:
    chunk = 4
    num_chunks = 4

    def __init__(self):
        self.chunk_index = 0


class FakeSession:
    def __init__(self):
        self.pipe = FakePipe()
        self.started = True

    def start(self, prompt, image, seed, frames):
        del prompt, image, seed, frames
        self.pipe.chunk_index = 0
        self.started = True

    def step(self, actions):
        assert isinstance(actions, tuple)
        assert all(action in {"idle", "forward", "yaw_right"} for action in actions)
        self.pipe.chunk_index += 1
        return torch.zeros(16, 3, 8, 8)


class FakeWS:
    def __init__(self):
        self.messages = []

    async def send(self, raw):
        if isinstance(raw, bytes):
            head_len = int.from_bytes(raw[:2], "big")
            msg = json.loads(raw[2:2 + head_len])
            msg["jpg_bytes"] = len(raw) - 2 - head_len
        else:
            msg = json.loads(raw)
        self.messages.append(msg)

    def of_type(self, kind):
        return [m for m in self.messages if m["type"] == kind]


async def wait_for(pred, timeout=2.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if pred():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition did not become true")


def test_runner_waits_for_display_ack():
    async def run():
        session = FakeSession()
        ws = FakeWS()
        runner = Runner(session)
        task = asyncio.create_task(runner._generate(ws))
        await wait_for(lambda: len(ws.of_type("applied")) == 2)
        await wait_for(lambda: len(ws.of_type("frame")) == 32)
        await asyncio.sleep(0.02)
        assert len(ws.of_type("applied")) == 2  # one-chunk lookahead, then backpressure
        assert ws.of_type("stats")[0]["gen_ms"] >= 0
        assert ws.of_type("frame")[0]["jpg_bytes"] > 0
        assert "send_ms" in ws.of_type("stats")[0]

        runner.mark_displayed(-1, 0)
        await asyncio.sleep(0.02)
        assert len(ws.of_type("applied")) == 2  # wrong chunks are ignored

        runner.mark_displayed(0, -1)
        await asyncio.sleep(0.02)
        assert len(ws.of_type("applied")) == 2  # wrong epochs are ignored

        runner.mark_displayed(0, 0)
        await wait_for(lambda: len(ws.of_type("applied")) == 3)
        await runner.stop(wait=True)
        await task

    asyncio.run(run())


def test_restart_ignores_prior_run_ack():
    async def run():
        session = FakeSession()
        ws = FakeWS()
        runner = Runner(session)

        await runner.start(ws, "x")
        await wait_for(lambda: len(ws.of_type("applied")) >= 1)
        await wait_for(lambda: len(ws.of_type("frame")) >= 16)
        assert ws.of_type("applied")[0]["epoch"] == 1

        await runner.stop(wait=True)
        await runner.start(ws, "x")
        await wait_for(
            lambda: any(m["epoch"] == 2 for m in ws.of_type("applied"))
        )

        def epoch2():
            return [m for m in ws.of_type("applied") if m["epoch"] == 2]

        before = len(epoch2())
        runner.mark_displayed(0, 1)
        await asyncio.sleep(0.02)
        assert len(epoch2()) == before  # prior run ack is ignored

        runner.mark_displayed(0, 2)
        await wait_for(lambda: len(epoch2()) == before + 1)
        await runner.stop(wait=True)

    asyncio.run(run())


def test_runner_rejects_unknown_input():
    runner = Runner(FakeSession())
    with pytest.raises(ValueError):
        runner.set_input("fly")


def test_runner_accepts_combined_input():
    runner = Runner(FakeSession())
    runner.set_input(["forward", "yaw_right"])
    assert runner.actions == ("forward", "yaw_right")
    runner.set_input("forward,yaw_right")
    assert runner.actions == ("forward", "yaw_right")
    runner.set_input([])
    assert runner.actions == ("idle",)


def test_mock_chunk_count_matches_real_latent_rounding():
    session = MockSession()
    session.start("x", frames=29)
    assert session.pipe.num_chunks == 2


def test_mock_session_extended_actions_move_preview():
    idle = MockSession()
    idle.delay = 0
    idle.start("x", frames=29)
    idle_frames = idle.step("idle")
    for action in ("up", "down", "pitch_up", "pitch_down"):
        session = MockSession()
        session.delay = 0
        session.start("x", frames=29)
        frames = session.step(action)
        assert not torch.equal(frames, idle_frames)
        ys, _ = torch.where(frames[-1, 0] > 0.5)
        center_y = ys.float().mean().item()
        if action.endswith("up"):
            assert center_y < 232 / 2
        else:
            assert center_y > 232 / 2


def test_mock_session_combines_input_actions():
    session = MockSession()
    session.delay = 0
    session.start("x", frames=29)
    frames = session.step(("forward", "right"))
    assert frames.shape == (16, 3, 232, 416)
    assert frames[0].max() > 0


def test_load_torch_file_supports_xz(tmp_path):
    payload = {"x": torch.arange(4)}
    raw = io.BytesIO()
    torch.save(payload, raw)
    path = tmp_path / "payload.pt.xz"
    path.write_bytes(lzma.compress(raw.getvalue()))

    loaded = _load_torch_file(path)
    assert torch.equal(loaded["x"], payload["x"])
