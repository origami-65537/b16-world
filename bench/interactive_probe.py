# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Probe interactive-server generation and simulated 16 fps playback timing."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import websockets

FRAME_SECONDS = 0.0625
FRAMES_PER_CHUNK = 16


def _message(raw):
    if isinstance(raw, bytes):
        head_len = int.from_bytes(raw[:2], "big")
        return json.loads(raw[2:2 + head_len]), raw[2 + head_len:]
    return json.loads(raw), None


async def probe(args):
    queue = asyncio.Queue()
    stats = []
    displayed = []
    start_play = asyncio.Event()
    done = asyncio.Event()
    error = []
    t0 = time.monotonic()

    async with websockets.connect(args.url, max_size=100 * 1024 * 1024) as ws:
        async def reader():
            async for raw in ws:
                msg, payload = _message(raw)
                kind = msg.get("type")
                if kind == "frame":
                    if payload is not None and args.save_frames:
                        path = args.save_frames / f"chunk{msg['chunk']:02d}-frame{msg['index']:02d}.jpg"
                        path.write_bytes(payload)
                    queue.put_nowait(msg)
                    if (msg.get("last")
                            and msg.get("chunk") == args.prebuffer_chunks - 1):
                        start_play.set()
                elif kind == "stats":
                    msg["at"] = time.monotonic() - t0
                    stats.append(msg)
                elif kind == "error":
                    error.append(msg.get("message", "server error"))
                    done.set()
                elif kind == "done":
                    done.set()

        async def player():
            await start_play.wait()
            next_t = time.monotonic()
            target = args.chunks * FRAMES_PER_CHUNK
            while len(displayed) < target and not done.is_set():
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=30)
                except asyncio.TimeoutError:
                    error.append("timed out waiting for a frame")
                    break
                next_t = max(next_t, time.monotonic())
                await asyncio.sleep(max(0, next_t - time.monotonic()))
                displayed.append({
                    "at": time.monotonic() - t0,
                    "chunk": msg["chunk"],
                    "index": msg["index"],
                })
                if msg.get("last"):
                    await ws.send(json.dumps({
                        "type": "displayed",
                        "chunk": msg["chunk"],
                        "epoch": msg["epoch"],
                    }))
                next_t += FRAME_SECONDS
            done.set()

        reader_task = asyncio.create_task(reader())
        player_task = asyncio.create_task(player())
        if args.actions != ["idle"]:
            # The runner keeps the latest input across start; sending it first
            # avoids racing generation of the initial chunk.
            await ws.send(json.dumps({"type": "input", "actions": args.actions}))
        await ws.send(json.dumps({
            "type": "start",
            "prompt": args.prompt,
            "seed": args.seed,
            "frames": args.frames,
            "image": None,
        }))
        try:
            await asyncio.wait_for(done.wait(), timeout=args.timeout)
        except asyncio.TimeoutError:
            error.append(f"probe timed out after {args.timeout}s")
        try:
            await ws.send(json.dumps({"type": "stop"}))
        except Exception:
            pass
        reader_task.cancel()
        player_task.cancel()

    intervals = [b["at"] - a["at"] for a, b in zip(displayed, displayed[1:])]
    result = {
        "stats": stats,
        "displayed": displayed,
        "errors": error,
        "summary": {
            "stats_count": len(stats),
            "display_count": len(displayed),
            "display_ms_avg": round(1000 * sum(intervals) / len(intervals), 1) if intervals else None,
            "display_ms_min": round(1000 * min(intervals), 1) if intervals else None,
            "display_ms_max": round(1000 * max(intervals), 1) if intervals else None,
            "slow_intervals_ms": [round(1000 * x, 1) for x in intervals if x > 0.075],
        },
    }
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f)
    print(json.dumps(result["summary"], indent=2))
    print("gen/gpu/jpeg/send", [
        (x.get("gen_ms"), x.get("gpu_ms"), x.get("jpeg_ms"), x.get("send_ms"))
        for x in stats[:args.chunks]
    ])
    if error:
        print("errors", error)
    return 1 if error else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:8160/")
    parser.add_argument("--prompt", default="a stonehenge in a grassy field")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=512)
    parser.add_argument("--chunks", type=int, default=20)
    parser.add_argument("--actions", type=lambda value: value.split(","), default=["idle"],
                        help="comma-separated camera actions held from the first chunk")
    parser.add_argument("--save-frames", type=Path,
                        help="directory for per-frame JPEG payloads")
    parser.add_argument("--prebuffer-chunks", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=150)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not 1 <= args.prebuffer_chunks <= 2:
        raise ValueError("the current server backpressure protocol supports prebuffer 1 or 2")
    if args.save_frames:
        args.save_frames.mkdir(parents=True, exist_ok=True)
    raise SystemExit(asyncio.run(probe(args)))


if __name__ == "__main__":
    main()
