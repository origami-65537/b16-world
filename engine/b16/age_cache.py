"""Derived layout for the temporal-keyframe age cache."""

from dataclasses import dataclass

from .config import CHUNK


@dataclass(frozen=True)
class AgeCacheLayout:
    """Token geometry of the reduced timesparse attention cache.

    ``history_tokens`` holds one chunk of frame-aligned selected history plus
    a thin strided prefix. That prefix is exactly the padding needed so the
    current chunk starts on a 64-token Sage block boundary.
    """

    history_tokens: int
    current_offset: int
    capacity: int

    @classmethod
    def timesparse(cls, frame_tokens, chunk_frames=CHUNK):
        n = chunk_frames * frame_tokens
        pad = (64 - (2 * n) % 64) % 64
        history = n + pad
        current = history + n
        return cls(history, current, current + n)
