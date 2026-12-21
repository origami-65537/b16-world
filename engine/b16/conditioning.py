# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Apple-Sample-Code
#
# This file contains code derived from Apple Inc.'s FastFrames. Original Apple
# code remains under the Apple Sample Code License (see the packaged copy at
# `b16/licenses/AppleSampleCode.txt`); modifications by origami-65537 are
# licensed under Apache-2.0.
"""Pipeline conditioning: prompt text, first image and camera path.

The prompt is a ``[512, 4096]`` umT5 embedding; the first image is a
``[20, latents, 58, 104]`` mask+VAE-latent tensor; the camera enters the DiT
as Pluecker rays of four latent frames at a time (``Trajectory`` replays a
recorded path, ``LiveCamera`` takes absolute poses chunk by chunk,
``KeyboardCamera`` maps keypress actions to such poses).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from .camera import interpolate_poses, plucker_dit_input, relative_poses, transform_intrinsics
from .config import CHUNK, DEFAULT_INTRINSICS, HEIGHT, LATENT_H, LATENT_W, TEXT_LEN, WIDTH

__all__ = ["text_context", "image_condition", "latent_count", "Trajectory",
           "LiveCamera", "KeyboardCamera", "ACTIONS"]


def text_context(encode, prompt, device):
    """umT5 embedding of ``prompt`` padded to ``[TEXT_LEN, 4096]`` BF16.

    ``encode`` maps a list of strings to a list of ``[L_i, 4096]`` embeddings
    (see ``encoders.T5TextEncoder``); any callable with that contract works.
    """
    raw = encode([prompt])[0].to(device)[:TEXT_LEN]
    return torch.cat(
        [raw, raw.new_zeros(TEXT_LEN - raw.shape[0], raw.shape[1])])


def image_condition(vae_encode, image, latents, device, *, allow_halfres_fallback=True):
    """First-image conditioning ``[20, latents, LATENT_H, LATENT_W]``.

    ``vae_encode`` maps a ``[3, F, H, W]`` video to ``[16, latents, 58, 104]``
    (see ``encoders.WanVAEEncoder``). The image is bicubic-resized on the CPU
    to ``HEIGHT x WIDTH`` and encoded followed by ``4 * (latents - 1)`` black
    frames, as the reference pipeline does.
    """
    if abs(image.width * HEIGHT / (image.height * WIDTH) - 1) > 0.05:
        warnings.warn(
            f"the {image.width}x{image.height} image is stretched to {WIDTH}x{HEIGHT}")
    pixels = torch.from_numpy(
        np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
    ).permute(2, 0, 1).sub_(0.5).div_(0.5)
    first = F.interpolate(pixels[None], size=(HEIGHT, WIDTH),
                          mode="bicubic").transpose(0, 1)
    video = torch.cat(
        [first, torch.zeros(3, 4 * (latents - 1), HEIGHT, WIDTH)], dim=1)
    try:
        # The transfer is part of the first attempt: for long horizons the
        # full-resolution input itself is large enough to OOM before encode.
        video = video.to(device)
        encoded = vae_encode(video)
        oom = False
    except torch.OutOfMemoryError:
        if not allow_halfres_fallback:
            raise
        oom = True
        try:
            del video
        except UnboundLocalError:
            pass
        del first
    if oom:
        # Full-resolution Wan VAE encode does not fit beside the CUDA-graph
        # interactive pipeline on a 16 GB card. Retry only after leaving the
        # except block: the active exception traceback can otherwise keep the
        # failed encoder's large activation frames alive during the retry.
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        hs, ws = HEIGHT // 2, WIDTH // 2
        small = F.interpolate(pixels[None], size=(hs, ws),
                              mode="bicubic").transpose(0, 1)
        video = torch.cat(
            [small, torch.zeros(3, 4 * (latents - 1), hs, ws)], dim=1).to(device)
        encoded = vae_encode(video)
        encoded = F.interpolate(encoded, size=(LATENT_H, LATENT_W),
                                mode="bilinear", align_corners=False)
    mask = torch.zeros(4, latents, LATENT_H, LATENT_W, device=device,
                     dtype=encoded.dtype)
    mask[:, 0] = 1
    return torch.cat([mask, encoded])


def latent_count(frames):
    """Latent frames generated for ``frames`` requested RGB frames."""
    latents = (frames - 1) // 4 + 1
    return latents - latents % CHUNK


def _lens(intrinsics, device):
    ks = transform_intrinsics(
        torch.as_tensor(np.asarray(intrinsics, dtype=np.float32)).reshape(-1, 4),
        height_org=480, width_org=832, height_resize=HEIGHT, width_resize=WIDTH,
        height_final=HEIGHT, width_final=WIDTH)
    return ks[:1].repeat(CHUNK, 1).to(device)


def _rays(relative, lens):
    """Pluecker rays of four relative poses -> ``[1, 384, CHUNK, 58, 104]``."""
    return plucker_dit_input(relative, lens, HEIGHT, WIDTH).to(torch.bfloat16)


class Trajectory:
    """A recorded camera path at the RGB frame rate.

    ``poses``: ``[N, 4, 4]`` OpenCV camera-to-world matrices; ``intrinsics``:
    ``[N, 4]`` or ``[4]`` (only the first row is used). The first ``frames``
    poses are resampled to one pose per latent frame and converted to
    normalized frame-to-frame motion over the whole path.
    """

    def __init__(self, poses, intrinsics, frames, device="cuda"):
        poses = np.asarray(poses)
        usable = (len(poses) - 1) // 4 * 4 + 1
        frames = min((frames - 1) // 4 * 4 + 1, usable)
        poses = poses[:frames]
        self.latents = latent_count(frames)
        if self.latents < CHUNK:
            raise ValueError(
                f"a trajectory of {frames} frames is shorter than one chunk")
        world = interpolate_poses(
            src_indices=np.linspace(0, frames - 1, frames),
            src_rot_mat=poses[:, :3, :3],
            src_trans_vec=poses[:, :3, 3],
            tgt_indices=np.linspace(0, frames - 1, self.latents))
        self.relative = relative_poses(world, framewise=True).to(device)
        self.lens = _lens(intrinsics, device)

    @property
    def num_chunks(self):
        return self.latents // CHUNK

    def rays(self, chunk):
        return _rays(self.relative[CHUNK * chunk:CHUNK * (chunk + 1)], self.lens)


class LiveCamera:
    """Absolute camera-to-world poses given four latent frames at a time.

    The frame-to-frame translations of each chunk are normalized by their
    maximum, so the direction of motion is kept but its speed is not.
    """

    def __init__(self, intrinsics=DEFAULT_INTRINSICS, device="cuda"):
        self.lens = _lens(intrinsics, device)
        self.previous = torch.eye(4, device=device)

    def reset(self):
        self.previous = torch.eye(4, device=self.previous.device)

    def rays(self, c2ws):
        """``c2ws``: ``[4, 4, 4]`` poses of the next four latent frames."""
        c2ws = torch.as_tensor(c2ws).to(device=self.previous.device,
                                        dtype=torch.float32)
        if tuple(c2ws.shape) != (CHUNK, 4, 4):
            raise ValueError(f"expected {CHUNK} 4x4 poses, got {tuple(c2ws.shape)}")
        relative = relative_poses(torch.cat((self.previous[None], c2ws)),
                                  framewise=True)[1:]
        self.previous = c2ws[-1].clone()
        return _rays(relative, self.lens)


def _rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# action -> (translation in camera coordinates, rotation); OpenCV axes:
# +z forward, +y down. LiveCamera normalizes translations, so only the
# direction of _STEP matters.
_STEP, _TURN = 0.08, math.radians(3.0)
ACTIONS = {
    "idle": None,
    "forward": ((0, 0, _STEP), None), "backward": ((0, 0, -_STEP), None),
    "left": ((-_STEP, 0, 0), None), "right": ((_STEP, 0, 0), None),
    "up": ((0, -_STEP, 0), None), "down": ((0, _STEP, 0), None),
    "yaw_left": (None, ("y", -_TURN)), "yaw_right": (None, ("y", _TURN)),
    "pitch_up": (None, ("x", _TURN)), "pitch_down": (None, ("x", -_TURN)),
}


class KeyboardCamera:
    """Keypress control: active actions move or turn the camera once per latent
    frame. ``chunk(actions)`` returns ``[4, 4, 4]`` poses for ``LiveCamera.rays``.

    ``actions`` may be one legacy action string or a collection of simultaneous
    actions, so diagonal movement and move-while-turning are representable.
    """

    def __init__(self, turn_degrees=3.0):
        if turn_degrees <= 0:
            raise ValueError("turn_degrees must be positive")
        self.turn = math.radians(turn_degrees)
        self.reset()

    def reset(self):
        self.c2w = np.eye(4)
        self.first = True

    def _apply(self, action):
        translation, rotation = ACTIONS[action]
        if rotation is not None:
            axis, angle = rotation
            angle = math.copysign(self.turn, angle)
            self.c2w[:3, :3] = self.c2w[:3, :3] @ _rotation(axis, angle)
        else:
            self.c2w[:3, 3] += self.c2w[:3, :3] @ np.asarray(translation,
                                                            dtype=np.float64)

    @staticmethod
    def normalize(actions):
        if isinstance(actions, str):
            actions = [x.strip() for x in actions.split(",")]
        try:
            actions = tuple(actions)
        except TypeError as exc:
            raise ValueError("actions must be an action string or collection") from exc
        unknown = [x for x in actions if x not in ACTIONS]
        if unknown:
            raise ValueError(f"unknown action {unknown[0]!r}; choose from {sorted(ACTIONS)}")
        active = set(x for x in actions if x != "idle")
        if not active:
            return ("idle",)
        return tuple(x for x in ACTIONS if x in active)

    def chunk(self, actions="idle"):
        actions = self.normalize(actions)
        idle = actions == ("idle",)
        poses = [self.c2w.copy()] if self.first or idle else []
        while len(poses) < CHUNK:
            if not idle:
                for action in actions:
                    self._apply(action)
            poses.append(self.c2w.copy())
        self.first = False
        return torch.from_numpy(np.stack(poses).astype(np.float32))
