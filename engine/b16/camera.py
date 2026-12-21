# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Camera conditioning math: intrinsics rescaling, Pluecker ray embeddings,
relative camera poses and camera-path interpolation.

Clean-room implementation of the ``wan.utils.cam_utils`` surface used by the
reference pipeline, written from the documented math — the pinhole camera
model, Pluecker ray coordinates, relative camera-to-world transforms and
quaternion slerp — not from the upstream source.

Conventions (OpenCV camera model: +x right, +y down, +z forward; poses are
camera-to-world matrices):

* ``transform_intrinsics`` rescales (fx, fy, cx, cy) through a two-stage
  resize (source -> intermediate -> final), proportional on each axis.
* ``plucker_embeddings`` returns per-pixel ray coordinates
  ``[origin(3), direction(3)]`` with ``origin`` the relative pose's
  translation and ``direction`` the unit ray rotated into the chunk-local
  frame, evaluated at pixel centers. NOTE: the channel order and pixel-center convention are the
  standard ones; verify against the upstream checkpoint in the dev-time
  equivalence test before trusting conditioning output.
* ``relative_poses`` turns a pose chain into frame-to-frame relative poses
  and normalizes translations so the largest one has unit length (the
  normalization the reference applies per trajectory / per chunk).
* ``interpolate_poses`` resamples a camera path: linear translation and
  quaternion slerp rotation between bracketing keyframes.
"""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["transform_intrinsics", "plucker_embeddings", "relative_poses",
           "interpolate_poses", "plucker_dit_input"]


def transform_intrinsics(ks, *, height_org, width_org, height_resize, width_resize,
                         height_final, width_final):
    """Rescale intrinsics ``[N, 4]`` (fx, fy, cx, cy) for a two-stage resize.

    Each stage scales ``fx``/``cx`` by the width ratio and ``fy``/``cy`` by the
    height ratio; when the intermediate size equals the final size this reduces
    to a single source -> final rescale.
    """
    ks = torch.as_tensor(ks, dtype=torch.float32).clone()
    sx = width_resize / width_org
    sy = height_resize / height_org
    ks[:, 0] *= sx  # fx
    ks[:, 1] *= sy  # fy
    # the second stage is a center crop, not a rescale: the principal point
    # shifts by the cropped margin
    ks[:, 2] = ks[:, 2] * sx - (width_resize - width_final) / 2
    ks[:, 3] = ks[:, 3] * sy - (height_resize - height_final) / 2
    return ks


def plucker_embeddings(relative_poses, intrinsics, height, width):
    """Per-pixel rays ``[B, height, width, 6]`` = [origin, direction].

    ``relative_poses``: ``[B, 4, 4]`` camera-to-world poses expressed in the
    chunk-local frame; ``intrinsics``: ``[B, 4]`` (fx, fy, cx, cy).
    """
    poses = torch.as_tensor(relative_poses, dtype=torch.float32)
    ks = torch.as_tensor(intrinsics, dtype=torch.float32,
                         device=poses.device)
    rot, trans = poses[:, :3, :3], poses[:, :3, 3]
    v = torch.arange(height, dtype=torch.float32, device=poses.device) + 0.5
    u = torch.arange(width, dtype=torch.float32, device=poses.device) + 0.5
    # rays in camera coordinates, unit length: normalize(K^-1 [u, v, 1])
    x = (u[None, None, :] - ks[:, 2, None, None]) / ks[:, 0, None, None]
    y = (v[None, :, None] - ks[:, 3, None, None]) / ks[:, 1, None, None]
    x, y = x.expand(-1, height, -1), y.expand(-1, -1, width)
    ones = torch.ones_like(x)
    dirs_cam = torch.stack([x, y, ones], dim=-1)
    dirs_cam = torch.nn.functional.normalize(dirs_cam, dim=-1)  # [B, H, W, 3]
    # channel layout is [origin, direction]: the relative pose's translation
    # and its rotation applied to the camera-frame rays (not a moment t x d)
    dirs = torch.einsum("bji,bhwi->bhwj", rot, dirs_cam)  # R_rel @ d_cam
    rays_o = trans[:, None, None, :].expand_as(dirs)
    return torch.cat([rays_o, dirs], dim=-1)  # [B, H, W, 6]


def plucker_dit_input(relative_poses, intrinsics, height, width):
    """Pluecker rays reshaped to the DiT input layout ``[1, 6*64, B, H/8, W/8]``.

    Groups each 8x8 pixel block (the VAE/patch grid cell) into the channel axis:
    ``[B, H, W, 6] -> [6, 8, 8, B, H/8, W/8] -> [1, 384, B, H/8, W/8]``.
    """
    rays = plucker_embeddings(relative_poses, intrinsics, height, width)
    batch = rays.shape[0]
    rays = rays.reshape(batch, height // 8, 8, width // 8, 8, 6)
    rays = rays.permute(5, 2, 4, 0, 1, 3)
    return rays.reshape(1, 6 * 64, batch, height // 8, width // 8)


def relative_poses(poses, *, framewise=True):
    """Relative camera-to-world poses ``[N, 4, 4]`` -> ``[N, 4, 4]`` float32.

    With ``framewise=True``, entry ``i`` is the motion from frame ``i - 1`` to
    frame ``i`` (``inv(T[i-1]) @ T[i]``) and entry 0 is the identity. With
    ``framewise=False``, every entry is expressed relative to the first pose
    (``inv(T[0]) @ T[i]``). Translations are then scaled so the largest one has
    unit length — the same normalization the reference applies to a trajectory
    (whole path) or a live chunk (per chunk).
    """
    poses = torch.as_tensor(poses, dtype=torch.float32)
    if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
        raise ValueError(f"expected [N, 4, 4] poses, got {tuple(poses.shape)}")
    if framewise:
        rel = poses.clone()
        rel[0] = torch.eye(4, device=rel.device, dtype=rel.dtype)
        rel[1:] = torch.linalg.inv(poses[:-1]) @ poses[1:]
    else:
        rel = torch.linalg.inv(poses[:1]) @ poses
    scale = rel[:, :3, 3].norm(dim=-1).max()
    if scale > 0:
        rel[:, :3, 3] /= scale
    return rel


def _mat_to_quat(rot):
    """Rotation matrix [3, 3] -> quaternion [4] (w, x, y, z), unit trace trick."""
    m = np.asarray(rot, dtype=np.float64)
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                      (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = np.zeros(4)
        q[0] = (m[k, j] - m[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (m[j, i] + m[i, j]) / s
        q[k + 1] = (m[k, i] + m[i, k]) / s
    return q / np.linalg.norm(q)


def _quat_to_mat(q):
    """Quaternion [4] (w, x, y, z) -> rotation matrix [3, 3]."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _slerp(q0, q1, alpha):
    """Shortest-path quaternion slerp; q0/q1 need not share a hemisphere."""
    if np.dot(q0, q1) < 0:
        q1 = -q1
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / np.sin(theta)


def interpolate_poses(src_indices, src_rot_mat, src_trans_vec, tgt_indices):
    """Resample a camera path: ``[M, 4, 4]`` float64 poses at ``tgt_indices``.

    ``src_rot_mat``: ``[N, 3, 3]`` rotations, ``src_trans_vec``: ``[N, 3]``
    translations at ``src_indices`` (sorted). Translation is lerped between the
    bracketing keyframes; rotation follows quaternion slerp.
    """
    src_indices = np.asarray(src_indices, dtype=np.float64)
    rots = np.asarray(src_rot_mat, dtype=np.float64)
    trans = np.asarray(src_trans_vec, dtype=np.float64)
    tgt_indices = np.asarray(tgt_indices, dtype=np.float64)
    if not (len(src_indices) == len(rots) == len(trans)):
        raise ValueError("src_indices, src_rot_mat and src_trans_vec must share length")
    if len(src_indices) < 2:
        raise ValueError("at least two source keyframes are required")
    quats = np.stack([_mat_to_quat(r) for r in rots])
    out = np.empty((len(tgt_indices), 4, 4), dtype=np.float64)
    for i, t in enumerate(tgt_indices):
        seg = int(np.searchsorted(src_indices, t, side="right")) - 1
        seg = min(max(seg, 0), len(src_indices) - 2)
        span = src_indices[seg + 1] - src_indices[seg]
        alpha = 0.0 if span == 0 else (t - src_indices[seg]) / span
        alpha = float(np.clip(alpha, 0.0, 1.0))
        out[i, :3, :3] = _quat_to_mat(_slerp(quats[seg], quats[seg + 1], alpha))
        out[i, :3, 3] = trans[seg] + alpha * (trans[seg + 1] - trans[seg])
        out[i, 3] = (0.0, 0.0, 0.0, 1.0)
    return out
