# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Math checks for b16.camera (no model weights or upstream code needed)."""
import numpy as np
import pytest
import torch
from b16.camera import interpolate_poses, plucker_dit_input, plucker_embeddings, relative_poses, transform_intrinsics

H, W = 464, 832
K = torch.tensor([[500.0, 500.0, 415.5, 231.5]])  # principal point on a pixel center


def _pose(rot=np.eye(3), t=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = t
    return m


def test_transform_intrinsics_single_stage():
    # 480x832 -> 464x832: fy and cy scale by 464/480, fx and cx unchanged
    out = transform_intrinsics(K, height_org=480, width_org=832, height_resize=H,
                               width_resize=W, height_final=H, width_final=W)
    assert out.shape == (1, 4)
    assert out[0, 0].item() == pytest.approx(500.0)
    assert out[0, 1].item() == pytest.approx(500.0 * 464 / 480)
    assert out[0, 2].item() == pytest.approx(415.5)
    assert out[0, 3].item() == pytest.approx(231.5 * 464 / 480)


def test_plucker_identity_pose():
    rays = plucker_embeddings(torch.eye(4)[None], K, H, W)
    assert rays.shape == (1, H, W, 6)
    # camera at origin -> zero moments everywhere
    assert rays[..., :3].abs().max() == 0
    # optical center pixel (u=cx, v=cy) points along +z
    center = rays[0, int(K[0, 3]), int(K[0, 2]), 3:]
    assert torch.allclose(center, torch.tensor([0.0, 0.0, 1.0]), atol=1e-4)


def test_plucker_origin_and_direction():
    pose = _pose(t=(1.0, 0.0, 0.0))  # camera 1m to the right
    rays = plucker_embeddings(torch.from_numpy(pose).float()[None], K, H, W)
    # channels are [origin, direction]: origin is the pose translation everywhere
    o = rays[0, int(K[0, 3]), int(K[0, 2]), :3]
    assert torch.allclose(o, torch.tensor([1.0, 0, 0]), atol=1e-5)
    d = rays[0, int(K[0, 3]), int(K[0, 2]), 3:]
    assert torch.allclose(d, torch.tensor([0.0, 0.0, 1.0]), atol=1e-4)
    # unit directions everywhere
    assert torch.allclose(rays[..., 3:].norm(dim=-1), torch.ones(H, W), atol=1e-4)


def test_plucker_world_rotation():
    # yaw 90 degrees: camera +z ray maps to world +x
    rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    rays = plucker_embeddings(torch.from_numpy(_pose(rot)).float()[None], K, H, W)
    d = rays[0, int(K[0, 3]), int(K[0, 2]), 3:]
    assert torch.allclose(d, torch.tensor([1.0, 0.0, 0.0]), atol=1e-4)


def test_relative_poses_reconstruct_chain():
    poses = torch.from_numpy(np.stack([
        _pose(t=(0, 0, 0)),
        _pose(t=(0, 0, 1)),
        _pose(t=(0, 0, 3)),
    ])).float()
    rel = relative_poses(poses.clone())
    # translations normalized: largest |t| is 1  (raw motions are z=0,1,2 -> /2)
    assert rel[:, :3, 3].norm(dim=-1).max().item() == pytest.approx(1.0)
    assert torch.allclose(rel[2, :3, 3], torch.tensor([0., 0., 1.0]), atol=1e-6)
    assert torch.allclose(rel[1, :3, 3], torch.tensor([0., 0., 0.5]), atol=1e-6)
    # frame-to-frame relation holds: T[i] = T[i-1] @ rel[i] (up to the shared scale)
    raw1 = torch.linalg.inv(poses[0]) @ poses[1]
    assert torch.allclose(rel[1, :3, :3], raw1[:3, :3], atol=1e-6)
    assert torch.allclose(rel[1, :3, 3] * 2, raw1[:3, 3], atol=1e-6)


def test_relative_poses_first_frame_identity():
    poses = torch.from_numpy(np.stack([_pose(t=(5, 0, 0)), _pose(t=(6, 0, 0))])).float()
    rel = relative_poses(poses)
    # entry 0 is forced to the identity, like upstream compute_relative_poses
    assert torch.allclose(rel[0], torch.eye(4), atol=1e-6)


def test_interpolate_endpoints_exact():
    rots = np.stack([np.eye(3), np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])])
    trans = np.array([[0., 0., 0.], [0., 0., 4.]])
    out = interpolate_poses(np.array([0, 10]), rots, trans, np.array([0, 10]))
    assert np.allclose(out[0, :3, :3], rots[0], atol=1e-9)
    assert np.allclose(out[-1, :3, :3], rots[1], atol=1e-6)
    assert np.allclose(out[-1, :3, 3], trans[1])


def test_interpolate_midpoint_lerp_and_slerp():
    rots = np.stack([np.eye(3), np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])])  # 90deg yaw
    trans = np.array([[0., 0., 0.], [0., 0., 4.]])
    out = interpolate_poses(np.array([0, 10]), rots, trans, np.array([5]))
    assert np.allclose(out[0, :3, 3], [0, 0, 2])
    r = out[0, :3, :3]
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)  # still a rotation
    assert np.isclose(np.linalg.det(r), 1.0, atol=1e-9)
    # halfway yaw = 45 degrees
    assert np.isclose(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)), np.pi / 4, atol=1e-6)


def test_plucker_dit_input_shape():
    poses = torch.eye(4).repeat(4, 1, 1)
    ks = K.repeat(4, 1)
    out = plucker_dit_input(poses, ks, H, W)
    assert out.shape == (1, 384, 4, 58, 104)
