# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Flow-matching denoise schedule.

Rectified-flow sigma grid ``x_t = (1 - sigma) x_0 + sigma * noise`` with the
shift transform used by Wan2.1, plus the fixed few-step schedule the realtime
generator samples from it (timesteps at quarter-grid spacing up to 3/4 of the
training range, e.g. 4 steps -> t ~ 0, 250, 500, 750).
"""
from __future__ import annotations

import torch

__all__ = ["flow_grid", "step_schedule"]


def flow_grid(num_train_timesteps=1000, shift=1.0):
    """Shifted sigma grid over the training timesteps.

    Returns ``(sigmas, timesteps)`` with ``timesteps = sigmas *
    num_train_timesteps``; ``sigmas`` goes from 1 towards 0 (0 excluded),
    warped by ``sigma' = shift * sigma / (1 + (shift - 1) * sigma)``.
    """
    sigmas = torch.linspace(1.0, 0.0, num_train_timesteps + 1)[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return sigmas, sigmas * num_train_timesteps


def step_schedule(steps=4, *, num_train_timesteps=1000, shift=1.0, last=750,
                  indices=None):
    """The fixed few-step schedule: ``steps`` entries of the grid at
    ``round(linspace(0, last, steps))`` — or explicit ``indices`` when
    given; each step's sigma is the grid entry nearest its timestep.
    Returns ``(timesteps, sigmas)``."""
    sigmas, grid = flow_grid(num_train_timesteps, shift)
    if indices is None:
        indices = [round(i) for i in torch.linspace(0, last, steps).tolist()]
    else:
        indices = [int(i) for i in indices]
    timesteps = grid[indices]
    sigma_per_step = [sigmas[torch.argmin((grid - t).abs())] for t in timesteps]
    return tuple(int(t) for t in timesteps), sigma_per_step
