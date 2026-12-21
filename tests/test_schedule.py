# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0

from b16.schedule import flow_grid, step_schedule


def test_flow_grid_shifted():
    sigmas, timesteps = flow_grid(1000, shift=1.0)
    assert sigmas[0] == 1.0 and sigmas[-1] < 0.01
    assert timesteps[0] == 1000.0
    # shift>1 warps sigmas up (more noise retained per step)
    s5, _ = flow_grid(1000, shift=5.0)
    assert s5[500] > sigmas[500]


def test_step_schedule_four_steps():
    timesteps, sigmas = step_schedule(4)
    assert timesteps == (1000, 750, 500, 250)
    assert len(sigmas) == 4
    for s in sigmas:
        assert 0 < float(s) <= 1
