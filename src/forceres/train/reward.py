"""Training reward. May use simulator truth, because the policy never sees it."""

from __future__ import annotations

import numpy as np

MAX_EXCESS = 2.0


DRAWER_TRAVEL_M = 0.14  # how far the drawer has to open for success
# The square in front of the stove that the plate's centre has to reach, in the robot base frame.
PLATE_GOAL_XY = np.array([0.61, 0.21])
PLATE_GOAL_HALF_M = 0.04


def task_progress(task: str, start, target) -> float:
    """How much of the task is done, from the tracked point's true position. 0 at the start.

    Pushing the plate past its goal lowers the value again, so overshooting costs reward."""
    if task == "drawer":
        return float(np.clip((target[1] - start[1]) / DRAWER_TRAVEL_M, 0.0, 1.0))
    if task == "plate":
        before, now = _plate_distance(start), _plate_distance(target)
        return float(np.clip(1.0 - now / before, 0.0, 1.0)) if before > 0 else 1.0
    return 0.0  # the knob is on hold (D-024)


def _plate_distance(position) -> float:
    """Horizontal distance from the plate's centre to the edge of the goal square, 0 inside."""
    outside = np.abs(np.asarray(position)[:2] - PLATE_GOAL_XY) - PLATE_GOAL_HALF_M
    return float(np.linalg.norm(np.maximum(outside, 0.0)))


def step_reward(
    success: bool, progress_made: float, correction, contact_force: float, cfg: dict, task: str
) -> float:
    """`progress_made` is this step's change in task progress. `correction` is the policy output
    in [-1, 1], before scaling and clipping (D-013). `contact_force` is the true force averaged
    over the control step (D-025)."""
    threshold = cfg["force_threshold_n"][task]
    excess = np.clip((contact_force - threshold) / threshold, 0.0, MAX_EXCESS)
    return float(
        cfg["success"] * success
        + cfg["progress"] * progress_made
        - cfg["residual_penalty"] * np.mean(np.square(correction))
        - cfg["force_penalty"] * excess
    )
