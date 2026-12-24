"""Training reward. May use simulator truth, because the policy never sees it."""

from __future__ import annotations

import numpy as np

MAX_EXCESS = 2.0


DRAWER_TRAVEL_M = 0.14  # how far the drawer has to open for success


def task_progress(task: str, start, target) -> float:
    """How much of the task is done, from the tracked point's true position. 0 at the start."""
    if task == "drawer":
        return float(np.clip((target[1] - start[1]) / DRAWER_TRAVEL_M, 0.0, 1.0))
    return 0.0  # the plate's measure comes with its training (M5b)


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
