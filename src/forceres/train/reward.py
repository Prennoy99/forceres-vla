"""Training reward. May use simulator truth, because the policy never sees it."""

from __future__ import annotations

import numpy as np

MAX_EXCESS = 2.0


def step_reward(success: bool, correction, contact_force: float, cfg: dict, task: str) -> float:
    """`correction` is the policy output in [-1, 1], before scaling and clipping (D-013).
    `contact_force` is the true force averaged over the control step (D-025)."""
    threshold = cfg["force_threshold_n"][task]
    excess = np.clip((contact_force - threshold) / threshold, 0.0, MAX_EXCESS)
    return float(
        cfg["success"] * success
        - cfg["residual_penalty"] * np.mean(np.square(correction))
        - cfg["force_penalty"] * excess
    )
