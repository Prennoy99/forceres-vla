"""Ground-truth gripper contact force at every physics substep.

For evaluation and the training reward only (D-002, D-013); it never enters an observation.
"""

from __future__ import annotations

import numpy as np


def gripper_contact_force(model, data, gripper: np.ndarray, robot: np.ndarray) -> float:
    """Norm of the net contact force between the gripper and anything that is not the robot.

    `gripper` and `robot` are boolean masks over geoms. Forces between the fingers cancel out.
    """
    if data.ncon == 0:
        return 0.0
    import mujoco

    pairs = data.contact.geom
    on_gripper = gripper[pairs]
    relevant = np.flatnonzero(on_gripper.any(axis=1) & ~robot[pairs].all(axis=1))
    total, wrench = np.zeros(3), np.zeros(6)
    for i in relevant:
        mujoco.mj_contactForce(model, data, i, wrench)
        # Contact axes are the rows of `frame`; the force acts from geom1 on geom2.
        sign = -1.0 if on_gripper[i, 0] else 1.0
        total += sign * (data.contact.frame[i].reshape(3, 3).T @ wrench[:3])
    return float(np.linalg.norm(total))


class ContactForceRecorder:
    """Hooks a robosuite sim so that every physics substep is recorded."""

    def __init__(self, sim) -> None:
        self.model, self.data = sim.model._model, sim.data._data
        names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.gripper = np.array([n.startswith("gripper0") for n in names])
        self.robot = self.gripper | np.array([n.startswith("robot0") for n in names])
        self.substeps: list[float] = []
        self.sim, original = sim, sim.step

        def step(*args, **kwargs):
            original(*args, **kwargs)
            self.substeps.append(
                gripper_contact_force(self.model, self.data, self.gripper, self.robot)
            )

        sim.step = step

    def release(self) -> None:
        """Unhook. The hook refers to the simulator it sits on, so without this the old simulator
        stays in memory after a reset until Python's garbage collector happens to find it."""
        if self.sim is not None:
            del self.sim.step  # the class's own method is visible again
        self.sim = self.model = self.data = None

    def drain(self) -> np.ndarray:
        """Forces since the last call, one per substep."""
        out = np.array(self.substeps)
        self.substeps.clear()
        return out
