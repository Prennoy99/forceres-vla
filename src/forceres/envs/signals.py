"""Reads ground truth out of the simulator, as input for the sensor models only."""

from __future__ import annotations

import numpy as np

from forceres.sensors.kinematics import PinholeCamera
from forceres.sensors.models import CleanSignals

CAMERA, IMAGE_SIZE = "agentview", 256

# Tracked point per task: body and position in that body's frame.
TARGETS = {
    "drawer": ("wooden_cabinet_1_cabinet_middle", (-0.0028, -0.1016, 0.1104)),  # handle bar
    "plate": ("plate_1_main", (0.0, 0.0, 0.007)),  # centre
    "knob": ("flat_stove_1_button", (0.0014, 0.0046, 0.025)),  # centre of the grip
}


class CleanSignalReader:
    """Bound to one compiled model, so create a new one after every environment reset."""

    def __init__(self, env) -> None:
        self.robot = env._env.env.robots[0]
        sim = env._env.env.sim
        self.model, self.data = sim.model._model, sim.data._data
        body, local = TARGETS[env.task_key]
        self.target_body, self.target_local = self.model.body(body).id, np.array(local)
        self.base = self.data.body("robot0_base").xpos.copy()  # the base is never rotated
        self.joint_adr = [self.model.joint(f"robot0_joint{i}").qposadr[0] for i in range(1, 8)]
        self.finger_adr = [self.model.joint(f"gripper0_finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.grip_site = self.model.site("gripper0_grip_site").id

    def read(self) -> CleanSignals:
        d = self.data
        target = d.xpos[self.target_body] + d.xmat[self.target_body].reshape(3, 3) @ (
            self.target_local
        )
        return CleanSignals(
            wrench=np.concatenate([self.robot.ee_force, self.robot.ee_torque]),
            joints=d.qpos[self.joint_adr].copy(),
            gripper=d.qpos[self.finger_adr].copy(),
            grip=d.site_xpos[self.grip_site] - self.base,
            target=target - self.base,
        )

    def camera(self) -> PinholeCamera:
        cam = self.model.camera(CAMERA).id
        focal = 0.5 * IMAGE_SIZE / np.tan(0.5 * np.deg2rad(self.model.cam_fovy[cam]))
        # MuJoCo cameras look along -z with y up; ours look along +z with y down.
        to_base = self.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        centre = 0.5 * IMAGE_SIZE
        return PinholeCamera(
            fx=focal,
            fy=focal,
            cx=centre,
            cy=centre,
            width=IMAGE_SIZE,
            height=IMAGE_SIZE,
            rotation=to_base.T,
            translation=-to_base.T @ (self.data.cam_xpos[cam] - self.base),
        )
