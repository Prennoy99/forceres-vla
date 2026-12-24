"""Object-state EKF: position and velocity of one tracked point in the base frame.

Constant-velocity model, nonlinear camera update, linear contact update (D-004, D-012). Camera
measurements arrive late and are applied at the time they were taken: the filter keeps a short
history, goes back, updates, and replays the steps since. The result equals a filter that had
received every measurement on time. Plain float64 arithmetic for the C++ port (D-010).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from forceres.sensors.kinematics import PinholeCamera
from forceres.sensors.models import DT

CHI2_99_3DOF = 11.344866730144373
LOCKOUT = 5  # rejected images in a row before starting again (D-012)
HISTORY = 8  # steps kept; must exceed the camera delay

F = np.eye(6)
F[:3, 3:] = DT * np.eye(3)
H_CONTACT = {
    "position": np.hstack([np.eye(3), np.zeros((3, 3))]),  # object sits at the hand plus an offset
    "velocity": np.hstack([np.zeros((3, 3)), np.eye(3)]),  # object moves with the hand
}


@dataclass
class _Step:
    x: np.ndarray
    p: np.ndarray
    contact: bool
    touch: np.ndarray | None  # object position or velocity implied by the hand, if in contact


def process_noise(accel_std) -> np.ndarray:
    """Piecewise-constant random acceleration, independent per axis."""
    var = np.diag(np.asarray(accel_std, dtype=float) ** 2)
    return np.block(
        [[DT**4 / 4 * var, DT**3 / 2 * var], [DT**3 / 2 * var, DT**2 * var]],
    )


def camera_jacobian(camera: PinholeCamera, position) -> np.ndarray:
    x, y, z = camera.rotation @ position + camera.translation
    d_pixel = np.array(
        [
            [camera.fx / z, 0.0, -camera.fx * x / z**2],
            [0.0, camera.fy / z, -camera.fy * y / z**2],
            [0.0, 0.0, 1.0],
        ]
    )
    return np.hstack([d_pixel @ camera.rotation, np.zeros((3, 3))])


class ObjectEKF:
    def __init__(self, task_cfg: dict, camera_std, camera: PinholeCamera) -> None:
        self.camera = camera
        self.x0 = np.concatenate([task_cfg["initial_position"], np.zeros(3)])
        std = [*task_cfg["initial_position_std"], *task_cfg["initial_velocity_std"]]
        self.p0 = np.diag(np.asarray(std, dtype=float) ** 2)
        self.q = process_noise(task_cfg["accel_std"])
        self.q_contact = process_noise(task_cfg.get("accel_std_contact", task_cfg["accel_std"]))
        self.r_camera = np.diag(np.asarray(camera_std, dtype=float) ** 2)
        touch = task_cfg.get("contact_update")
        self.r_touch = np.diag(np.asarray(touch["std"], dtype=float) ** 2) if touch else None
        self.h_touch = H_CONTACT[touch["kind"]] if touch else None
        self.reset()

    def reset(self) -> None:
        self.history: deque[_Step] = deque(maxlen=HISTORY)
        self.t = -1
        self.rejected_in_a_row = 0
        self.resets = 0
        self.rejections = 0
        self.nis: float | None = None  # of the last camera measurement

    @property
    def state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.history[-1].x, self.history[-1].p

    def step(self, contact: bool, touch, uvz, stamp: int) -> None:
        """Advance one control step. `touch` is what the hand implies, or None."""
        self.t += 1
        self.nis = None
        new = _Step(self.x0, self.p0, contact, touch)
        self._advance(self.history[-1] if self.history else None, new)
        self.history.append(new)
        age = self.t - stamp
        if uvz is None or age >= len(self.history):
            return
        start = len(self.history) - 1 - age
        self._camera_update(self.history[start], uvz)
        for i in range(start + 1, len(self.history)):
            self._advance(self.history[i - 1], self.history[i])

    def _advance(self, previous: _Step | None, step: _Step) -> None:
        """Predict from the previous step, then apply this step's contact update."""
        if previous is None:
            step.x, step.p = self.x0.copy(), self.p0.copy()
        else:
            q = self.q_contact if step.contact else self.q
            step.x, step.p = F @ previous.x, F @ previous.p @ F.T + q
        if step.touch is not None and self.r_touch is not None:
            innovation = step.touch - self.h_touch @ step.x
            self._update(step, innovation, self.h_touch, self.r_touch)

    def _camera_update(self, step: _Step, uvz: np.ndarray) -> None:
        innovation = uvz - self.camera.project(step.x[:3])
        h = camera_jacobian(self.camera, step.x[:3])
        self.nis = self._update(step, innovation, h, self.r_camera)
        if self.nis <= CHI2_99_3DOF:
            self.rejected_in_a_row = 0
            return
        self.rejections += 1
        self.rejected_in_a_row += 1
        if self.rejected_in_a_row >= LOCKOUT:
            step.x = np.concatenate([self.camera.back_project(uvz), np.zeros(3)])
            step.p = self.p0.copy()
            self.rejected_in_a_row = 0
            self.resets += 1

    @staticmethod
    def _update(step: _Step, innovation, h, r) -> float:
        """Gated Kalman update in Joseph form. Returns the squared Mahalanobis distance."""
        s = h @ step.p @ h.T + r
        s_inv = np.linalg.inv(s)
        distance = float(innovation @ s_inv @ innovation)
        if distance <= CHI2_99_3DOF:
            k = step.p @ h.T @ s_inv
            step.x = step.x + k @ innovation
            a = np.eye(6) - k @ h
            step.p = a @ step.p @ a.T + k @ r @ k.T
        return distance
