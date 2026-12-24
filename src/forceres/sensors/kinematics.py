"""Panda forward kinematics and the pinhole camera, in the robot base frame. NumPy only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_S = np.sqrt(0.5)
# (translation, quaternion wxyz) from each link to the next; every joint turns about local z.
# Same geometry as robosuite's Panda, and as Franka's published parameters.
_LINKS = [
    ((0.0, 0.0, 0.333), (1.0, 0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (_S, -_S, 0.0, 0.0)),
    ((0.0, -0.316, 0.0), (_S, _S, 0.0, 0.0)),
    ((0.0825, 0.0, 0.0), (_S, _S, 0.0, 0.0)),
    ((-0.0825, 0.384, 0.0), (_S, -_S, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (_S, _S, 0.0, 0.0)),
    ((0.088, 0.0, 0.0), (_S, _S, 0.0, 0.0)),
]
FLANGE_TO_SENSOR_Z = 0.1065  # link 7 to the F/T sensor frame
SENSOR_TO_GRIP_Z = 0.097  # F/T sensor frame to the point between the fingertips
# Sensor frame relative to link 7: nominally -135 degrees. robosuite rounds the 45 degree part to
# the quaternion (0.924, 0, 0, -0.383), and we follow the simulated robot.
_SENSOR_YAW = -2 * np.arctan2(0.383, 0.924) - 0.5 * np.pi


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


_LINK_ROTATIONS = [quat_to_matrix(q) for _, q in _LINKS]


@dataclass(frozen=True)
class HandPose:
    grip: np.ndarray  # (3,) point between the fingertips
    sensor: np.ndarray  # (3,) origin of the F/T sensor frame
    rotation: np.ndarray  # (3, 3) sensor frame -> base; the grip frame has the same orientation


def forward_kinematics(q) -> HandPose:
    position, rotation = np.zeros(3), np.eye(3)
    for (offset, _), link, angle in zip(_LINKS, _LINK_ROTATIONS, q, strict=True):
        position = position + rotation @ np.array(offset)
        rotation = rotation @ link @ rot_z(angle)
    rotation = rotation @ rot_z(_SENSOR_YAW)
    sensor = position + FLANGE_TO_SENSOR_Z * rotation[:, 2]
    return HandPose(sensor + SENSOR_TO_GRIP_Z * rotation[:, 2], sensor, rotation)


@dataclass(frozen=True)
class PinholeCamera:
    """x right, y down, z forward. `rotation` and `translation` map base to camera coordinates."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    rotation: np.ndarray
    translation: np.ndarray

    def project(self, point) -> np.ndarray:
        """Base-frame point -> (u, v, depth)."""
        x, y, z = self.rotation @ point + self.translation
        return np.array([self.fx * x / z + self.cx, self.fy * y / z + self.cy, z])

    def back_project(self, uvz) -> np.ndarray:
        """(u, v, depth) -> base-frame point."""
        u, v, z = uvz
        ray = np.array([(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z])
        return self.rotation.T @ (ray - self.translation)

    def sees(self, uvz) -> bool:
        u, v, z = uvz
        return bool(z > 0 and 0 <= u < self.width and 0 <= v < self.height)
