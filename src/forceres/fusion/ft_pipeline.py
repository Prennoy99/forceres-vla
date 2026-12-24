"""Force/torque processing: gravity compensation, bias tracking, filtering, contact detection.

Plain float64 arithmetic with explicit state, so that the C++ port can match it (D-010).

Sign convention: the sensor reports the force that holds the gripper up, so in free space it reads
minus the gripper's weight. The output is the wrench that the environment applies to the gripper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY = 9.81


@dataclass(frozen=True)
class GravityCalibration:
    mass: float
    com: np.ndarray  # (3,) centre of mass in the sensor frame, m
    bias: np.ndarray  # (6,)
    residual_force: float = 0.0
    residual_torque: float = 0.0


def skew(v) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def gravity_wrench(rotation: np.ndarray, mass: float, com: np.ndarray) -> np.ndarray:
    """What the sensor reads in free space, without bias. `rotation` maps sensor to base."""
    force = mass * GRAVITY * rotation[2]  # upward support force, seen from the sensor frame
    return np.concatenate([force, np.cross(com, force)])


def calibrate_gravity(rotations: np.ndarray, wrenches: np.ndarray) -> GravityCalibration:
    """Least squares for mass, centre of mass and bias from static free-space readings."""
    up = rotations[:, 2, :]  # base z axis in the sensor frame, one row per pose
    n = len(up)
    eye = np.tile(np.eye(3), (n, 1))
    # force = weight * up + bias
    a = np.hstack([up.reshape(-1, 1), eye])
    f = wrenches[:, :3].reshape(-1)
    x, *_ = np.linalg.lstsq(a, f, rcond=None)
    weight, force_bias = x[0], x[1:]
    # torque = com x (weight * up) + bias = -skew(up) (weight * com) + bias
    b = np.hstack([np.vstack([-skew(u) for u in up]), eye])
    t = wrenches[:, 3:].reshape(-1)
    y, *_ = np.linalg.lstsq(b, t, rcond=None)
    return GravityCalibration(
        mass=float(weight / GRAVITY),
        com=y[:3] / weight,
        bias=np.concatenate([force_bias, y[3:]]),
        residual_force=float(np.sqrt(np.mean((a @ x - f) ** 2))),
        residual_torque=float(np.sqrt(np.mean((b @ y - t) ** 2))),
    )


def butterworth2(cutoff_hz: float, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Second-order Butterworth low-pass (bilinear transform with prewarping): b, a with a[0]=1."""
    w = np.tan(np.pi * cutoff_hz / rate_hz)
    norm = 1.0 / (1.0 + np.sqrt(2.0) * w + w * w)
    b0 = w * w * norm
    return np.array([b0, 2 * b0, b0]), np.array(
        [1.0, 2.0 * (w * w - 1.0) * norm, (1.0 - np.sqrt(2.0) * w + w * w) * norm]
    )


def first_order(cutoff_hz: float, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """First-order low-pass y += alpha (x - y), written in the same b, a form."""
    alpha = 1.0 - np.exp(-2.0 * np.pi * cutoff_hz / rate_hz)
    return np.array([alpha, 0.0, 0.0]), np.array([1.0, alpha - 1.0, 0.0])


FILTERS = {"butterworth2": butterworth2, "first_order": first_order}


@dataclass(frozen=True)
class WrenchEstimate:
    wrench: np.ndarray  # (6,) filtered, environment on gripper, base axes, about the sensor
    contact: bool
    contact_steps: int  # how long the flag has been on


class ForceTorquePipeline:
    def __init__(self, cfg: dict, calibration: GravityCalibration, rate_hz: float = 20.0) -> None:
        self.mass, self.com = calibration.mass, np.asarray(calibration.com, dtype=float)
        self.b, self.a = FILTERS[cfg["filter"]](cfg["cutoff_hz"], rate_hz)
        self.on, self.off = cfg["contact_on_n"], cfg["contact_off_n"]
        self.bias_rate = cfg["bias_rate"]
        self.reset()

    def reset(self) -> None:
        self.bias, self.bias_samples = np.zeros(6), 0
        self.s1, self.s2 = np.zeros(6), np.zeros(6)  # filter state
        self.contact, self.contact_steps = False, 0

    def step(self, wrench, fresh: bool, sensor_rotation, hand_rotation) -> WrenchEstimate:
        """`sensor_rotation` is the hand orientation when the wrench was measured."""
        unloaded = wrench - gravity_wrench(sensor_rotation, self.mass, self.com)
        if self.bias_samples == 0 and np.linalg.norm(unloaded[:3]) < self.on:
            self.bias = unloaded.copy()  # the episode starts in free space
        load = unloaded - self.bias

        # Contact is decided on the unfiltered load: it is large, so noise matters less than lag.
        magnitude = np.linalg.norm(load[:3])
        self.contact = bool(magnitude > (self.off if self.contact else self.on))
        self.contact_steps = self.contact_steps + 1 if self.contact else 0
        if fresh and not self.contact:
            self.bias_samples += 1
            rate = max(self.bias_rate, 1.0 / self.bias_samples)  # plain average at first
            self.bias = self.bias + rate * (unloaded - self.bias)

        y = self.b[0] * load + self.s1
        self.s1 = self.b[1] * load - self.a[1] * y + self.s2
        self.s2 = self.b[2] * load - self.a[2] * y
        force, torque = -hand_rotation @ y[:3], -hand_rotation @ y[3:]
        return WrenchEstimate(np.concatenate([force, torque]), self.contact, self.contact_steps)
