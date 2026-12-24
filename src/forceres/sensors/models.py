"""Sensor models: noise, bias drift, delay and dropout at 20 Hz (D-002, D-026). NumPy only.

`SensorSuite` turns ground-truth `CleanSignals` into the only signals that the fusion layer and
the policy may see. Each sensor has its own random stream, so changing one leaves the others
alone, and the same seed gives the same underlying draws for every noise level k.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from forceres.sensors.kinematics import PinholeCamera
from forceres.version import REPO_ROOT

DT = 0.05  # s, one control step


@dataclass(frozen=True)
class CleanSignals:
    """Ground truth at one control step. Never passed on to the fusion layer or the policy."""

    wrench: np.ndarray  # (6,) force and torque in the sensor frame
    joints: np.ndarray  # (7,) rad
    gripper: np.ndarray  # (2,) finger positions, m
    grip: np.ndarray  # (3,) base frame
    target: np.ndarray  # (3,) tracked point, base frame


@dataclass(frozen=True)
class SensorFrame:
    """Everything that arrives in one control step. Stamps are in control steps since reset."""

    step: int
    wrench: np.ndarray  # (6,) last received value, sensor frame
    wrench_stamp: int
    wrench_fresh: bool  # False if this step's sample was lost
    joints: np.ndarray  # (7,)
    joint_velocities: np.ndarray  # (7,) finite difference of the noisy positions
    gripper: np.ndarray  # (2,)
    camera: np.ndarray | None  # (u, v, depth) if a measurement arrives now, else None
    camera_stamp: int  # when that measurement was taken; -1 if none


def load_config(path: Path = REPO_ROOT / "configs/sensors.yaml") -> dict:
    return yaml.safe_load(path.read_text())


class ForceTorqueSensor:
    def __init__(self, cfg: dict, k: float, max_dropout: float) -> None:
        self.noise = k * np.array(cfg["noise_std"])
        self.bias_init = k * np.array(cfg["bias_init_std"])
        self.bias_walk = k * np.array(cfg["bias_walk_std"])
        self.dropout = min(k * cfg["dropout"], max_dropout)
        self.delay = int(cfg["delay_steps"])

    def reset(self, rng: np.random.Generator, wrench: np.ndarray) -> None:
        self.rng = rng
        self.bias = self.bias_init * rng.standard_normal(6)
        # The sensor was already running before the episode, so the delay line starts full.
        self.line = deque((-i, self._sample(wrench)) for i in range(self.delay, 0, -1))
        self.stamp, self.value = self.line[0] if self.line else (0, self._sample(wrench))

    def _sample(self, wrench: np.ndarray) -> np.ndarray:
        return wrench + self.bias + self.noise * self.rng.standard_normal(6)

    def read(self, step: int, wrench: np.ndarray) -> bool:
        """Take a sample, deliver the delayed one. Returns False if the delivery is lost."""
        self.bias = self.bias + self.bias_walk * self.rng.standard_normal(6)
        self.line.append((step, self._sample(wrench)))
        arriving = self.line.popleft()
        lost = self.rng.random() < self.dropout
        if not lost:
            self.stamp, self.value = arriving
        return not lost


class Encoders:
    def __init__(self, cfg: dict, k: float) -> None:
        self.joint_noise = k * cfg["joint_noise_std"]
        self.gripper_noise = k * cfg["gripper_noise_std"]

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.previous: np.ndarray | None = None

    def read(self, joints, gripper) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = joints + self.joint_noise * self.rng.standard_normal(7)
        g = gripper + self.gripper_noise * self.rng.standard_normal(2)
        dq = np.zeros(7) if self.previous is None else (q - self.previous) / DT
        self.previous = q
        return q, dq, g


class ObjectCamera:
    """Synthetic detector for one tracked point: pixel position and depth."""

    def __init__(self, cfg: dict, k: float, max_dropout: float, camera: PinholeCamera) -> None:
        self.camera = camera
        self.noise = k * np.array(
            [cfg["pixel_noise_std"], cfg["pixel_noise_std"], cfg["depth_noise_std"]]
        )
        self.dropout = min(k * cfg["dropout"], max_dropout)
        self.dropout_occluded = min(k * cfg["dropout_occluded"], max_dropout)
        self.occlusion_distance = cfg["occlusion_distance"]
        self.period, self.delay = int(cfg["period_steps"]), int(cfg["delay_steps"])

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.in_flight: deque[tuple[int, np.ndarray | None]] = deque()

    def read(self, step: int, target, grip) -> tuple[np.ndarray | None, int]:
        if step % self.period == 0:
            z, chance = self.rng.standard_normal(3), self.rng.random()  # fixed draws per image
            occluded = np.linalg.norm(target - grip) < self.occlusion_distance
            lost = chance < (self.dropout_occluded if occluded else self.dropout)
            uvz = self.camera.project(target)
            seen = self.camera.sees(uvz) and not lost
            self.in_flight.append((step, uvz + self.noise * z if seen else None))
        if self.in_flight and self.in_flight[0][0] + self.delay <= step:
            stamp, value = self.in_flight.popleft()
            if value is not None:
                return value, stamp
        return None, -1


class SensorSuite:
    def __init__(self, camera: PinholeCamera, k: float = 1.0, cfg: dict | None = None) -> None:
        if k < 0:
            raise ValueError("k must not be negative")
        cfg = cfg or load_config()
        self.force_torque = ForceTorqueSensor(cfg["force_torque"], k, cfg["max_dropout"])
        self.encoders = Encoders(cfg["encoders"], k)
        self.object_camera = ObjectCamera(cfg["camera"], k, cfg["max_dropout"], camera)

    def reset(self, seed: int, clean: CleanSignals) -> SensorFrame:
        ft, enc, cam = np.random.SeedSequence([seed, 0x5E45]).spawn(3)
        self.force_torque.reset(np.random.default_rng(ft), clean.wrench)
        self.encoders.reset(np.random.default_rng(enc))
        self.object_camera.reset(np.random.default_rng(cam))
        self.t = -1
        return self.step(clean)

    def step(self, clean: CleanSignals) -> SensorFrame:
        self.t += 1
        fresh = self.force_torque.read(self.t, clean.wrench)
        q, dq, gripper = self.encoders.read(clean.joints, clean.gripper)
        uvz, stamp = self.object_camera.read(self.t, clean.target, clean.grip)
        return SensorFrame(
            step=self.t,
            wrench=self.force_torque.value.copy(),
            wrench_stamp=self.force_torque.stamp,
            wrench_fresh=fresh,
            joints=q,
            joint_velocities=dq,
            gripper=gripper,
            camera=uvz,
            camera_stamp=stamp,
        )
