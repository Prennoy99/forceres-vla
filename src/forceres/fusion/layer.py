"""The fusion layer: sensor readings in, state estimate out. Sees no ground truth."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from forceres.fusion.ekf import ObjectEKF
from forceres.fusion.ft_pipeline import ForceTorquePipeline, GravityCalibration
from forceres.sensors.kinematics import PinholeCamera, forward_kinematics
from forceres.sensors.models import DT, SensorFrame
from forceres.version import REPO_ROOT


@dataclass(frozen=True)
class FusedState:
    wrench: np.ndarray  # (6,) filtered, environment on gripper, base axes
    contact: bool
    contact_steps: int
    position: np.ndarray  # (3,) object, base frame
    velocity: np.ndarray  # (3,)
    variance: np.ndarray  # (6,) covariance diagonal of position and velocity
    grip: np.ndarray  # (3,) from the encoders
    hand_rotation: np.ndarray  # (3, 3)


def load_config(path: Path = REPO_ROOT / "configs/fusion.yaml") -> dict:
    return yaml.safe_load(path.read_text())


def match_noise(cfg: dict, k: float) -> dict:
    """The fusion settings for sensors k times as noisy as the ones they were tuned for (D-036)."""
    cfg = copy.deepcopy(cfg)
    cfg["camera_std"] = [k * s for s in cfg["camera_std"]]
    for name in ("contact_on_n", "contact_off_n"):
        cfg["force_torque"][name] *= k
    return cfg


def load_calibration(path: Path = REPO_ROOT / "configs/ft_calibration.yaml") -> GravityCalibration:
    c = yaml.safe_load(path.read_text())
    return GravityCalibration(c["mass"], np.array(c["com"]), np.array(c["bias"]))


class FusionLayer:
    """The calibration's bias is not used: it belongs to that session, and each episode starts
    with its own offset, which the pipeline measures before the first contact."""

    def __init__(
        self,
        task: str,
        camera: PinholeCamera,
        cfg: dict | None = None,
        calibration: GravityCalibration | None = None,
        use_force: bool = True,
    ) -> None:
        """use_force=False drops the force sensor completely, including the contact update (E6)."""
        self.use_force = use_force
        cfg = cfg or load_config()
        task_cfg = cfg["tasks"][task]
        self.force_torque = ForceTorquePipeline(
            cfg["force_torque"], calibration or load_calibration()
        )
        self.ekf = ObjectEKF(task_cfg, cfg["camera_std"], camera)
        self.touch = task_cfg.get("contact_update")
        self.reset()

    def reset(self) -> None:
        self.force_torque.reset()
        self.ekf.reset()
        self.rotations: deque[np.ndarray] = deque(maxlen=8)
        self.grips: deque[np.ndarray] = deque(maxlen=1 + (self.touch or {}).get("window", 0))

    def step(self, frame: SensorFrame) -> FusedState:
        hand = forward_kinematics(frame.joints)
        self.rotations.append(hand.rotation)
        self.grips.append(hand.grip)
        age = min(frame.step - frame.wrench_stamp, len(self.rotations) - 1)
        wrench = self.force_torque.step(
            frame.wrench, frame.wrench_fresh, self.rotations[-1 - age], hand.rotation
        )
        contact = wrench.contact and self.use_force
        self.ekf.step(contact, self._touch(contact, hand.grip), frame.camera, frame.camera_stamp)
        x, p = self.ekf.state
        return FusedState(
            wrench=wrench.wrench,
            contact=wrench.contact,
            contact_steps=wrench.contact_steps,
            position=x[:3].copy(),
            velocity=x[3:].copy(),
            variance=np.diag(p).copy(),
            grip=hand.grip,
            hand_rotation=hand.rotation,
        )

    def _touch(self, contact: bool, grip: np.ndarray) -> np.ndarray | None:
        """What the hand implies about the object while it touches something close to it."""
        if not (contact and self.touch and self.ekf.history):
            return None
        offset = grip + np.array(self.touch.get("offset", [0.0, 0.0, 0.0]))
        if np.linalg.norm(offset - self.ekf.state[0][:3]) >= self.touch["max_distance"]:
            return None
        if self.touch["kind"] == "position":
            return offset
        return (self.grips[-1] - self.grips[0]) / ((len(self.grips) - 1) * DT)
