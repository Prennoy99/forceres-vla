"""What the residual policy sees, for each experiment condition. NumPy only.

The worker process builds the "sensed" part from sensor readings and fusion output. The training
process appends the base policy's action and two clocks. Only the privileged condition (E2) may
receive ground truth: for all others, passing it is an error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forceres.fusion.ft_pipeline import GravityCalibration, gravity_wrench
from forceres.fusion.layer import FusedState
from forceres.sensors.kinematics import forward_kinematics
from forceres.sensors.models import DT, CleanSignals, SensorFrame

CONDITIONS = {
    "privileged": "E2",  # simulator ground truth, upper bound
    "raw": "E3",  # sensor readings without fusion (D-005)
    "fused": "E4",  # force pipeline and object EKF
    "fused_no_force": "E6",  # as fused, with the force sensor removed everywhere
}
MAX_CONTACT_STEPS = 20  # the contact duration input saturates after 1 s
MAX_CAMERA_AGE = 20
TRUE_CONTACT_N = 1.0

# (name, size, source). The source is what the leakage test checks.
_PROPRIOCEPTION = [
    ("grip_position", 3, "encoders"),
    ("hand_rotation", 6, "encoders"),  # first two columns of the rotation matrix
    ("gripper_opening", 1, "encoders"),
    ("joints", 7, "encoders"),
    ("joint_velocities", 7, "encoders"),
]
_FORCE = [("wrench", 6, "fusion"), ("contact", 1, "fusion"), ("contact_duration", 1, "fusion")]
_OBJECT = [
    ("object_from_grip", 3, "fusion"),
    ("object_velocity", 3, "fusion"),
    ("object_std", 6, "fusion"),
]
_RAW = [
    ("raw_wrench", 6, "force sensor"),
    ("camera", 3, "camera"),  # last (u, v, depth) received
    ("camera_valid", 1, "camera"),
    ("camera_age", 1, "camera"),
]
_TRUTH = [
    ("true_state", 24, "truth"),  # laid out like the proprioception
    ("true_wrench", 6, "truth"),
    ("true_contact", 1, "truth"),
    ("true_contact_duration", 1, "truth"),
    ("true_object_from_grip", 3, "truth"),
    ("true_object_velocity", 3, "truth"),
    ("true_physics", 2, "truth"),  # this episode's perturbation
]
_CLOCKS = [("vla_action", 7, "vla"), ("episode_step", 1, "clock"), ("chunk_phase", 1, "clock")]
SENSED = {
    "privileged": _TRUTH,
    "raw": _PROPRIOCEPTION + _RAW,
    "fused": _PROPRIOCEPTION + _FORCE + _OBJECT,
    "fused_no_force": _PROPRIOCEPTION + _OBJECT,
}


def layout(condition: str) -> list[tuple[str, int, str]]:
    return SENSED[condition] + _CLOCKS


def sensed_size(condition: str) -> int:
    return sum(size for _, size, _ in SENSED[condition])


@dataclass(frozen=True)
class Truth:
    """Ground truth at one step. For the privileged condition, the reward and scoring only."""

    clean: CleanSignals
    contact_force: float
    physics: np.ndarray  # (2,) scaled perturbation parameters


def _proprioception(grip, rotation, gripper, joints, joint_velocities) -> list:
    return [
        grip,
        rotation[:, 0],
        rotation[:, 1],
        [gripper[0] - gripper[1]],
        joints,
        joint_velocities,
    ]


class SensedObservation:
    """Builds the sensed part of the observation. Create one per episode."""

    def __init__(
        self,
        condition: str,
        calibration: GravityCalibration | None = None,
        object_std_cap: np.ndarray | None = None,
    ) -> None:
        """object_std_cap: upper limit for the reported uncertainty (D-036), None for no limit."""
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}, expected one of {list(CONDITIONS)}")
        self.condition, self.calibration = condition, calibration
        self.object_std_cap = np.inf if object_std_cap is None else np.asarray(object_std_cap)
        self.camera, self.camera_stamp = np.zeros(3), None
        self.previous: CleanSignals | None = None
        self.contact_steps = 0

    def build(
        self, frame: SensorFrame, fused: FusedState | None = None, truth: Truth | None = None
    ) -> np.ndarray:
        if self.condition == "privileged":
            parts = self._from_truth(truth)
        elif truth is not None:
            raise ValueError(f"ground truth must not reach the {self.condition!r} condition")
        elif self.condition == "raw":
            parts = self._from_sensors(frame)
        else:
            parts = self._from_fusion(frame, fused)
        return np.concatenate(parts).astype(np.float32)

    def _from_sensors(self, frame: SensorFrame) -> list:
        if frame.camera is not None:
            self.camera, self.camera_stamp = frame.camera, frame.camera_stamp
        age = MAX_CAMERA_AGE if self.camera_stamp is None else frame.step - self.camera_stamp
        hand = forward_kinematics(frame.joints)
        return [
            *_proprioception(
                hand.grip, hand.rotation, frame.gripper, frame.joints, frame.joint_velocities
            ),
            frame.wrench,
            self.camera,
            [float(frame.camera is not None)],
            [min(age, MAX_CAMERA_AGE) / MAX_CAMERA_AGE],
        ]

    def _from_fusion(self, frame: SensorFrame, s: FusedState) -> list:
        parts = _proprioception(
            s.grip, s.hand_rotation, frame.gripper, frame.joints, frame.joint_velocities
        )
        if self.condition == "fused":
            duration = min(s.contact_steps, MAX_CONTACT_STEPS) / MAX_CONTACT_STEPS
            parts += [s.wrench, [float(s.contact)], [duration]]
        std = np.minimum(np.sqrt(s.variance), self.object_std_cap)
        return [*parts, s.position - s.grip, s.velocity, std]

    def _from_truth(self, truth: Truth) -> list:
        now, before = truth.clean, self.previous or truth.clean
        self.previous = now
        hand = forward_kinematics(now.joints)
        load = now.wrench - gravity_wrench(
            hand.rotation, self.calibration.mass, self.calibration.com
        )
        touching = truth.contact_force > TRUE_CONTACT_N
        self.contact_steps = self.contact_steps + 1 if touching else 0
        # The sensor reads the load the gripper carries, so the environment's push is its negative.
        push = -np.concatenate([hand.rotation @ load[:3], hand.rotation @ load[3:]])
        return [
            *_proprioception(
                now.grip,
                hand.rotation,
                now.gripper,
                now.joints,
                (now.joints - before.joints) / DT,
            ),
            push,
            [float(touching)],
            [min(self.contact_steps, MAX_CONTACT_STEPS) / MAX_CONTACT_STEPS],
            now.target - now.grip,
            (now.target - before.target) / DT,
            truth.physics,
        ]
