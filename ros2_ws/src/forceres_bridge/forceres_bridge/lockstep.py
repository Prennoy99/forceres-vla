"""The simulator's side of the lockstep: send one control step, wait for the correction."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from builtin_interfaces.msg import Time
from forceres_msgs.msg import ObjectObservation, ObjectStateEstimate, ResidualAction, VlaAction
from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

STEP_NS = 50_000_000  # 20 Hz
GAP_STEPS = 20  # pause between episodes on the simulated clock; readings may predate the start
JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]


class Lockstep(Node):
    def __init__(self, timeout_s: float = 5.0) -> None:
        super().__init__("lockstep")
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.clock_pub = self.create_publisher(Clock, "clock", qos)
        self.joints_pub = self.create_publisher(JointState, "joint_states", qos)
        self.wrench_pub = self.create_publisher(WrenchStamped, "ft_sensor/raw", qos)
        self.object_pub = self.create_publisher(ObjectObservation, "object_observation", qos)
        self.action_pub = self.create_publisher(VlaAction, "vla_action", qos)
        self.create_subscription(ResidualAction, "residual_action", self._on_residual, qos)
        self.create_subscription(ObjectStateEstimate, "object_state_estimate", self._on_state, qos)
        self.timeout_s = timeout_s
        self.next_free_step = GAP_STEPS  # simulated time never goes back, also between episodes
        self.start = 0
        self.residual: ResidualAction | None = None
        self.state: ObjectStateEstimate | None = None

    def wait_for_controller(self, timeout_s: float = 20.0) -> None:
        end = time.monotonic() + timeout_s
        pubs = (self.joints_pub, self.wrench_pub, self.object_pub, self.action_pub)
        while not (
            all(p.get_subscription_count() for p in pubs)
            and self.count_publishers("residual_action")
            and self.count_publishers("object_state_estimate")
        ):
            if time.monotonic() > end:
                raise TimeoutError("the residual controller did not appear")
            rclpy.spin_once(self, timeout_sec=0.05)

    def _on_residual(self, message: ResidualAction) -> None:
        self.residual = message
        self.arrived = time.perf_counter()

    def _on_state(self, message: ObjectStateEstimate) -> None:
        self.state = message

    def _stamp(self, step: int) -> Time:
        ns = (self.start + step) * STEP_NS
        return Time(sec=ns // 10**9, nanosec=ns % 10**9)

    def step(self, frame, vla_action, chunk_phase: int) -> np.ndarray:
        """`frame` is a forceres SensorFrame; frame.step == 0 starts a new episode."""
        if frame.step == 0:
            self.start = self.next_free_step
            self.received_wrench = False
        self.next_free_step = self.start + frame.step + GAP_STEPS
        self.received_wrench |= frame.wrench_fresh
        # A reading held from before the episode is stamped one step earlier than a received one,
        # so the controller can tell them apart by the stamp alone.
        wrench_stamp = frame.wrench_stamp - (0 if self.received_wrench else 1)
        now = self._stamp(frame.step)

        joints = JointState(name=JOINTS)
        joints.header.stamp = now
        joints.position = [*map(float, frame.joints), *map(float, frame.gripper)]
        joints.velocity = [*map(float, frame.joint_velocities), 0.0, 0.0]
        wrench = WrenchStamped()
        wrench.header.stamp = self._stamp(wrench_stamp)
        wrench.header.frame_id = "ft_sensor"
        force, torque = wrench.wrench.force, wrench.wrench.torque
        force.x, force.y, force.z, torque.x, torque.y, torque.z = map(float, frame.wrench)
        seen = ObjectObservation(valid=frame.camera is not None)
        seen.header.stamp = self._stamp(frame.camera_stamp) if seen.valid else now
        if seen.valid:
            seen.u, seen.v, seen.depth = map(float, frame.camera)
        action = VlaAction(episode_step=frame.step, chunk_phase=chunk_phase)
        action.header.stamp = now
        action.action = np.asarray(vla_action, dtype=np.float32)

        self.residual = self.state = None
        sent = time.perf_counter()
        self.clock_pub.publish(Clock(clock=now))
        self.joints_pub.publish(joints)
        self.wrench_pub.publish(wrench)
        self.object_pub.publish(seen)
        self.action_pub.publish(action)
        while self.residual is None or self.state is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.perf_counter() - sent > self.timeout_s:
                raise TimeoutError(f"no correction for step {frame.step}")
        if self.residual.episode_step != frame.step or self.residual.header.stamp != now:
            raise RuntimeError(f"the correction for step {frame.step} belongs to another step")
        self.round_trip_us = 1e6 * (self.arrived - sent)
        return np.array(self.residual.correction, dtype=np.float32)


def start_controller(task: str, folder: Path, configs: Path) -> subprocess.Popen:
    """The C++ node, with the policy and camera from `folder`."""
    files = {
        "task": task,
        "policy_file": folder / "policy.onnx",
        "camera_file": folder / f"{task}_camera.yaml",
        "fusion_file": configs / "fusion.yaml",
        "calibration_file": configs / "ft_calibration.yaml",
    }
    node = Path(get_package_prefix("forceres_controller"))
    command = [str(node / "lib/forceres_controller/residual_controller"), "--ros-args"]
    for name, value in files.items():
        command += ["-p", f"{name}:={value}"]
    return subprocess.Popen(command)
