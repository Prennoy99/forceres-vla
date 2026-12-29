"""The simulator's side of the ROS 2 check, against a stand-in for the container."""

import socket
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

import yaml  # noqa: E402

from forceres.deploy.controller import RemoteController  # noqa: E402
from forceres.deploy.link import Link, connect, decode_step, encode_step, listen  # noqa: E402
from forceres.envs.episode import LocalWorker, Packet  # noqa: E402
from forceres.envs.vec_residual import VecResidualVLA  # noqa: E402
from forceres.fusion.layer import FusionLayer  # noqa: E402
from forceres.fusion.reference import read_reference  # noqa: E402
from forceres.policies.observation import SensedObservation, sensed_size  # noqa: E402
from forceres.scripts.closed_loop import judge, with_errors  # noqa: E402, with_errors
from forceres.scripts.evaluate import run_episodes  # noqa: E402
from forceres.sensors.kinematics import PinholeCamera  # noqa: E402
from forceres.sensors.models import SensorFrame  # noqa: E402
from test_deploy import random_policy  # noqa: E402
from test_vec_residual import CFG  # noqa: E402

DATA = Path(__file__).parents[1] / "ros2_ws/src/forceres_controller/test/data"
LOGS = [read_reference(DATA / f"{n}.bin") for n in ("drawer_10000", "drawer_10000_noisy")]
CAMERA = PinholeCamera(
    **{k: np.array(v) for k, v in yaml.safe_load((DATA / "drawer_camera.yaml").read_text()).items()}
)


def frame_at(log, i) -> SensorFrame:
    return SensorFrame(
        step=int(log["step"][i, 0]),
        wrench=log["wrench"][i],
        wrench_stamp=int(log["wrench_stamp"][i, 0]),
        wrench_fresh=bool(log["wrench_fresh"][i, 0]),
        joints=log["joints"][i],
        joint_velocities=log["joint_velocities"][i],
        gripper=log["gripper"][i],
        camera=log["camera"][i] if log["camera_valid"][i, 0] else None,
        camera_stamp=int(log["camera_stamp"][i, 0]),
    )


class RecordedEpisode:
    """Recorded sensor readings for 23 + seed steps, whatever the robot does."""

    def __init__(self):
        self.actions = []

    def reset(self, seed):
        self.log, self.t, self.length = LOGS[seed % 2], 0, 23 + seed
        self.fusion, self.builder = FusionLayer("drawer", CAMERA), SensedObservation("fused")
        return self._packet(True)

    def step(self, action, render):
        self.t += 1
        self.actions.append(action.copy())
        return self._packet(render)

    def _packet(self, render):
        self.frame = frame_at(self.log, self.t)
        self.fused = self.fusion.step(self.frame)
        over = self.t == self.length
        sensed = self.builder.build(self.frame, self.fused, None)
        return Packet(sensed, ({}, "open") if render else None, success=over)

    def close(self):
        pass


class SlowlyChangingVLA:
    def __init__(self):
        self.calls = 0

    def noise_stream(self, seed):
        return seed

    def plan(self, observations, instructions, n, streams):
        self.calls += 1
        rng = np.random.default_rng(self.calls)
        return rng.uniform(-0.5, 0.5, (len(observations), n, 7))


def make():
    worker = LocalWorker(RecordedEpisode)
    env = VecResidualVLA(
        [worker], 1, SlowlyChangingVLA(), sensed_size("fused"), CFG, "drawer", 0, max_episodes=3
    )
    return env, worker.episode


def stand_in(link: Link, policy, fault=None) -> None:
    """Does the container's work in Python, from what arrives through the socket alone."""
    while (message := link.receive()) is not None:
        frame, action, phase = decode_step(message)
        if frame.step == 0:
            layer, builder = FusionLayer("drawer", CAMERA), SensedObservation("fused")
        state = layer.step(frame)
        clocks = [frame.step / 40, phase / 10]
        obs = np.concatenate([builder.build(frame, state, None), action, clocks])
        correction = policy(obs.astype(np.float32))
        if fault == "correction" and frame.step == 7:
            correction = correction + 1e-3
        contact = bool(state.contact) != (fault == "contact" and frame.step == 7)
        link.send(
            {
                "correction": correction.tolist(),
                "position": state.position.tolist(),
                "contact": contact,
                "compute_us": 100.0,
            }
        )
    link.close()


def run_remote(policy, fault=None):
    ours, theirs = socket.socketpair()
    thread = threading.Thread(target=stand_in, args=(Link(theirs), policy, fault))
    thread.start()
    env, episode = make()
    controller = RemoteController(Link(ours), env, episode, policy)
    try:
        rows = run_episodes(env, controller)
    finally:
        controller.link.close()
        thread.join(timeout=10)
    return [r | controller.checks[r["seed"]] for r in rows], episode.actions


def test_remote_controller_gives_the_same_episodes_as_python():
    policy = random_policy(np.random.default_rng(3), sensed_size("fused") + 9)
    env, episode = make()
    local = run_episodes(env, lambda obs: policy(obs) * env.live[:, None])
    remote, actions = run_remote(policy)
    np.testing.assert_array_equal(actions, episode.actions)
    assert [r["steps"] for r in remote] == [r["steps_checked"] for r in remote] == [23, 24, 25]
    for a, b in zip(local, remote, strict=True):
        assert a == {k: b[k] for k in a}
        assert b["correction_error"] == b["position_error_m"] == b["contact_mismatches"] == 0


def test_faults_in_the_container_are_noticed():
    policy = random_policy(np.random.default_rng(3), sensed_size("fused") + 9)
    rows, _ = run_remote(policy, "correction")
    assert all(9e-4 < r["correction_error"] < 1.1e-3 for r in rows)
    rows, _ = run_remote(policy, "contact")
    assert all(r["contact_mismatches"] == 1 for r in rows)


def test_socket_file_carries_steps_exactly_and_disappears(tmp_path):
    path, received = tmp_path / "bridge.sock", []

    def bridge():
        link = connect(path, 10)
        received.append(link.receive())
        received.append(link.receive())
        link.close()

    thread = threading.Thread(target=bridge)
    thread.start()
    link = listen(path, 10)
    assert not path.exists()
    frame, action = frame_at(LOGS[1], 0), LOGS[1]["vla_action"][0].astype(np.float32)
    link.send(encode_step(frame, action, 3))
    link.close()
    thread.join(timeout=10)
    back, action_back, phase = decode_step(received[0])
    for name, value in vars(frame).items():
        np.testing.assert_array_equal(getattr(back, name), value)
    np.testing.assert_array_equal(action_back, action)
    assert phase == 3 and received[1] is None


def test_pass_rule():
    python = {s: int(s < 36) for s in range(50)}

    def rows(wins, error=1e-6):
        checks = {"steps_checked": 9, "position_error_m": 0.0, "contact_mismatches": 0}
        return [
            checks | {"seed": s, "success": int(s < wins), "correction_error": error}
            for s in range(50)
        ]

    assert [w for w in range(51) if judge(rows(w), python)["passed"]] == list(range(30, 42))
    assert not judge(rows(36, 2e-4), python)["passed"]
    assert judge(rows(33), python)["same_outcome"] == 47
    with pytest.raises(ValueError):
        judge(rows(36)[:40], python)


def test_errors_are_added_only_up_to_their_size():
    def policy(obs):
        return np.full((len(obs), 6), 0.25, np.float32)

    obs = np.zeros((1, 3), np.float32)
    np.testing.assert_array_equal(with_errors(policy, 0.0)(obs), policy(obs))
    error = np.abs(with_errors(policy, 1e-3)(obs) - policy(obs))
    assert 0 < error.max() <= 1.001e-3
