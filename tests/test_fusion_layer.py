import dataclasses

import numpy as np
import pytest

from forceres.fusion.ft_pipeline import GravityCalibration, gravity_wrench
from forceres.fusion.layer import FusionLayer, load_config, match_noise
from forceres.sensors.kinematics import PinholeCamera, forward_kinematics
from forceres.sensors.models import DT, SensorFrame

ROTATION = np.array([[0, 1, 0], [0.6, 0, -0.8], [-0.8, 0, -0.6]], dtype=float)
CAMERA = PinholeCamera(309, 309, 128, 128, 256, 256, ROTATION, np.array([0.0, -0.1, 1.5]))
CAL = GravityCalibration(0.52, np.array([0.0, 0.0, 0.14]), np.zeros(6))
READY = np.array([0.0, -0.16, 0.0, -2.44, 0.0, 2.23, 0.785])
HANDLE = np.array([0.693, -0.138, 0.103])


def config(contact=True) -> dict:
    touch = {"kind": "velocity", "std": [0.02] * 3, "window": 2, "max_distance": 0.05}
    return {
        "force_torque": {
            "filter": "first_order",
            "cutoff_hz": 3.0,
            "contact_on_n": 3.0,
            "contact_off_n": 1.5,
            "bias_rate": 0.02,
        },
        "camera_std": [2.0, 2.0, 0.01],
        "tasks": {
            "drawer": {
                "initial_position": HANDLE.tolist(),
                "initial_position_std": [0.01] * 3,
                "initial_velocity_std": [0.01] * 3,
                "accel_std": [0.1] * 3,
                **({"contact_update": touch} if contact else {}),
            }
        },
    }


def frame(step, joints, load=0.0, uvz=None):
    """A noise-free sensor frame; `load` is an upward push on the hand in N."""
    rotation = forward_kinematics(joints).rotation
    wrench = gravity_wrench(rotation, CAL.mass, CAL.com)
    wrench = wrench - np.concatenate([rotation.T @ [0, 0, load], np.zeros(3)])
    stamp = -1 if uvz is None else step
    return SensorFrame(step, wrench, step, True, joints, np.zeros(7), np.zeros(2), uvz, stamp)


def joints_reaching(point):
    from scipy.optimize import least_squares

    fit = least_squares(lambda q: forward_kinematics(q).grip - point, READY, xtol=1e-14, ftol=1e-14)
    assert np.linalg.norm(fit.fun) < 1e-6
    return fit.x


def drag(layer, touching, steps=40, speed=0.1):
    """Move the hand along y at the handle, with the camera blind, and return the last state."""
    path = [HANDLE + [0, speed * DT * max(0, t - 5), 0] for t in range(steps)]
    for t, p in enumerate(path):
        out = layer.step(frame(t, joints_reaching(p), load=20.0 if touching and t >= 3 else 0.0))
    return out, path[-1]


def test_touching_the_object_tracks_it_without_the_camera():
    out, hand = drag(FusionLayer("drawer", CAMERA, config(), CAL), touching=True)
    assert out.contact
    assert np.linalg.norm(hand - HANDLE) > 0.16  # blind for this whole distance
    assert np.linalg.norm(out.position - hand) < 0.03
    assert out.velocity[1] == pytest.approx(0.1, abs=0.01)


def test_passing_by_without_touching_does_not_move_the_estimate():
    out, _ = drag(FusionLayer("drawer", CAMERA, config(), CAL), touching=False)
    assert not out.contact
    np.testing.assert_allclose(out.position, HANDLE, atol=1e-9)


def test_touching_something_far_away_does_not_move_the_estimate():
    layer = FusionLayer("drawer", CAMERA, config(), CAL)
    for t in range(30):
        q = joints_reaching(HANDLE + [0, 0.2 + 0.005 * t, 0.1])
        out = layer.step(frame(t, q, load=20.0 if t > 3 else 0.0))
    assert out.contact
    np.testing.assert_allclose(out.position, HANDLE, atol=1e-9)


def test_late_wrench_is_compensated_with_the_orientation_it_was_measured_at():
    """Turning the wrist quickly must not look like contact, although the wrench is late."""
    layer, previous = FusionLayer("drawer", CAMERA, config(), CAL), None
    for t in range(30):
        q = READY + np.array([0, 0, 0, 0, 0, 0.15 * np.sin(t), 0])
        now = frame(t, q)
        late = now if previous is None else dataclasses.replace(
            now, wrench=previous.wrench, wrench_stamp=t - 1
        )  # fmt: skip
        out = layer.step(late)
        np.testing.assert_allclose(out.wrench, 0, atol=1e-9)
        previous = now


def test_reset_forgets_the_previous_episode():
    layer = FusionLayer("drawer", CAMERA, config(), CAL)
    first = [layer.step(frame(t, READY, 10.0 * (t > 5), CAMERA.project(HANDLE))) for t in range(20)]
    layer.reset()
    again = [layer.step(frame(t, READY, 10.0 * (t > 5), CAMERA.project(HANDLE))) for t in range(20)]
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a.wrench, b.wrench)
        np.testing.assert_array_equal(a.position, b.position)


def test_layer_input_has_no_ground_truth():
    names = {f.name for f in dataclasses.fields(SensorFrame)}
    assert names == {
        "step", "wrench", "wrench_stamp", "wrench_fresh", "joints", "joint_velocities",
        "gripper", "camera", "camera_stamp",
    }  # fmt: skip


def test_matching_the_noise_changes_only_the_noise_settings():
    cfg = load_config()
    assert match_noise(cfg, 1.0) == cfg
    matched = match_noise(cfg, 4.0)
    assert matched["camera_std"] == [8.0, 8.0, 0.04]
    assert matched["force_torque"]["contact_on_n"] == 12.0
    assert matched["force_torque"]["contact_off_n"] == 6.0
    assert cfg == load_config()  # the original is untouched
    matched["camera_std"] = cfg["camera_std"]
    matched["force_torque"] = matched["force_torque"] | {
        name: cfg["force_torque"][name] for name in ("contact_on_n", "contact_off_n")
    }
    assert matched == cfg
