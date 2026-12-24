import numpy as np
import pytest
from scipy.stats import chi2

from forceres.fusion.ekf import CHI2_99_3DOF, LOCKOUT, ObjectEKF, camera_jacobian
from forceres.sensors.kinematics import PinholeCamera
from forceres.sensors.models import DT

# Looks down at the table from the front, like LIBERO's agent view.
ROTATION = np.array([[0, 1, 0], [0.6, 0, -0.8], [-0.8, 0, -0.6]], dtype=float)
CAMERA = PinholeCamera(309, 309, 128, 128, 256, 256, ROTATION, np.array([0.0, -0.1, 1.5]))
STD = np.array([2.0, 2.0, 0.01])
CFG = {
    "initial_position": [0.7, 0.0, 0.1],
    "initial_position_std": [0.02, 0.02, 0.02],
    "initial_velocity_std": [0.05, 0.05, 0.05],
    "accel_std": [0.3, 0.3, 0.3],
}


def simulate(seed, steps=200, contact_std=None):
    """Truth drawn from the filter's own model, so that its statistics must come out right."""
    rng = np.random.default_rng(seed)
    p = np.array(CFG["initial_position"]) + 0.02 * rng.standard_normal(3)
    v = 0.05 * rng.standard_normal(3)
    truth, images = [], []
    for t in range(steps):
        if t:
            a = 0.3 * rng.standard_normal(3)
            p, v = p + DT * v + DT**2 / 2 * a, v + DT * a
        truth.append(np.concatenate([p, v]))
        images.append(CAMERA.project(p) + STD * rng.standard_normal(3))
    return np.array(truth), images


def test_jacobian_matches_finite_differences():
    p, eps = np.array([0.65, 0.08, 0.05]), 1e-6
    numeric = np.array(
        [(CAMERA.project(p + d) - CAMERA.project(p - d)) / (2 * eps) for d in eps * np.eye(3)]
    ).T
    np.testing.assert_allclose(camera_jacobian(CAMERA, p)[:, :3], numeric, rtol=1e-5, atol=1e-5)


def test_gate_is_the_99_percent_quantile():
    assert pytest.approx(chi2.ppf(0.99, 3)) == CHI2_99_3DOF


def test_filter_is_consistent():
    """NIS and NEES must follow their chi-square distributions."""
    nis, nees, errors, raw = [], [], [], []
    for seed in range(40):
        truth, images = simulate(seed, 100)
        f = ObjectEKF(CFG, STD, CAMERA)
        for t, (x, z) in enumerate(zip(truth, images, strict=True)):
            f.step(False, None, z if t % 2 == 0 else None, t)
            if t % 2 == 0:
                nis.append(f.nis)
                raw.append(CAMERA.back_project(z) - x[:3])
            state, p = f.state
            nees.append((x - state) @ np.linalg.solve(p, x - state))
            errors.append(x[:3] - state[:3])
    assert np.mean(nis) == pytest.approx(3.0, rel=0.1)
    assert np.mean(nees) == pytest.approx(6.0, rel=0.15)
    inside = np.mean((np.array(nis) > chi2.ppf(0.025, 3)) & (np.array(nis) < chi2.ppf(0.975, 3)))
    assert inside == pytest.approx(0.95, abs=0.02)
    # The object here accelerates hard all the time, so the gain over single images is modest.
    assert np.sqrt(np.mean(np.square(errors))) < 0.9 * np.sqrt(np.mean(np.square(raw)))


def test_late_images_give_the_same_answer_as_punctual_ones():
    truth, images = simulate(3)
    touch = [x[:3] + 0.004 if 60 <= t < 120 else None for t, x in enumerate(truth)]
    cfg = CFG | {
        "contact_update": {"kind": "position", "std": [0.01] * 3},
        "accel_std_contact": [0.5] * 3,
    }
    punctual, late = (ObjectEKF(cfg, STD, CAMERA) for _ in range(2))
    for t in range(200):
        on_time = images[t] if t % 2 == 0 else None
        punctual.step(touch[t] is not None, touch[t], on_time, t)
        arrives = images[t - 2] if t >= 2 and t % 2 == 0 else None
        late.step(touch[t] is not None, touch[t], arrives, t - 2)
    # Once no more images arrive, both have seen the same data except the last two images.
    for t in (200, 201, 202, 203):
        z = images[t - 2] if t - 2 < 200 and t % 2 == 0 else None
        late.step(False, None, z, t - 2)
        punctual.step(False, None, None, t)
    np.testing.assert_allclose(late.state[0], punctual.state[0], atol=1e-12)
    np.testing.assert_allclose(late.state[1], punctual.state[1], atol=1e-12)


def test_single_outlier_is_rejected():
    truth, images = simulate(1)
    f = ObjectEKF(CFG, STD, CAMERA)
    for t in range(100):
        f.step(False, None, images[t], t)
    before = np.linalg.norm(f.state[0][:3] - truth[99][:3])
    f.step(False, None, images[100] + [80, 0, 0], 100)
    assert f.rejections >= 1 and f.resets == 0
    assert np.linalg.norm(f.state[0][:3] - truth[100][:3]) < before + 0.01


def test_lockout_recovers_after_five_rejections():
    f = ObjectEKF(CFG | {"accel_std": [0.01] * 3}, STD, CAMERA)
    start, moved = np.array([0.7, 0.0, 0.1]), np.array([0.7, 0.25, 0.1])
    for t in range(60):
        f.step(False, None, CAMERA.project(start), t)
    for i in range(LOCKOUT):
        assert f.resets == 0
        f.step(False, None, CAMERA.project(moved), 60 + i)
    assert f.resets == 1
    np.testing.assert_allclose(f.state[0][:3], moved, atol=1e-9)
    f.step(False, None, CAMERA.project(moved), 65)
    assert f.nis < 1


def test_contact_update_helps_while_the_camera_is_blind():
    errors = {}
    for use in (False, True):
        squared = []
        for seed in range(20):
            truth, images = simulate(seed, 120)
            f = ObjectEKF(
                CFG | {"contact_update": {"kind": "position", "std": [0.005] * 3}}, STD, CAMERA
            )
            rng = np.random.default_rng(seed)
            for t in range(120):
                blind = t >= 60
                hand = truth[t][:3] + 0.005 * rng.standard_normal(3)
                f.step(blind, hand if blind and use else None, None if blind else images[t], t)
            squared.append(np.sum((f.state[0][:3] - truth[-1][:3]) ** 2))
        errors[use] = np.sqrt(np.mean(squared))
    assert errors[True] < 0.1 * errors[False]


def test_covariance_stays_symmetric_and_positive():
    truth, images = simulate(5, 300)
    f = ObjectEKF(CFG, STD, CAMERA)
    for t in range(300):
        f.step(False, None, images[t] if t % 3 else None, t)
    p = f.state[1]
    np.testing.assert_allclose(p, p.T, atol=1e-15)
    assert np.linalg.eigvalsh(p).min() > 0
