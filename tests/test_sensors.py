import dataclasses

import numpy as np
import pytest

from forceres.sensors.kinematics import PinholeCamera
from forceres.sensors.models import (
    DT,
    CleanSignals,
    ForceTorqueSensor,
    SensorFrame,
    SensorSuite,
    load_config,
)

CAMERA = PinholeCamera(300, 300, 128, 128, 256, 256, np.eye(3), np.zeros(3))
WRENCH = np.array([1.0, -2.0, 5.0, 0.1, 0.2, -0.3])
NEAR, FAR = np.array([0.0, 0.0, 1.01]), np.array([0.0, 0.0, 0.5])


def clean(wrench=WRENCH, grip=FAR, target=(0.0, 0.0, 1.0), joints=None) -> CleanSignals:
    joints = np.arange(7) / 10 if joints is None else joints
    return CleanSignals(np.asarray(wrench), joints, np.array([0.02, -0.02]), grip, np.array(target))


def run(n, k=1.0, seed=0, cfg=None, signal=None, **kwargs):
    signal = signal or (lambda t: clean(**kwargs))
    suite = SensorSuite(CAMERA, k, cfg)
    return [suite.reset(seed, signal(0))] + [suite.step(signal(t)) for t in range(1, n)]


def without(*names, section="force_torque") -> dict:
    cfg = load_config()
    for n in names:
        cfg[section][n] = np.zeros_like(cfg[section][n], dtype=float).tolist()
    return cfg


@pytest.mark.parametrize("k", [0.5, 1.0, 2.0, 4.0])
def test_force_noise_matches_config(k):
    cfg = without("bias_init_std", "bias_walk_std", "dropout")
    error = np.array([f.wrench for f in run(6000, k, cfg=cfg)]) - WRENCH
    want = k * np.array(load_config()["force_torque"]["noise_std"])
    np.testing.assert_allclose(error.std(axis=0), want, rtol=0.1)
    assert (np.abs(error.mean(axis=0)) < 4 * want / np.sqrt(6000)).all()


@pytest.mark.parametrize("k", [1.0, 2.0])
def test_force_bias_starts_and_grows_as_configured(k):
    cfg = without("noise_std", "dropout")
    bias = np.empty((800, 201, 6))
    for seed in range(800):  # the force sensor alone, to keep this quick
        sensor = ForceTorqueSensor(cfg["force_torque"], k, cfg["max_dropout"])
        sensor.reset(np.random.default_rng(seed), WRENCH)
        for t in range(201):
            sensor.read(t, WRENCH)
            bias[seed, t] = sensor.value - WRENCH
    ft = load_config()["force_torque"]
    init, walk = np.array(ft["bias_init_std"]), np.array(ft["bias_walk_std"])
    np.testing.assert_allclose(bias[:, 0].std(axis=0), k * init, rtol=0.1)
    # A random walk: variance grows linearly with time.
    np.testing.assert_allclose(
        bias[:, 200].std(axis=0), k * np.sqrt(init**2 + 199 * walk**2), rtol=0.1
    )


def test_force_delay_is_exactly_one_step():
    cfg = without("noise_std", "bias_init_std", "bias_walk_std", "dropout")
    frames = run(20, cfg=cfg, signal=lambda t: clean(wrench=np.full(6, float(t))))
    assert [f.wrench[0] for f in frames] == [0.0, *map(float, range(19))]
    assert [f.wrench_stamp for f in frames] == list(range(-1, 19))


def test_lost_force_samples_hold_the_last_value():
    frames = run(20000)
    lost = [i for i, f in enumerate(frames) if not f.wrench_fresh]
    assert len(lost) / 20000 == pytest.approx(0.01, rel=0.25)
    for i in lost[1:]:
        np.testing.assert_array_equal(frames[i].wrench, frames[i - 1].wrench)
        assert frames[i].wrench_stamp == frames[i - 1].wrench_stamp


@pytest.mark.parametrize("k", [1.0, 4.0])
def test_encoder_noise_matches_config(k):
    frames = run(6000, k)
    q = np.array([f.joints for f in frames]) - np.arange(7) / 10
    np.testing.assert_allclose(q.std(axis=0), k * 0.001, rtol=0.1)
    g = np.array([f.gripper for f in frames]) - [0.02, -0.02]
    np.testing.assert_allclose(g.std(axis=0), k * 0.0002, rtol=0.1)
    dq = np.array([f.joint_velocities for f in frames[1:]])
    np.testing.assert_allclose(dq.std(axis=0), k * 0.001 * np.sqrt(2) / DT, rtol=0.1)


@pytest.mark.parametrize("k", [0.5, 1.0, 2.0])
def test_camera_noise_matches_config(k):
    uvz = np.array([f.camera for f in run(12000, k) if f.camera is not None])
    np.testing.assert_allclose(uvz.std(axis=0), k * np.array([2.0, 2.0, 0.01]), rtol=0.1)
    np.testing.assert_allclose(uvz.mean(axis=0), [128, 128, 1.0], atol=0.2)


def test_camera_runs_at_10_hz_and_is_100_ms_late():
    cfg = without("pixel_noise_std", "depth_noise_std", "dropout", section="camera")
    frames = run(40, cfg=cfg, signal=lambda t: clean(target=(0.0, 0.0, 1.0 + t)))
    arrivals = [f for f in frames if f.camera is not None]
    assert [f.step for f in arrivals] == list(range(2, 40, 2))
    for f in arrivals:
        assert f.camera_stamp == f.step - 2
        assert f.camera[2] == pytest.approx(1.0 + f.camera_stamp)


@pytest.mark.parametrize(
    ("k", "grip", "rate"),
    [(1, FAR, 0.1), (1, NEAR, 0.5), (0.5, NEAR, 0.25), (2, FAR, 0.2), (4, NEAR, 0.95)],
)
def test_camera_dropout_and_occlusion(k, grip, rate):
    frames = run(12000, k, grip=grip)
    received = sum(f.camera is not None for f in frames)
    assert 1 - received / 5999 == pytest.approx(rate, abs=0.02)


def test_target_outside_the_image_is_not_seen():
    assert all(f.camera is None for f in run(50, target=(5.0, 0.0, 1.0)))
    assert all(f.camera is None for f in run(50, target=(0.0, 0.0, -1.0)))


def test_k_zero_is_perfect_apart_from_rate_and_delay():
    frames = run(50, k=0)
    assert all((f.wrench == WRENCH).all() and f.wrench_fresh for f in frames)
    assert all(f.camera == pytest.approx([128, 128, 1.0]) for f in frames[2::2])


def test_seed_reproduces_everything_and_k_only_scales_the_noise():
    a, b, other, louder = run(100), run(100), run(100, seed=1), run(100, k=2.0)
    for x, y in zip(a, b, strict=True):
        for field in dataclasses.fields(SensorFrame):
            np.testing.assert_array_equal(getattr(x, field.name), getattr(y, field.name))
    assert not np.allclose(a[5].wrench, other[5].wrench)
    np.testing.assert_allclose(louder[5].wrench - WRENCH, 2 * (a[5].wrench - WRENCH))


def test_sensors_have_independent_streams():
    base, changed = run(200), run(200, grip=NEAR)  # changes camera dropout only
    assert [f.camera is None for f in base] != [f.camera is None for f in changed]
    for x, y in zip(base, changed, strict=True):
        np.testing.assert_array_equal(x.wrench, y.wrench)
        np.testing.assert_array_equal(x.joints, y.joints)


def test_nothing_newer_than_the_delay_leaks_through():
    """Changing the truth at step 10 must not show up before each sensor's delay has passed."""
    moved = clean(wrench=WRENCH + 100, target=(0.1, 0.0, 1.0))
    before = run(20)
    after = run(20, signal=lambda t: clean() if t < 10 else moved)
    assert all((a.wrench == b.wrench).all() for a, b in zip(before[:11], after[:11], strict=True))
    assert (after[11].wrench - before[11].wrench == pytest.approx(np.full(6, 100.0))) or (
        not after[11].wrench_fresh
    )
    for a, b in zip(before[:12], after[:12], strict=True):
        np.testing.assert_array_equal(a.camera, b.camera)
