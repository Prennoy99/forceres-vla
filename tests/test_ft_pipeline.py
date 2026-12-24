import numpy as np
import pytest
from scipy.signal import butter, lfilter
from scipy.spatial.transform import Rotation

from forceres.fusion.ft_pipeline import (
    ForceTorquePipeline,
    GravityCalibration,
    butterworth2,
    calibrate_gravity,
    gravity_wrench,
)

MASS, COM = 0.52, np.array([0.001, -0.002, 0.05])
CFG = {
    "filter": "butterworth2",
    "cutoff_hz": 5.0,
    "contact_on_n": 3.0,
    "contact_off_n": 1.5,
    "bias_rate": 0.02,
}
DOWN = np.diag([1.0, -1.0, -1.0])
CAL = GravityCalibration(MASS, COM, np.zeros(6))
FREE = gravity_wrench(DOWN, MASS, COM)


def feed(pipe, wrenches, rotation=DOWN):
    return [pipe.step(w, True, rotation, rotation) for w in wrenches]


def test_calibration_recovers_mass_com_and_bias():
    rng = np.random.default_rng(0)
    poses = Rotation.from_rotvec(np.radians(35) * rng.uniform(-1, 1, (20, 3))).as_matrix() @ DOWN
    bias = np.array([0.4, -0.3, 0.6, 0.01, -0.02, 0.015])
    clean = np.array([gravity_wrench(r, MASS, COM) for r in poses]) + bias
    exact = calibrate_gravity(poses, clean)
    assert exact.mass == pytest.approx(MASS)
    np.testing.assert_allclose(exact.com, COM, atol=1e-9)
    np.testing.assert_allclose(exact.bias, bias, atol=1e-9)
    noise = rng.normal(0, [0.5] * 3 + [0.02] * 3, (15, 20, 6)).mean(axis=0)
    noisy = calibrate_gravity(poses, clean + noise)
    assert noisy.mass == pytest.approx(MASS, rel=0.15)


def test_filter_matches_scipy():
    b, a = butterworth2(5.0, 20.0)
    want_b, want_a = butter(2, 5.0, fs=20.0)
    np.testing.assert_allclose(b, want_b, atol=1e-12)
    np.testing.assert_allclose(a, want_a, atol=1e-12)
    x = np.random.default_rng(0).normal(0, 0.3, (50, 6))  # below the contact threshold
    pipe = ForceTorquePipeline(CFG | {"bias_rate": 0.0}, CAL)
    pipe.bias_samples = 10**9  # freeze the bias at zero
    out = np.array([e.wrench for e in feed(pipe, x + FREE)])
    want = lfilter(want_b, want_a, x, axis=0)
    np.testing.assert_allclose(out[:, :3], -want[:, :3] @ DOWN.T, atol=1e-8)


@pytest.mark.parametrize("tilt", [0.0, 0.5, -1.0])
def test_no_load_in_free_space_at_any_orientation(tilt):
    r = Rotation.from_rotvec([tilt, 0.3 * tilt, 0]).as_matrix() @ DOWN
    out = feed(ForceTorquePipeline(CFG, CAL), [gravity_wrench(r, MASS, COM)] * 5, r)
    np.testing.assert_allclose(out[-1].wrench, 0, atol=1e-12)


def test_direction_pressing_down_gives_an_upward_force():
    """Pressing on a table: the sensor carries less weight, the table pushes the hand up."""
    pipe = ForceTorquePipeline(CFG, CAL)
    feed(pipe, [FREE] * 5)
    up_in_base = np.array([0.0, 0.0, 10.0])
    reading = FREE - np.concatenate([DOWN.T @ up_in_base, np.zeros(3)])
    out = feed(pipe, [reading] * 40)[-1]
    np.testing.assert_allclose(out.wrench[:3], up_in_base, atol=1e-6)
    assert out.contact and out.contact_steps == 40


def test_bias_is_tracked_only_without_contact():
    pipe, bias = ForceTorquePipeline(CFG, CAL), np.array([0.8, -0.5, 0.6, 0.02, 0, 0])
    rng = np.random.default_rng(1)
    noise = rng.normal(0, [0.5] * 3 + [0.02] * 3, (300, 6))
    feed(pipe, FREE + bias + noise)
    np.testing.assert_allclose(pipe.bias, bias, atol=0.25)
    before = pipe.bias.copy()
    feed(pipe, [FREE + bias + np.array([0, 0, 20.0, 0, 0, 0])] * 100)
    np.testing.assert_array_equal(pipe.bias, before)


def test_contact_has_hysteresis():
    pipe = ForceTorquePipeline(CFG | {"bias_rate": 0.0}, CAL)
    pipe.bias_samples = 10**9
    levels = [0, 2, 2.9, 3.1, 2, 1.6, 1.4, 2.9, 3.1]
    flags = [e.contact for e in feed(pipe, [FREE + [0, 0, f, 0, 0, 0] for f in levels])]
    assert flags == [False, False, False, True, True, True, False, False, True]


def test_no_false_contact_from_noise_alone():
    rng, false_alarms = np.random.default_rng(2), 0
    for _ in range(20):
        noise = rng.normal(0, [0.5] * 3 + [0.02] * 3, (300, 6))
        out = feed(ForceTorquePipeline(CFG, CAL), FREE + noise)
        false_alarms += sum(e.contact for e in out)
    assert false_alarms / 6000 < 0.001
