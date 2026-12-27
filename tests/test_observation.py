import numpy as np
import pytest

from forceres.fusion.layer import FusionLayer, load_calibration, load_config
from forceres.policies.observation import (
    CONDITIONS,
    SensedObservation,
    Truth,
    layout,
    sensed_size,
)
from forceres.sensors.kinematics import PinholeCamera, forward_kinematics
from forceres.sensors.models import CleanSignals, SensorSuite

HOME = np.array([0.0, -0.16, 0.0, -2.44, 0.0, 2.23, 0.79])
CAMERA = PinholeCamera(
    300.0, 300.0, 128.0, 128.0, 256, 256, np.diag([1.0, -1.0, -1.0]), np.array([-0.6, 0.0, 1.5])
)
NOT_TRUTH = [c for c in CONDITIONS if c != "privileged"]


def clean(target=(0.69, -0.13, 0.10), wrench=0.0, joints=HOME):
    return CleanSignals(
        wrench=np.full(6, float(wrench)),
        joints=np.asarray(joints, dtype=float),
        gripper=np.array([0.04, -0.04]),
        grip=forward_kinematics(joints).grip,
        target=np.array(target),
    )


class Trap:
    """Stands in for ground truth: touching it in any way fails the test."""

    def __getattribute__(self, name):
        raise AssertionError(f"ground truth was read: {name}")


@pytest.mark.parametrize("condition", NOT_TRUTH)
def test_no_input_comes_from_ground_truth(condition):
    assert "truth" not in {source for _, _, source in layout(condition)}
    assert not [name for name, _, _ in layout(condition) if "true" in name]


@pytest.mark.parametrize("condition", NOT_TRUTH)
def test_ground_truth_is_refused(condition):
    frame = SensorSuite(CAMERA).reset(0, clean())
    fused = FusionLayer("drawer", CAMERA).step(frame)
    builder = SensedObservation(condition, load_calibration())
    for truth in (Trap(), Truth(clean(), 0.0, np.zeros(2))):
        with pytest.raises(ValueError, match="ground truth"):
            builder.build(frame, fused, truth)


@pytest.mark.parametrize("condition", NOT_TRUTH)
def test_the_world_is_only_visible_through_sensor_readings(condition):
    """The object jumps 5 cm at step 3. The first image showing it is taken at step 4 and arrives
    at step 6, so until then nothing in the observation may differ."""

    def run(jump):
        suite, fusion = SensorSuite(CAMERA, k=0.0), FusionLayer("drawer", CAMERA)
        builder, out = SensedObservation(condition, load_calibration()), []
        for step in range(7):
            world = clean(target=(0.69 + jump * (step >= 3), -0.13, 0.10))
            frame = suite.reset(3, world) if step == 0 else suite.step(world)
            out.append(builder.build(frame, fusion.step(frame)))
        return np.array(out)

    still, moved = run(0.0), run(0.05)
    np.testing.assert_array_equal(still[:6], moved[:6])
    assert not np.array_equal(still[6], moved[6])


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_size_matches_the_layout(condition):
    suite = SensorSuite(CAMERA)
    fusion, builder = (
        FusionLayer("drawer", CAMERA),
        SensedObservation(condition, load_calibration()),
    )
    for step in range(6):
        frame = suite.reset(0, clean()) if step == 0 else suite.step(clean())
        truth = Truth(clean(), 0.0, np.zeros(2)) if condition == "privileged" else None
        obs = builder.build(frame, fusion.step(frame), truth)
        assert obs.shape == (sensed_size(condition),) and np.isfinite(obs).all()


def test_no_force_condition_is_blind_to_force():
    """E6: a push changes nothing, not even through the object tracker."""

    def run(condition, wrench):
        suite = SensorSuite(CAMERA)
        fusion = FusionLayer("drawer", CAMERA, use_force=condition != "fused_no_force")
        builder, out = SensedObservation(condition), []
        for step in range(30):
            grip = forward_kinematics(HOME).grip  # the object is in the hand: contact update on
            world = clean(target=grip, wrench=wrench if step > 5 else 0.0)
            frame = suite.reset(1, world) if step == 0 else suite.step(world)
            out.append(builder.build(frame, fusion.step(frame)))
        return np.array(out)

    np.testing.assert_array_equal(run("fused_no_force", 0.0), run("fused_no_force", 30.0))
    assert not np.array_equal(run("fused", 0.0), run("fused", 30.0))


def test_raw_condition_holds_the_last_image():
    suite, builder = SensorSuite(CAMERA, k=0.0), SensedObservation("raw")
    names = {}
    start = 0
    for name, size, _ in layout("raw"):
        names[name], start = slice(start, start + size), start + size
    rows = []
    for step in range(8):
        frame = suite.reset(0, clean()) if step == 0 else suite.step(clean())
        rows.append(builder.build(frame))
    valid = [bool(r[names["camera_valid"]][0]) for r in rows]
    assert valid == [False, False, True, False, True, False, True, False]
    np.testing.assert_allclose(rows[3][names["camera"]], rows[2][names["camera"]])
    np.testing.assert_allclose(20 * rows[3][names["camera_age"]], 3)
    np.testing.assert_allclose(20 * rows[0][names["camera_age"]], 20)


def test_privileged_push_has_the_environments_sign():
    c, hand = load_calibration(), forward_kinematics(HOME)
    from forceres.fusion.ft_pipeline import gravity_wrench

    push = np.array([0.0, 0.0, 10.0])  # the table pushes the gripper up
    reading = gravity_wrench(hand.rotation, c.mass, c.com)
    reading[:3] += -hand.rotation.T @ push
    signals = CleanSignals(reading, HOME, np.array([0.04, -0.04]), hand.grip, np.zeros(3))
    obs = SensedObservation("privileged", c).build(None, None, Truth(signals, 10.0, np.zeros(2)))
    np.testing.assert_allclose(obs[24:27], push, atol=1e-5)
    assert obs[30] == 1.0


def test_capping_the_uncertainty_changes_nothing_else():
    cap = np.array(load_config()["object_std_cap"])
    suite, fusion = SensorSuite(CAMERA, k=4.0), FusionLayer("drawer", CAMERA)
    free = SensedObservation("fused", load_calibration())
    capped = SensedObservation("fused", load_calibration(), cap)
    start = [name for name, _, _ in layout("fused")].index("object_std")
    at = sum(size for _, size, _ in layout("fused")[:start])
    exceeded = False
    for step in range(60):
        frame = suite.reset(0, clean()) if step == 0 else suite.step(clean())
        state = fusion.step(frame)
        a, b = free.build(frame, state), capped.build(frame, state)
        exceeded |= bool((a[at : at + 6] > cap).any())
        np.testing.assert_allclose(b[at : at + 6], np.minimum(a[at : at + 6], cap), rtol=1e-6)
        np.testing.assert_array_equal(
            np.delete(a, range(at, at + 6)), np.delete(b, range(at, at + 6))
        )
    assert exceeded
