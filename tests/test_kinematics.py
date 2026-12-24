import numpy as np
import pytest

from forceres.sensors.kinematics import PinholeCamera, forward_kinematics, rot_z


def test_camera_round_trip():
    r = rot_z(0.3) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    cam = PinholeCamera(310, 305, 128, 127, 256, 256, r, np.array([0.1, -0.2, 1.5]))
    for p in np.random.default_rng(0).uniform(-0.3, 0.3, (20, 3)):
        np.testing.assert_allclose(cam.back_project(cam.project(p)), p, atol=1e-12)


def test_kinematics_give_a_rigid_hand():
    pose = forward_kinematics([0.1, -0.2, 0.3, -2.0, 0.2, 2.0, 0.5])
    np.testing.assert_allclose(pose.rotation @ pose.rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.norm(pose.grip - pose.sensor) == pytest.approx(0.097)


@pytest.mark.sim
@pytest.mark.parametrize("task", ["drawer", "plate"])
def test_against_the_simulator(task):
    """Our kinematics and camera must agree with MuJoCo while the arm moves."""
    import mujoco

    from forceres.envs.libero_env import PerturbedLiberoEnv
    from forceres.envs.signals import CAMERA, IMAGE_SIZE, TARGETS, CleanSignalReader

    env = PerturbedLiberoEnv(task)
    env.reset(seed=10_000)
    reader = CleanSignalReader(env)
    camera, rng = reader.camera(), np.random.default_rng(0)
    for _ in range(15):
        env.step(np.append(rng.uniform(-1, 1, 6), -1).astype(np.float32))
        # After a step, MuJoCo's poses are one 2 ms substep older than its joint angles.
        # Bring them to the same instant for an exact comparison.
        mujoco.mj_forward(reader.model, reader.data)
        clean = reader.read()
        pose = forward_kinematics(clean.joints)
        np.testing.assert_allclose(pose.grip, clean.grip, atol=1e-6)
        site = reader.data.site("gripper0_ft_frame")
        np.testing.assert_allclose(pose.sensor, site.xpos - reader.base, atol=1e-6)
        np.testing.assert_allclose(pose.rotation, site.xmat.reshape(3, 3), atol=1e-6)

    # The projected target must fall on that object in an actual rendered image.
    with mujoco.Renderer(reader.model, IMAGE_SIZE, IMAGE_SIZE) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(reader.data, camera=CAMERA)
        segmentation = renderer.render()
    body = reader.model.body(TARGETS[task][0]).id
    geoms = np.flatnonzero(reader.model.geom_bodyid == body)
    is_geom = segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
    rows, columns = np.nonzero(is_geom & np.isin(segmentation[..., 0], geoms))
    u, v, _ = camera.project(clean.target)
    assert np.hypot(columns - u, rows - v).min() < 1.5
    if task == "plate":
        np.testing.assert_allclose([columns.mean(), rows.mean()], [u, v], atol=3)
    env.close()
