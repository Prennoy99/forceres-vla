"""Offline force/torque calibration (D-014): tilt the wrist in free space, record, solve.

Writes configs/ft_calibration.yaml, which Python and C++ both load.
"""

from __future__ import annotations

import argparse

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from forceres.fusion.ft_pipeline import calibrate_gravity
from forceres.sensors.kinematics import forward_kinematics
from forceres.version import REPO_ROOT

REST = 8  # steps to let the arm settle; robosuite ends an episode at 1000 steps in total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orientations", type=int, default=20)
    p.add_argument("--samples", type=int, default=15, help="readings averaged per orientation")
    p.add_argument("--max-tilt", type=float, default=35.0, help="degrees about each axis")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from forceres.envs.libero_env import PerturbedLiberoEnv
    from forceres.envs.signals import CleanSignalReader
    from forceres.sensors.models import SensorSuite

    env = PerturbedLiberoEnv("drawer")
    env.reset(seed=args.seed)
    reader = CleanSignalReader(env)
    suite = SensorSuite(reader.camera())
    suite.reset(args.seed, reader.read())
    rng = np.random.default_rng(args.seed)

    def hold(position, rotation, steps, servo=True):
        """Servo the hand to a pose, using the same noisy joint readings as everything else."""
        frames, contact, joints = [], 0.0, reader.read().joints
        for _ in range(steps):
            pose = forward_kinematics(joints)
            turn = Rotation.from_matrix(rotation @ pose.rotation.T).as_rotvec()
            # Full scale is 5 cm and 0.5 rad per step; stay well below that.
            command = np.concatenate([(position - pose.grip) / 0.05, turn / 0.5])
            if not servo:  # correcting against noisy joints would shake the arm
                command = np.zeros(6)
            command = np.append(np.clip(command, -0.3, 0.3), -1.0).astype(np.float32)
            _, _, _, _, info = env.step(command)
            frames.append(suite.step(reader.read()))
            joints = frames[-1].joints
            contact = max(contact, info["contact_force_max"])
        return frames, contact

    start = forward_kinematics(reader.read().joints)
    position = start.grip + np.array([0.0, 0.0, 0.10])  # up, away from the objects
    hold(position, start.rotation, 40)
    rotations, wrenches, spread = [], [], []
    for _ in range(args.orientations):
        tilt = np.append(np.radians(args.max_tilt) * rng.uniform(-1, 1, 2), 0.0)
        rotation = Rotation.from_rotvec(tilt).as_matrix() @ start.rotation
        _, moving = hold(position, rotation, 22)
        frames, resting = hold(position, rotation, REST + args.samples, servo=False)
        if max(moving, resting) > 0:
            raise RuntimeError("the gripper touched something during calibration")
        frames = frames[REST:]
        rotations.append(forward_kinematics(np.mean([f.joints for f in frames], axis=0)).rotation)
        wrenches.append(np.mean([f.wrench for f in frames], axis=0))
        spread.append(np.std([f.wrench[:3] for f in frames], axis=0).mean())
    model, data = reader.model, reader.data
    hand = model.body("gripper0_right_gripper").id
    frame = data.site("gripper0_ft_frame")
    true_mass = float(model.body_subtreemass[hand])
    true_com = frame.xmat.reshape(3, 3).T @ (data.subtree_com[hand] - frame.xpos)
    env.close()

    cal = calibrate_gravity(np.array(rotations), np.array(wrenches))
    down = np.array(rotations)[:, 2, 2]
    print(f"tilt covered: {np.degrees(np.arccos(-down)).max():.0f} deg from vertical")
    print(f"mass {cal.mass:.4f} kg, centre of mass {np.round(1e3 * cal.com, 2)} mm")
    print(f"simulator's own: {true_mass:.4f} kg, {np.round(1e3 * true_com, 2)} mm")
    print(f"bias {np.round(cal.bias, 3)}")
    print(f"residual rms: {cal.residual_force:.3f} N, {cal.residual_torque:.4f} Nm")
    print(f"force spread while resting: {np.mean(spread):.2f} N")
    out = REPO_ROOT / "configs/ft_calibration.yaml"
    header = "# Written by forceres-calibrate-ft (D-014). Sensor frame, SI units.\n"
    out.write_text(
        header
        + yaml.safe_dump(
            {
                "mass": round(cal.mass, 5),
                "com": [round(float(x), 6) for x in cal.com],
                "bias": [round(float(x), 5) for x in cal.bias],
            },
            sort_keys=False,
        )
    )


if __name__ == "__main__":
    main()
