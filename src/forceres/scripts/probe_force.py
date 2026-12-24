"""M1 check: is the wrist F/T sensor readable, and is contact force available at every substep?

Moves the arm in free space, then presses down until it touches something. Compares the modelled
wrist sensor with ground-truth contact force, read after every physics substep (D-002).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forceres.envs.headless import configure
from forceres.version import code_version


def gripper_contact_force(model, data, gripper_geoms: set[int], robot_geoms: set[int]) -> float:
    """Norm of the summed world-frame contact force between the gripper and anything not robot."""
    import mujoco

    total = np.zeros(3)
    wrench = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        first, second = c.geom1 in gripper_geoms, c.geom2 in gripper_geoms
        if first == second or (c.geom2 if first else c.geom1) in robot_geoms:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        # Contact-frame axes are rows of c.frame; the force acts from geom1 on geom2.
        total += (-1.0 if first else 1.0) * (c.frame.reshape(3, 3).T @ wrench[:3])
    return float(np.linalg.norm(total))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--free-steps", type=int, default=20)
    p.add_argument("--press-steps", type=int, default=60)
    p.add_argument("--out", type=Path, default=Path("results/m1/force_probe.json"))
    args = p.parse_args()
    configure()

    from lerobot.envs.libero import LiberoEnv, _get_suite

    env = LiberoEnv(
        task_suite=_get_suite("libero_goal"),
        task_id=args.task_id,
        task_suite_name="libero_goal",
        obs_type="pixels_agent_pos",
    )
    env.reset(seed=0)
    inner = env._env.env
    robot, sim = inner.robots[0], inner.sim
    model, data = sim.model._model, sim.data._data
    names = {i: sim.model.geom_id2name(i) or "" for i in range(model.ngeom)}
    gripper = {i for i, n in names.items() if n.startswith("gripper0")}
    robot_geoms = gripper | {i for i, n in names.items() if n.startswith("robot0")}

    substep_force: list[float] = []
    original_step = sim.step

    def step_and_record(*a, **k):
        original_step(*a, **k)
        substep_force.append(gripper_contact_force(model, data, gripper, robot_geoms))

    sim.step = step_and_record
    rows = []
    for t in range(args.free_steps + args.press_steps):
        pressing = t >= args.free_steps
        action = np.array([0, 0, -1.0 if pressing else 0.3, 0, 0, 0, -1.0], dtype=np.float32)
        start = len(substep_force)
        env.step(action)
        sub = np.array(substep_force[start:])
        rows.append((np.linalg.norm(robot.ee_force), sub.max(), sub[-1], len(sub)))
    r = np.array(rows)
    ft_dims = [int(robot.ee_force.size), int(robot.ee_torque.size)]
    env.close()

    contact = r[:, 1] > 1.0
    # Steps where the last substep alone would understate the peak: why D-002 logs substeps.
    missed = r[contact, 1] - r[contact, 2]
    summary = {
        "code_version": code_version(),
        "sensors": robot.gripper.important_sensors,
        "ft_dims": ft_dims,
        "substeps_per_step": sorted({int(n) for n in r[:, 3]}),
        "gripper_geoms": len(gripper),
        "contact_steps": int(contact.sum()),
        "sensor_force_N_no_contact_mean": round(float(r[~contact, 0].mean()), 2),
        "sensor_force_N_contact_mean": round(float(r[contact, 0].mean()), 2) if any(contact) else 0,
        "true_force_N_no_contact_max": round(float(r[~contact, 1].max()), 3),
        "true_force_N_peak_substep": round(float(r[:, 1].max()), 2),
        "true_force_N_peak_last_substep_only": round(float(r[:, 2].max()), 2),
        "largest_peak_missed_in_one_step_N": round(float(missed.max()), 2) if any(contact) else 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
