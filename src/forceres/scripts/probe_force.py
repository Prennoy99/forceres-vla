"""M1 check: is the wrist F/T sensor readable, and is contact force available at every substep?

Moves the arm in free space, then presses down until it touches something. Compares the modelled
wrist sensor with ground-truth contact force, read after every physics substep (D-002).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forceres.envs.contact import ContactForceRecorder
from forceres.envs.headless import configure
from forceres.version import code_version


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
    recorder = ContactForceRecorder(sim)
    rows = []
    for t in range(args.free_steps + args.press_steps):
        pressing = t >= args.free_steps
        action = np.array([0, 0, -1.0 if pressing else 0.3, 0, 0, 0, -1.0], dtype=np.float32)
        env.step(action)
        sub = recorder.drain()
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
        "gripper_geoms": int(recorder.gripper.sum()),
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
