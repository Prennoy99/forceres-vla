"""M2 acceptance: run one VLA episode and plot clean against modelled sensor signals."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from forceres.envs.perturbations import TASKS, sample
from forceres.version import REPO_ROOT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="drawer", choices=list(TASKS))
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch

    from forceres.envs.libero_env import PerturbedLiberoEnv
    from forceres.envs.signals import CleanSignalReader
    from forceres.policies.vla import BaseVLA
    from forceres.sensors.models import SensorSuite
    from forceres.viz.sensors import plot_sensor_episode

    ranges = yaml.safe_load((REPO_ROOT / "configs/perturbations.yaml").read_text())["m1"]
    vla, env = BaseVLA(args.device), PerturbedLiberoEnv(args.task)
    obs, _ = env.reset(seed=args.seed, perturbation=sample(args.task, ranges, args.seed))
    torch.manual_seed(args.seed)
    reader = CleanSignalReader(env)
    camera, clean = reader.camera(), reader.read()
    suite = SensorSuite(camera, args.k)
    frame = suite.reset(args.seed, clean)

    log, t, done = defaultdict(list), 0, False
    while True:
        log["wrench_true"].append(clean.wrench)
        log["wrench"].append(frame.wrench)
        log["wrench_stamp"].append(frame.wrench_stamp)
        log["bias"].append(suite.force_torque.bias.copy())
        log["joints_true"].append(clean.joints)
        log["joints"].append(frame.joints)
        log["target"].append(clean.target)
        log["distance"].append(np.linalg.norm(clean.target - clean.grip))
        log["pixel_true"].append(camera.project(clean.target))
        nothing = np.full(3, np.nan)
        log["camera"].append(nothing if frame.camera is None else frame.camera)
        log["camera_stamp"].append(frame.camera_stamp)
        log["camera_point"].append(
            nothing if frame.camera is None else camera.back_project(frame.camera)
        )
        if done:
            break
        if t % 10 == 0:
            chunk = vla.plan([obs], [env.task_description], 10)[0]
        obs, _, terminated, truncated, info = env.step(chunk[t % 10])
        clean = reader.read()
        frame = suite.step(clean)
        t, done = t + 1, terminated or truncated
    env.close()

    log = {k: np.array(v) for k, v in log.items()}
    name = f"sensors_{args.task}_{args.seed}"
    data = REPO_ROOT / "outputs/sensor_demo" / f"{name}.npz"
    data.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data, **log)
    outcome = "success" if info["is_success"] else "failure"
    plot_sensor_episode(
        log,
        Path(REPO_ROOT / "results/figures" / f"{name}.png"),
        f"Truth and sensor model, {args.task} task, seed {args.seed} ({outcome}), k = {args.k:g}",
    )

    arrived = log["camera_stamp"] >= 0
    error = log["camera_point"][arrived] - log["target"][log["camera_stamp"][arrived]]
    images = (len(arrived) - 1) // 2
    print(f"{outcome} after {t} steps; {arrived.sum()} of {images} images arrived")
    print(f"camera 3-D RMSE {1e3 * np.sqrt((error**2).sum(axis=1).mean()):.1f} mm")
    print(f"wrist force: median {np.median(np.linalg.norm(log['wrench_true'][:, :3], axis=1)):.1f}")


if __name__ == "__main__":
    main()
