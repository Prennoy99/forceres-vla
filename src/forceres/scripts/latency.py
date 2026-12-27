"""Time the Python pipeline on the logs that the C++ node replays, then compare the two.

  scripts/ros.sh run "ros2 run forceres_bridge replay --rate 20 --steps 1000 --out results/m7/latency_cpp_20hz.csv"
  forceres-latency --rate 20 --steps 1000

Per control step: the whole computation (fusion, observation, policy) and the policy alone.
"""  # noqa: E501

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml

from forceres.fusion.layer import FusionLayer
from forceres.fusion.score import frames, load_episode
from forceres.policies.observation import SensedObservation
from forceres.policies.residual import ResidualPolicy
from forceres.version import REPO_ROOT

RESULTS = REPO_ROOT / "results/m7"


def time_python(policy: ResidualPolicy, paths: list[Path], rate: float, steps: int) -> np.ndarray:
    rows, due = [], time.monotonic()
    for path in paths:
        episode = load_episode(path)
        actions = episode["truth"]["action"]
        layer = FusionLayer(episode["attrs"]["task"], episode["camera"])
        builder = SensedObservation("fused")
        for t, (frame, action) in enumerate(zip(frames(episode), actions, strict=False)):
            if len(rows) == steps:
                return np.array(rows)
            if rate:
                due += 1.0 / rate
                time.sleep(max(0.0, due - time.monotonic()))
            began = time.perf_counter()
            sensed = builder.build(frame, layer.step(frame))
            obs = np.concatenate([sensed, action, [t / 300, t % 10 / 10]]).astype(np.float32)
            fused = time.perf_counter()
            policy(obs)
            done = time.perf_counter()
            rows.append([1e6 * (done - began), 1e6 * (done - fused)])
    return np.array(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", default="drawer_fused_s0")
    p.add_argument("--rate", type=float, default=20.0)
    p.add_argument("--steps", type=int, default=1000)
    args = p.parse_args()
    policy = ResidualPolicy.load(
        REPO_ROOT / "outputs/train" / args.run / "policies/step_0300000.npz"
    )
    paths = sorted((REPO_ROOT / "outputs/rollouts").glob(f"{args.run.split('_')[0]}_*.h5"))
    python = time_python(policy, paths, args.rate, args.steps)

    label = f"{args.rate:.0f}hz" if args.rate else "no_limit"
    measured = {("Python", "whole step"): python[:, 0], ("Python", "policy only"): python[:, 1]}
    with (RESULTS / f"latency_cpp_{label}.csv").open() as f:
        cpp = list(csv.DictReader(f))
    columns = {"whole step": "compute_us", "policy only": "inference_us"}
    columns["ROS round trip"] = "round_trip_us"
    for name, column in columns.items():
        measured["C++", name] = np.array([float(r[column]) for r in cpp])
    with (RESULTS / f"latency_{label}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["version", "part", "steps", "p50_us", "p95_us", "p99_us", "max_us"])
        for (version, part), us in measured.items():
            row = [round(float(v)) for v in (*np.percentile(us, [50, 95, 99]), us.max())]
            writer.writerow([version, part, len(us), *row])
            print(f"{version:>6} {part:<15} p50 {row[0]:>5}  p95 {row[1]:>5}  p99 {row[2]:>5} us")
    budget = yaml.safe_load((REPO_ROOT / "configs/residual.yaml").read_text())["wrapper"]
    assert budget["max_steps"] == 300 and budget["n_replan"] == 10  # the clocks above


if __name__ == "__main__":
    main()
