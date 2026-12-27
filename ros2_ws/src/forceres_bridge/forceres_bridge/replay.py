"""Replay recorded episodes through the C++ node. Checks its answers and measures the latency.

ros2 run forceres_bridge replay --logs outputs/deploy/drawer --out results/m7/latency_node.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import rclpy

from forceres.fusion.reference import read_reference
from forceres.sensors.models import SensorFrame
from forceres_bridge.lockstep import Lockstep, start_controller

REPO = Path("/repo")


def frame_at(log: dict, i: int) -> SensorFrame:
    return SensorFrame(
        step=int(log["step"][i, 0]),
        wrench=log["wrench"][i],
        wrench_stamp=int(log["wrench_stamp"][i, 0]),
        wrench_fresh=bool(log["wrench_fresh"][i, 0]),
        joints=log["joints"][i],
        joint_velocities=log["joint_velocities"][i],
        gripper=log["gripper"][i],
        camera=log["camera"][i] if log["camera_valid"][i, 0] else None,
        camera_stamp=int(log["camera_stamp"][i, 0]),
    )


def replay(node: Lockstep, log: dict, rate_hz: float = 0.0, max_steps: int | None = None):
    """Returns the largest differences from the Python results, and one timing row per step."""
    worst, rows, due = {"correction": 0.0, "position": 0.0, "wrench": 0.0}, [], time.monotonic()
    for i in range(len(log["step"]) if max_steps is None else min(max_steps, len(log["step"]))):
        if rate_hz:
            due += 1.0 / rate_hz
            time.sleep(max(0.0, due - time.monotonic()))
        correction = node.step(frame_at(log, i), log["vla_action"][i], i % 10)
        pairs = {
            "correction": (correction, log["out_correction"][i]),
            "position": (node.state.position, log["out_position"][i]),
            "wrench": (node.state.wrench, log["out_wrench"][i]),
        }
        for name, (a, b) in pairs.items():
            worst[name] = max(worst[name], float(np.abs(np.asarray(a) - b).max()))
        assert node.state.contact == bool(log["out_contact"][i, 0]), f"contact differs, step {i}"
        assert node.state.tracker_resets == log["out_resets"][i, 0], f"resets differ, step {i}"
        timing = node.residual.compute_us, node.residual.inference_us, node.round_trip_us
        rows.append([i, *(round(t, 2) for t in timing)])
    return worst, rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", default="drawer")
    p.add_argument("--logs", type=Path, default=REPO / "outputs/deploy/drawer")
    p.add_argument("--rate", type=float, default=0.0, help="control steps per second, 0: no limit")
    p.add_argument("--steps", type=int, help="stop after this many steps")
    p.add_argument("--out", type=Path, help="CSV with one timing row per step")
    args = p.parse_args()
    folder = args.logs if args.logs.is_absolute() else REPO / args.logs

    rclpy.init()
    controller = start_controller(args.task, folder, REPO / "configs")
    try:
        node, rows, left = Lockstep(), [], args.steps
        node.wait_for_controller()
        for path in sorted(folder.glob(f"{args.task}_*.bin")):
            if left is not None and left <= 0:
                break
            worst, timing = replay(node, read_reference(path), args.rate, left)
            left = None if left is None else left - len(timing)
            rows += [[path.stem, *r] for r in timing]
            values = ", ".join(f"{k} {v:.1e}" for k, v in worst.items())
            print(f"{path.stem}: {len(timing)} steps, largest differences: {values}")
    finally:
        controller.terminate()
        controller.wait(timeout=10)
    times = np.array([r[2:] for r in rows])
    for name, column in zip(("compute", "inference", "round trip"), times.T, strict=True):
        p50, p95, p99 = np.percentile(column, [50, 95, 99])
        print(f"{name:>10}: p50 {p50:.0f}, p95 {p95:.0f}, p99 {p99:.0f}, max {column.max():.0f} us")
    if args.out:
        out = args.out if args.out.is_absolute() else REPO / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["log", "step", "compute_us", "inference_us", "round_trip_us"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
