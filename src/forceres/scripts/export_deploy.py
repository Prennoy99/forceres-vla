"""Export what the C++ node needs: policy, camera, settings and reference logs.

  forceres-export-deploy --run drawer_fused_s0 --out outputs/deploy/drawer
  forceres-export-deploy --fixtures     # small set for the C++ tests, kept in the repository

Uses recorded dev episodes (forceres-record). The "noisy" log replays one episode through the
sensor models at four times the noise, with a seed whose first force reading is lost, so that
dropouts, rejected images and tracker resets are covered too.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from forceres.fusion.reference import reference_rows, write_reference
from forceres.fusion.score import frames, load_episode
from forceres.policies.onnx_export import save_onnx
from forceres.policies.residual import ResidualPolicy
from forceres.sensors.models import CleanSignals, SensorSuite
from forceres.version import REPO_ROOT

FIXTURES = REPO_ROOT / "ros2_ws/src/forceres_controller/test/data"


def noisy_frames(episode: dict, k: float = 4.0) -> list:
    truth = episode["truth"]
    names = ("wrench", "joints", "gripper", "grip", "target")
    clean = [CleanSignals(*(truth[n][t] for n in names)) for t in range(len(truth["target"]))]
    for seed in range(1000):
        suite = SensorSuite(episode["camera"], k)
        out = [suite.reset(seed, clean[0])]
        if not out[0].wrench_fresh:
            return out + [suite.step(c) for c in clean[1:]]
    raise RuntimeError("no seed loses the first force reading")


def write_camera(path: Path, camera) -> None:
    values = {k: np.asarray(v).tolist() for k, v in asdict(camera).items()}
    path.write_text(yaml.safe_dump(values, sort_keys=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", default="drawer_fused_s0")
    p.add_argument("--at", type=int, default=300_000)
    p.add_argument("--rollouts", type=Path, default=REPO_ROOT / "outputs/rollouts")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10_000, 10_030)))
    p.add_argument("--out", type=Path)
    p.add_argument("--fixtures", action="store_true")
    args = p.parse_args()

    task = args.run.split("_")[0]
    out = FIXTURES if args.fixtures else args.out or REPO_ROOT / "outputs/deploy" / task
    episodes = [(task, s) for s in (args.seeds[:2] if args.fixtures else args.seeds)]
    if args.fixtures:
        episodes.append(("plate", args.seeds[1]))  # the tracker's other settings
    wrapper = yaml.safe_load((REPO_ROOT / "configs/residual.yaml").read_text())["wrapper"]
    timing = wrapper["n_replan"], wrapper["max_steps"]

    out.mkdir(parents=True, exist_ok=True)
    policy = ResidualPolicy.load(
        REPO_ROOT / "outputs/train" / args.run / f"policies/step_{args.at:07d}.npz"
    )
    save_onnx(policy, out / "policy.onnx")
    for name in ("fusion.yaml", "ft_calibration.yaml"):
        if not args.fixtures:  # the tests read the originals, so they notice a changed setting
            shutil.copy(REPO_ROOT / "configs" / name, out / name)
    for i, (name, seed) in enumerate(episodes):
        e = load_episode(args.rollouts / f"{name}_{seed}.h5")
        write_camera(out / f"{name}_camera.yaml", e["camera"])
        logs = {f"{name}_{seed}": frames(e)}
        if i == 0:
            logs[f"{name}_{seed}_noisy"] = noisy_frames(e)
        for label, log in logs.items():
            rows = reference_rows(name, e["camera"], log, e["truth"]["action"], policy, *timing)
            write_reference(out / f"{label}.bin", rows)
            resets = int(rows[-1]["out_resets"][0])
            print(f"{label}: {len(rows)} steps, {resets} tracker resets")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
