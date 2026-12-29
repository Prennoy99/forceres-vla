"""Closed-loop check of the C++ controller in the simulator (M7, D-011, D-040).

Needs the bridge in the ROS 2 container at the same time, which waits for this script:

  scripts/ros.sh run "ros2 run forceres_bridge sim_bridge --folder outputs/deploy/drawer" &
  forceres-closed-loop --run drawer_fused_s0 --python results/m5/drawer_e4_s01_new_episodes.csv

With --without-bridge X, the Python policy moves the robot instead, with random errors of up to X
added to its corrections. X = 0 must repeat forceres-evaluate with one robot exactly; X = 1e-6 shows
what differences as small as those of the C++ node do to the outcome.

Every episode is the one that forceres-evaluate gives the same seed. Writes
<out>/<task>_{episodes.csv,summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from forceres.deploy.controller import RemoteController
from forceres.deploy.link import listen
from forceres.envs.episode import TEST_SEED_START, EpisodeSpec, LocalWorker, SimulatedEpisode
from forceres.envs.vec_residual import VecResidualVLA
from forceres.eval.stats import wilson
from forceres.policies.observation import sensed_size
from forceres.policies.residual import ResidualPolicy, run_folder
from forceres.scripts.baseline import write_csv
from forceres.scripts.evaluate import check_physics, run_episodes
from forceres.version import REPO_ROOT, code_version

MAX_CORRECTION_ERROR = 1e-4  # D-010


def python_outcomes(path: Path, run: str, step: int) -> dict[int, int]:
    with path.open() as f:
        rows = [
            r for r in csv.DictReader(f) if r["policy"] == run and int(r["trained_steps"]) == step
        ]
    return {int(r["seed"]): int(r["success"]) for r in rows}


def judge(rows: list[dict], python: dict[int, int]) -> dict:
    """The pass rule of D-040. `python` holds the outcomes of the same episodes in Python."""
    if {r["seed"] for r in rows} != set(python):
        raise ValueError("the Python run has other episodes")
    n, wins, expected = len(rows), sum(r["success"] for r in rows), sum(python.values())
    low, high = wilson(expected, n)
    error = max(r["correction_error"] for r in rows)
    return {
        "episodes": n,
        "successes": wins,
        "python_successes": expected,
        "python_ci": [round(low, 3), round(high, 3)],
        "same_outcome": sum(r["success"] == python[r["seed"]] for r in rows),
        "steps_checked": sum(r["steps_checked"] for r in rows),
        "largest_correction_error": error,
        "largest_position_error_m": max(r["position_error_m"] for r in rows),
        "contact_mismatches": sum(r["contact_mismatches"] for r in rows),
        "success_within_ci": bool(low <= wins / n <= high),
        "corrections_match": bool(error <= MAX_CORRECTION_ERROR),
        "passed": bool(low <= wins / n <= high and error <= MAX_CORRECTION_ERROR),
    }


def with_errors(policy, size: float):
    """The Python policy with uniform random errors of up to `size` in every correction."""
    rng = np.random.default_rng(0)

    def act(obs: np.ndarray) -> np.ndarray:
        correction = policy(obs)
        return (correction + rng.uniform(-size, size, correction.shape)).astype(np.float32)

    return act


def check_camera(episode, path: Path) -> None:
    """The C++ node reads the camera from a file; it has to be the simulator's."""
    saved = yaml.safe_load(path.read_text())
    for name, value in vars(episode.camera).items():
        np.testing.assert_allclose(value, saved[name], atol=1e-9, err_msg=f"camera {name}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", default="drawer_fused_s0")
    p.add_argument("--folder", type=Path, help="default: outputs/deploy/<task>")
    p.add_argument("--python", type=Path, help="episode CSV of forceres-evaluate, for the verdict")
    p.add_argument("--without-bridge", type=float, metavar="X", help="see above")
    p.add_argument("--name", help="of the output files, default: the task")
    p.add_argument("--first-seed", type=int, default=20_000)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--socket", type=Path, default=REPO_ROOT / "outputs/bridge.sock")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results/m7/closed_loop")
    args = p.parse_args()
    if args.first_seed + args.episodes > TEST_SEED_START:
        p.error("not on test episodes (D-040)")

    train = run_folder(args.run)
    saved = json.loads((train / "config.json").read_text())
    task, cfg = saved["task"], saved["config"]
    step = cfg["sac"]["total_steps"]
    policy = ResidualPolicy.load(train / f"policies/step_{step:07d}.npz")
    ranges = yaml.safe_load((REPO_ROOT / "configs/perturbations.yaml").read_text())["m1"]
    python = None
    if args.python:
        everything = python_outcomes(args.python, args.run, step)
        seeds = range(args.first_seed, args.first_seed + args.episodes)
        python = {s: everything[s] for s in seeds}

    from forceres.policies.vla import BaseVLA

    vla, start = BaseVLA(), time.time()
    worker = LocalWorker(lambda: SimulatedEpisode(EpisodeSpec(task, saved["condition"], ranges)))
    env = VecResidualVLA(
        [worker],
        1,
        vla,
        sensed_size(saved["condition"]),
        cfg,
        task,
        args.first_seed,
        max_episodes=args.episodes,
    )
    link = None
    if args.without_bridge is None:
        args.socket.parent.mkdir(parents=True, exist_ok=True)
        print("ready, waiting for the bridge", flush=True)
        link = listen(args.socket)
        controller = RemoteController(link, env, worker.episode, policy)
    else:
        controller = with_errors(policy, args.without_bridge)
    camera_file = (args.folder or REPO_ROOT / "outputs/deploy" / task) / f"{task}_camera.yaml"

    def act(obs):
        if env.slots[0] is not None and env.slots[0].t == 0:
            check_camera(worker.episode, camera_file)
            print(f"seed {env.slots[0].seed}, {time.time() - start:.0f}s", flush=True)
        return controller(obs)

    try:
        rows = run_episodes(env, act)
    finally:
        if link:
            link.close()
        env.close()
    check_physics(rows, nominal=False)
    label = {"task": task, "policy": args.run, "trained_steps": step}
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.name or task
    if not link:
        write_csv(args.out / f"{name}_episodes.csv", [label | r for r in rows])
        return
    rows = [label | r | controller.checks[r["seed"]] for r in rows]
    if any(r["steps_checked"] != r["steps"] for r in rows):
        raise RuntimeError("some steps were not compared")
    write_csv(args.out / f"{name}_episodes.csv", rows)
    summary = {"code_version": code_version(), "wall_clock_s": round(time.time() - start)}
    summary |= judge(rows, python) if python else {"passed": None}
    (args.out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
