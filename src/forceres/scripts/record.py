"""Record VLA rollouts with ground truth and sensor readings, one HDF5 file per episode (M3).

The logs are used to tune and score the fusion layer offline, and later for the C++ parity tests.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from forceres.envs.perturbations import sample
from forceres.version import REPO_ROOT, code_version

REPLAN = 10  # D-023


def write_episode(path: Path, truth: dict, sensors: dict, camera, attrs: dict) -> None:
    import h5py

    with h5py.File(path, "w") as f:
        for group, data in (("truth", truth), ("sensors", sensors), ("camera", asdict(camera))):
            g = f.create_group(group)
            for name, values in data.items():
                g.create_dataset(name, data=np.asarray(values))
        f.attrs.update(attrs)


def worker(jobs, done, ranges, out: Path) -> None:
    import torch

    from forceres.envs.libero_env import PerturbedLiberoEnv
    from forceres.envs.signals import CleanSignalReader
    from forceres.policies.vla import BaseVLA
    from forceres.sensors.models import SensorSuite

    torch.set_num_threads(2)
    vla, envs = BaseVLA(), {}
    while (job := jobs.get()) is not None:
        task, seed = job
        if task not in envs:
            envs[task] = PerturbedLiberoEnv(task)
        env, p = envs[task], sample(task, ranges, seed)
        obs, _ = env.reset(seed=seed, perturbation=p)
        torch.manual_seed(seed)
        reader = CleanSignalReader(env)
        camera, clean = reader.camera(), reader.read()
        suite = SensorSuite(camera)
        frame = suite.reset(seed, clean)

        truth, sensors = defaultdict(list), defaultdict(list)
        t, over, info = 0, False, {"contact_force_last": 0.0, "contact_force_mean": 0.0}
        while True:
            for name, value in asdict(clean).items():
                truth[name].append(value)
            truth["contact_force_last"].append(info["contact_force_last"])
            truth["contact_force_mean"].append(info["contact_force_mean"])
            for name, value in asdict(frame).items():
                sensors[name].append(np.full(3, np.nan) if value is None else value)
            if over:
                break
            if t % REPLAN == 0:
                chunk = vla.plan([obs], [env.task_description], REPLAN)[0]
            truth["action"].append(chunk[t % REPLAN])
            obs, _, terminated, truncated, info = env.step(chunk[t % REPLAN])
            clean = reader.read()
            frame = suite.step(clean)
            t, over = t + 1, terminated or truncated
        attrs = {"task": task, "seed": seed, "success": bool(info["is_success"]), "steps": t}
        attrs |= {"code_version": code_version()} | p.as_dict()
        write_episode(out / f"{task}_{seed}.h5", truth, sensors, camera, attrs)
        done.put((task, seed, bool(info["is_success"]), t))
    for env in envs.values():
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", default=["drawer", "plate"])
    p.add_argument("--ranges", default="m1")
    p.add_argument("--first-seed", type=int, default=10_000)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/rollouts")
    args = p.parse_args()

    ranges = yaml.safe_load((REPO_ROOT / "configs/perturbations.yaml").read_text())[args.ranges]
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = range(args.first_seed, args.first_seed + args.episodes)
    todo = [(task, seed) for task in args.tasks for seed in seeds]
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    ctx = mp.get_context("spawn")
    jobs, done = ctx.Queue(), ctx.Queue()
    n = min(args.workers, len(todo))
    for job in [*todo, *[None] * n]:
        jobs.put(job)
    start = time.time()
    procs = [
        ctx.Process(target=worker, args=(jobs, done, ranges, args.out), daemon=True)
        for _ in range(n)
    ]
    for proc in procs:
        proc.start()
    results = []
    while len(results) < len(todo):
        try:
            results.append(done.get(timeout=30))
        except Exception:
            if any(proc.exitcode not in (None, 0) for proc in procs):
                raise RuntimeError("a worker crashed") from None
    for task in args.tasks:
        wins = [r[2] for r in results if r[0] == task]
        print(f"{task}: {sum(wins)}/{len(wins)} successes")
    print(f"{len(results)} episodes in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
