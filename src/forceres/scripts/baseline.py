"""E1: evaluate the frozen VLA alone, nominal or perturbed, on dev seeds (M1).

Examples:
  forceres-baseline --name nominal --conditions nominal --episodes 50 --replan 5 10
  forceres-baseline --name sweep --conditions fix:drawer_friction_n=20 --tasks drawer --episodes 10

Conditions: "nominal", the name of a range set in configs/perturbations.yaml, or
"fix:param=value[,param=value]" for one fixed physics change.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from forceres.envs.perturbations import TASKS, Perturbation, sample
from forceres.eval.stats import wilson
from forceres.version import REPO_ROOT, code_version

DEV_SEED_START = 10_000  # D-022
UNSTABLE_N = 5_000.0  # more than any real contact here: a sign that the simulation blew up


def perturbation_for(condition: str, task: str, seed: int, ranges: dict) -> Perturbation:
    if condition == "nominal":
        return Perturbation()
    if condition.startswith("fix:"):
        pairs = (kv.split("=") for kv in condition[4:].split(","))
        values = {k: float(v) for k, v in pairs}
        if values.get("knob_offset_m"):  # fixed distance, varied direction
            rng = np.random.default_rng([seed, 1])
            values["knob_angle_rad"] = float(rng.uniform(0, 2 * np.pi))
        return Perturbation(**values)
    return sample(task, ranges[condition], seed)


def worker(jobs, results, ranges, video_dir, action_gain) -> None:
    import torch

    from forceres.envs.libero_env import PerturbedLiberoEnv
    from forceres.policies.vla import BaseVLA

    torch.set_num_threads(2)
    vla, envs = BaseVLA(), {}
    while (job := jobs.get()) is not None:
        task, condition, replan, seed = job
        env = envs.setdefault(task, None) or PerturbedLiberoEnv(task)
        envs[task] = env
        p = perturbation_for(condition, task, seed, ranges)
        obs, _ = env.reset(seed=seed, perturbation=p)
        torch.manual_seed(seed)  # SmolVLA samples its actions from noise

        peak, mean, plan_s, step_s, frames, t = 0.0, [], [], [], [], 0
        terminated = truncated = False
        while not (terminated or truncated):
            if t % replan == 0:
                chunk = vla.plan([obs], [env.task_description], replan)[0]
                plan_s.append(vla.last_plan_s)
            if video_dir:
                frames.append(obs["pixels"]["image"][::-1, ::-1].copy())
            action = chunk[t % replan].copy()
            action[:6] = np.clip(action_gain * action[:6], -1.0, 1.0)
            start = time.perf_counter()
            obs, _, terminated, truncated, info = env.step(action)
            step_s.append(time.perf_counter() - start)
            peak = max(peak, info["contact_force_max"])
            mean.append(info["contact_force_mean"])
            t += 1
        if video_dir:
            import imageio.v2 as imageio

            label = condition.replace("fix:", "").replace("=", "")
            outcome = "success" if info["is_success"] else "fail"
            imageio.mimsave(video_dir / f"{task}_{label}_{seed}_{outcome}.mp4", frames, fps=20)
        results.put(
            {
                "task": task,
                "condition": condition,
                "replan": replan,
                "seed": seed,
                "success": int(info["is_success"]),
                "steps": t,
                "peak_force_n": round(peak, 3),
                "peak_step_force_n": round(float(max(mean)), 3),
                "mean_force_n": round(float(np.mean(mean)), 3),
                "plan_ms": round(1e3 * float(np.median(plan_s)), 2),
                "step_ms": round(1e3 * float(np.median(step_s)), 2),
                **p.as_dict(),
            }
        )
    for env in envs.values():
        env.close()


def summarise(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["condition"], r["replan"])].append(r)
    out = []
    for (task, condition, replan), rs in groups.items():
        wins = sum(r["success"] for r in rs)
        lo, hi = wilson(wins, len(rs))
        peaks = [r["peak_force_n"] for r in rs if r["success"]]
        step_peaks = [r["peak_step_force_n"] for r in rs if r["success"]]
        out.append(
            {
                "task": task,
                "condition": condition,
                "replan": replan,
                "episodes": len(rs),
                "successes": wins,
                "success_rate": round(wins / len(rs), 3),
                "ci_low": round(lo, 3),
                "ci_high": round(hi, 3),
                "mean_steps_success": round(
                    float(np.mean([r["steps"] for r in rs if r["success"]])), 1
                )
                if wins
                else "",
                "peak_force_p95_success_n": round(float(np.percentile(peaks, 95)), 1)
                if peaks
                else "",
                # Highest force averaged over one control step (50 ms): ignores solver spikes.
                "peak_step_force_p95_success_n": round(float(np.percentile(step_peaks, 95)), 1)
                if step_peaks
                else "",
                "unstable_episodes": sum(r["peak_force_n"] > UNSTABLE_N for r in rs),
            }
        )
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True, help="results/m1/<name>_{episodes,summary}.csv")
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--replan", nargs="+", type=int, default=[10])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--videos", action="store_true")
    p.add_argument("--action-gain", type=float, default=1.0, help="diagnostic: scale arm motion")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results/m1")
    args = p.parse_args()

    ranges = yaml.safe_load((REPO_ROOT / "configs/perturbations.yaml").read_text())
    seeds = range(DEV_SEED_START, DEV_SEED_START + args.episodes)
    todo = list(itertools.product(args.tasks, args.conditions, args.replan, seeds))
    for task, condition, _, seed in todo:
        perturbation_for(condition, task, seed, ranges)  # fail on a bad condition before starting
    video_dir = None
    if args.videos:
        video_dir = REPO_ROOT / "outputs" / f"baseline_{args.name}"
        video_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    ctx = mp.get_context("spawn")
    jobs, results = ctx.Queue(), ctx.Queue()
    n_workers = min(args.workers, len(todo))
    for job in [*todo, *[None] * n_workers]:
        jobs.put(job)
    start = time.time()
    procs = [
        ctx.Process(
            target=worker, args=(jobs, results, ranges, video_dir, args.action_gain), daemon=True
        )
        for _ in range(n_workers)
    ]
    for proc in procs:
        proc.start()
    rows = []
    while len(rows) < len(todo):
        try:
            rows.append(results.get(timeout=30))
        except Exception:
            if any(proc.exitcode not in (None, 0) for proc in procs):
                raise RuntimeError("a worker crashed; no results written") from None
            continue
        if len(rows) % 25 == 0:
            print(f"{len(rows)}/{len(todo)} episodes, {time.time() - start:.0f}s", flush=True)
    for proc in procs:
        proc.join()

    order = {job: i for i, job in enumerate(todo)}
    rows.sort(key=lambda r: order[(r["task"], r["condition"], r["replan"], r["seed"])])
    summary = summarise(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.name}_episodes.csv", rows)
    write_csv(args.out / f"{args.name}_summary.csv", summary)
    meta = {
        "code_version": code_version(),
        "command": vars(args) | {"out": str(args.out.name)},
        "ranges": {c: ranges[c] for c in args.conditions if c in ranges},
        "wall_clock_s": round(time.time() - start),
        "workers": n_workers,
    }
    (args.out / f"{args.name}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for s in summary:
        print(
            f"{s['task']:7} {s['condition']:32} N={s['replan']:<3} {s['successes']}/{s['episodes']}"
            f"  CI {s['ci_low']:.2f}-{s['ci_high']:.2f}  p95 peak {s['peak_force_p95_success_n']} N"
            f" (50 ms: {s['peak_step_force_p95_success_n']} N)  unstable {s['unstable_episodes']}"
        )
    print(f"{len(rows)} episodes in {time.time() - start:.0f}s with {n_workers} workers")


if __name__ == "__main__":
    main()
