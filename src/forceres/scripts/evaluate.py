"""Evaluate residual policies, or the VLA alone, on dev seeds (M4, M5) or test seeds (M6).

  forceres-evaluate --name m4_zero --tasks drawer plate --zero
  forceres-evaluate --name m4_trial --tasks drawer --runs drawer_privileged_s0 --at 100000 200000
  forceres-evaluate --name m6_e4 --runs drawer_fused_s0 drawer_fused_s1 drawer_fused_s2 --test

Every policy meets the same 50 episodes: layout, physics, sensor noise and VLA noise come from the
episode's seed. With --test (M6 only, D-034), the last policy of training seed s meets test seeds
30000 + 50 s to 30049 + 50 s on the 50 official layouts, and the VLA alone meets all 150.
Writes results/<out>/<name>_{episodes,summary}.csv.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from forceres.envs.episode import N_LAYOUTS, TEST_SEED_START, EpisodeSpec, ProcessWorker
from forceres.envs.perturbations import TASKS, Perturbation
from forceres.envs.vec_residual import VecResidualVLA
from forceres.eval.stats import wilson
from forceres.policies.observation import sensed_size
from forceres.policies.residual import ResidualPolicy, run_folder
from forceres.scripts.baseline import DEV_SEED_START, write_csv
from forceres.version import REPO_ROOT, code_version


def first_test_seed(training_seed: int) -> int:
    """First of the 50 test seeds that a policy trained with this seed is tested on."""
    if training_seed not in (0, 1, 2):
        raise ValueError(f"no test seeds for training seed {training_seed}")
    return TEST_SEED_START + N_LAYOUTS * training_seed


def run_episodes(env: VecResidualVLA, policy) -> list[dict]:
    """Run until every episode is over. Returns their summaries, ordered by seed."""
    obs, rows = env.reset(), []
    while env.live.any() or env.preparing:
        actions = np.zeros((env.num_envs, 6), np.float32) if policy is None else policy(obs)
        obs, _, _, infos = env.step(actions)
        rows += [info["summary"] for info in infos if "summary" in info]
    return sorted(rows, key=lambda r: r["seed"])


def check_physics(rows: list[dict], nominal: bool) -> None:
    """Refuse to label normal episodes as perturbed, or the other way round."""
    normal = Perturbation().as_dict()
    changed = [any(r[name] != value for name, value in normal.items()) for r in rows]
    if any(changed) if nominal else not all(changed):
        raise RuntimeError(f"expected nominal={nominal}, but {sum(changed)} episodes are perturbed")


def summarise(label: dict, rows: list[dict]) -> dict:
    wins = sum(r["success"] for r in rows)
    lo, hi = wilson(wins, len(rows))
    steps = [r["steps"] for r in rows if r["success"]]
    return label | {
        "episodes": len(rows),
        "successes": wins,
        "success_rate": round(wins / len(rows), 3),
        "ci_low": round(lo, 3),
        "ci_high": round(hi, 3),
        "mean_steps_success": round(float(np.mean(steps)), 1) if steps else "",
        "peak_step_force_median_n": round(float(np.median([r["peak_step_force_n"] for r in rows]))),
        "mean_force_n": round(float(np.mean([r["mean_force_n"] for r in rows])), 1),
        "mean_correction": round(float(np.mean([r["mean_correction"] for r in rows])), 4),
        "tracking_rmse_mm": round(float(np.mean([r["tracking_rmse_mm"] for r in rows])), 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--zero", action="store_true", help="VLA alone through the same wrapper")
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), help="with --zero")
    p.add_argument("--runs", nargs="*", default=[], help="folder names in outputs/train or trained")
    p.add_argument("--at", nargs="+", type=int, help="snapshots nearest to these steps")
    p.add_argument("--nominal", action="store_true", help="original physics")
    p.add_argument("--noise", type=float, default=1.0, help="sensor noise multiplier k")
    p.add_argument("--match-noise", action="store_true", help="tell the fusion layer k (D-036)")
    p.add_argument("--cap-std", action="store_true", help="limit the reported uncertainty (D-036)")
    p.add_argument("--episodes", type=int, help="default: 50")
    p.add_argument("--first-seed", type=int, help=f"default: {DEV_SEED_START}; 20000: check seeds")
    p.add_argument("--test", action="store_true", help="M6 only: test seeds, official layouts")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--spares", type=int, default=2)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results/m4")
    args = p.parse_args()
    if args.test and (args.at or args.episodes or args.first_seed is not None):
        p.error("--test fixes the snapshot, the seeds and the number of episodes")
    if args.test and (args.match_noise or args.cap_std):
        p.error("the D-036 options are a follow-up on dev seeds, not part of the final test")
    episodes = args.episodes or 50
    dev_seed = DEV_SEED_START if args.first_seed is None else args.first_seed

    import torch

    from forceres.policies.vla import BaseVLA

    torch.set_num_threads(4)
    cfg = yaml.safe_load((REPO_ROOT / "configs/residual.yaml").read_text())
    ranges = yaml.safe_load((REPO_ROOT / "configs/perturbations.yaml").read_text())["m1"]
    jobs = []  # (label, task, condition, policy, wrapper config, first episode seed)
    if args.zero:
        for task in args.tasks:
            for first in [first_test_seed(s) for s in range(3)] if args.test else [dev_seed]:
                label = {"policy": "vla", "trained_steps": 0}
                jobs.append((label, task, "fused", None, cfg, first))
    for run in args.runs:
        folder = run_folder(run)
        saved = json.loads((folder / "config.json").read_text())
        files = sorted((folder / "policies").glob("step_*.npz"))
        steps = [int(f.stem.split("_")[1]) for f in files]
        if args.test and steps[-1] != saved["config"]["sac"]["total_steps"]:
            raise SystemExit(f"{run} is not finished")
        first = first_test_seed(saved["seed"]) if args.test else dev_seed
        wanted = steps[-1:] if args.test else args.at or steps
        for i in sorted({int(np.argmin(np.abs(np.array(steps) - at))) for at in wanted}):
            label = {"policy": run, "trained_steps": steps[i]}
            policy = ResidualPolicy.load(files[i])
            jobs.append((label, saved["task"], saved["condition"], policy, saved["config"], first))

    vla, start = BaseVLA(), time.time()
    all_rows, summary, pools = [], [], {}
    try:
        for label, task, condition, policy, wrapper, first in jobs:
            if (task, condition) not in pools:
                for workers in pools.values():
                    for w in workers:
                        w.close()
                physics = None if args.nominal else ranges
                spec = EpisodeSpec(
                    task,
                    condition,
                    physics,
                    noise_scale=args.noise,
                    official_layouts=args.test,
                    match_noise=args.match_noise,
                    cap_object_std=args.cap_std,
                )
                pools = {
                    (task, condition): [ProcessWorker(spec) for _ in range(args.envs + args.spares)]
                }
            env = VecResidualVLA(
                pools[task, condition],
                args.envs,
                vla,
                sensed_size(condition),
                wrapper,
                task,
                first,
                max_episodes=episodes,
            )
            rows = run_episodes(env, policy)
            check_physics(rows, args.nominal)
            label = {"task": task, **label, "physics": "nominal" if args.nominal else "perturbed"}
            if args.test:
                label["first_seed"] = first
            all_rows += [label | r for r in rows]
            summary.append(summarise(label, rows))
            s = summary[-1]
            print(
                f"{task:6} {label['policy']:24} {label['trained_steps']:>7} steps: "
                f"{s['successes']}/{s['episodes']} (CI {s['ci_low']:.2f}-{s['ci_high']:.2f}), "
                f"correction {s['mean_correction']:.3f}, {time.time() - start:.0f}s",
                flush=True,
            )
    finally:
        for workers in pools.values():
            for w in workers:
                w.close()
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.name}_episodes.csv", all_rows)
    write_csv(args.out / f"{args.name}_summary.csv", summary)
    meta = {
        "code_version": code_version(),
        "command": vars(args) | {"out": args.out.name},
        "ranges": None if args.nominal else ranges,
        "wall_clock_s": round(time.time() - start),
    }
    (args.out / f"{args.name}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
