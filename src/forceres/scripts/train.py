"""Train one residual policy (M4, M5). Continues by itself from the latest checkpoint.

  forceres-train --task drawer --condition privileged --seed 0

Writes to outputs/train/<name>/: config.json, episodes.csv, progress_from_*.csv, policies/step_*.npz
and checkpoints/ (large, stays on the server, D-029).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import yaml
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import CSVOutputFormat, Logger

from forceres.envs.episode import EpisodeSpec, ProcessWorker
from forceres.envs.perturbations import TASKS, widen
from forceres.envs.vec_residual import VecResidualVLA
from forceres.policies.observation import CONDITIONS, sensed_size
from forceres.policies.residual import ResidualPolicy
from forceres.train.sac import (
    LiveNormalize,
    find_checkpoint,
    load_checkpoint,
    make_model,
    save_checkpoint,
)
from forceres.version import REPO_ROOT, code_version

TRAIN_SEED_START = 1_000_000  # D-022
SEEDS_PER_RUN = 100_000


def first_seed(run_seed: int) -> int:
    return TRAIN_SEED_START + run_seed * SEEDS_PER_RUN


class EpisodeLog:
    """episodes.csv. After a resume it drops episodes that finished after the checkpoint."""

    def __init__(self, path: Path, resumed_at: int) -> None:
        self.path = path
        if path.exists():
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if int(r["timesteps"]) <= resumed_at]
            path.unlink()
            for row in rows:
                self.write(row)

    def write(self, row: dict) -> None:
        new = not self.path.exists()
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(row)


class RunCallback(BaseCallback):
    """Logs episodes, saves small policy snapshots and the resume checkpoint."""

    def __init__(self, out: Path, env: VecResidualVLA, args, hours_before: float) -> None:
        super().__init__()
        self.out, self.residual_env, self.args = out, env, args
        self.hours_before, self.started = hours_before, time.time()

    def _init_callback(self) -> None:
        self.log = EpisodeLog(self.out / "episodes.csv", self.model.num_timesteps)
        self.last_checkpoint = self.last_policy = self.model.num_timesteps

    def hours(self) -> float:
        return self.hours_before + (time.time() - self.started) / 3600

    def checkpoint(self) -> None:
        state = {"episodes_prepared": self.residual_env.episodes_prepared, "hours": self.hours()}
        save_checkpoint(self.out / "checkpoints", self.model, state)
        self.last_checkpoint = self.model.num_timesteps

    def snapshot(self) -> None:
        path = self.out / "policies" / f"step_{self.model.num_timesteps:07d}.npz"
        ResidualPolicy.from_model(self.model).save(path)
        self.last_policy = self.model.num_timesteps

    def _on_step(self) -> bool:
        for robot, info in enumerate(self.locals["infos"]):
            if "summary" in info:
                follows_policy = int(robot >= self.model.base_robots)
                row = {"timesteps": self.num_timesteps, "follows_policy": follows_policy}
                self.log.write(row | info["summary"])
        return True

    def _on_rollout_start(self) -> None:
        # Between updates, so that the network, buffer and counters belong together.
        now = self.model.num_timesteps
        if now - self.last_policy >= self.args.policy_every:
            self.snapshot()
        if now - self.last_checkpoint >= self.args.checkpoint_every:
            self.checkpoint()

    def _on_training_end(self) -> None:
        self.snapshot()
        self.checkpoint()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--condition", required=True, choices=list(CONDITIONS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, help="overrides total_steps in the config")
    p.add_argument("--name", help="default: <task>_<condition>_s<seed>")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs/residual.yaml")
    p.add_argument("--set", nargs="*", default=[], help="config changes, e.g. sac.anchor=0.1")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--spares", type=int, default=4, help="workers that prepare next episodes")
    p.add_argument("--policy-every", type=int, default=25_000)
    p.add_argument("--checkpoint-every", type=int, default=25_000)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/train")
    args = p.parse_args()

    import torch

    from forceres.policies.vla import BaseVLA

    torch.set_num_threads(4)
    cfg = yaml.safe_load(args.config.read_text())
    for change in args.set:
        key, value = change.split("=")
        section, name = key.split(".")
        if name not in cfg[section]:
            raise SystemExit(f"no setting {section}.{name} in the config")
        cfg[section][name] = yaml.safe_load(value)
    total = args.steps or cfg["sac"]["total_steps"]
    out = args.out / (args.name or f"{args.task}_{args.condition}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    ranges = yaml.safe_load((REPO_ROOT / "configs/perturbations.yaml").read_text())["m1"]
    settings = {
        "task": args.task,
        "condition": args.condition,
        "seed": args.seed,
        "envs": args.envs,
        "config": cfg,
        "ranges": {k: list(v) for k, v in widen(ranges).items()},
    }
    config_file = out / "config.json"
    if config_file.exists():
        saved = json.loads(config_file.read_text())
        if any(saved[k] != v for k, v in settings.items()):
            raise SystemExit(f"{out} holds a run with other settings; choose another --name")
    else:
        meta = settings | {"code_version": code_version()}
        config_file.write_text(json.dumps(meta, indent=2) + "\n")

    share = cfg["wrapper"]["nominal_share"]
    spec = EpisodeSpec(args.task, args.condition, widen(ranges), nominal_share=share)
    workers = [ProcessWorker(spec) for _ in range(args.envs + args.spares)]
    venv = VecResidualVLA(
        workers,
        args.envs,
        BaseVLA(),
        sensed_size(args.condition),
        cfg,
        args.task,
        first_seed(args.seed),
    )
    hours = 0.0
    if checkpoint := find_checkpoint(out / "checkpoints"):
        model, state = load_checkpoint(checkpoint, venv)
        venv.episodes_prepared, hours = state["episodes_prepared"], state["hours"]
        print(f"resuming at {model.num_timesteps} steps", flush=True)
    else:
        env = LiveNormalize(venv, norm_obs=True, norm_reward=False)
        model = make_model(env, cfg["sac"], args.seed)
    remaining = total - model.num_timesteps
    if remaining <= 0:
        raise SystemExit("this run is already finished")
    progress = out / f"progress_from_{model.num_timesteps:07d}.csv"
    model.set_logger(Logger(str(out), [CSVOutputFormat(str(progress))]))
    callback = RunCallback(out, venv, args, hours)
    try:
        model.learn(remaining, callback=callback, log_interval=20, reset_num_timesteps=False)
    finally:
        venv.close()
    print(f"finished {model.num_timesteps} steps after {callback.hours():.2f} h")


if __name__ == "__main__":
    main()
