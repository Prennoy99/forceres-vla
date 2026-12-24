"""M3 acceptance: score the fusion layer on recorded episodes and draw one of each task."""

from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from forceres.fusion.layer import load_config
from forceres.fusion.score import load_episode, replay, summarise
from forceres.version import REPO_ROOT
from forceres.viz.fusion import plot_fusion_episode

MAIN_AXIS = {"drawer": 1, "plate": 0}  # direction in which the object travels furthest


def variant(name: str) -> dict:
    cfg = copy.deepcopy(load_config())
    if name == "camera only":
        for task in cfg["tasks"].values():
            task.pop("contact_update")
    return cfg


def score(job: tuple) -> dict:
    task, name, paths = job
    results = [replay(load_episode(p), variant(name)) for p in paths]
    return {"task": task, "variant": name} | {
        k: round(v, 3) if isinstance(v, float) else v for k, v in summarise(results).items()
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", default=["drawer", "plate"])
    p.add_argument("--first-seed", type=int, default=10_010)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--rollouts", type=Path, default=REPO_ROOT / "outputs/rollouts")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results/m3")
    args = p.parse_args()

    seeds = range(args.first_seed, args.first_seed + args.episodes)
    paths = {t: [args.rollouts / f"{t}_{s}.h5" for s in seeds] for t in args.tasks}
    jobs = [(t, name, paths[t]) for t in args.tasks for name in ("fusion", "camera only")]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(score, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "fusion_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            f"{r['task']:6} {r['variant']:11} RMSE {r['rmse_mm']:5.1f},"
            f" median {r['median_mm']:.1f} mm"
            f" (in contact {r['rmse_in_contact_mm']:5.1f}) | raw camera {r['raw_camera_mm']:.1f},"
            f" held {r['raw_camera_held_mm']:.1f} | NIS mean {r['nis_mean']:.2f},"
            f" in 95% band {100 * r['nis_inside_95']:.1f}%, resets {r['resets']} |"
            f" contact P {r['contact_precision']:.3f} R {r['contact_recall']:.3f}"
        )
    for task in args.tasks:
        episode = load_episode(paths[task][1])
        a = episode["attrs"]
        outcome = "success" if a["success"] else "failure"
        plot_fusion_episode(
            episode,
            replay(episode),
            MAIN_AXIS[task],
            REPO_ROOT / f"results/figures/fusion_{task}_{a['seed']}.png",
            f"Fusion layer, {task} task, seed {a['seed']} ({outcome})",
        )


if __name__ == "__main__":
    main()
