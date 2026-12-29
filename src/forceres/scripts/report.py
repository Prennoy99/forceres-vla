"""Final results from the test episodes: tables, verdicts and figures (M6).

  forceres-report                  both tasks, and the summary of both
  forceres-report --task drawer    one task only

Reads results/m6/<task>_*_episodes.csv, which `forceres-evaluate --test` writes. Writes
<task>_results.csv and <task>_verdicts.json next to them, and the figures to results/figures/.
With both tasks it also writes results.csv and verdicts.json, which hold everything.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from forceres.envs.episode import N_LAYOUTS, TEST_SEED_START
from forceres.eval.verdicts import compare, pooled, widens
from forceres.scripts.baseline import write_csv
from forceres.version import REPO_ROOT

NAMES = {
    "e1": "VLA alone (E1)",
    "e3": "Raw sensors (E3)",
    "e6": "Fusion, no force (E6)",
    "e4": "Fusion (E4)",
    "e2": "Simulator truth (E2)",
}
TASKS = ("drawer", "plate")
NOISE = (0.5, 1.0, 2.0, 4.0)
SEEN_LAYOUTS = 10  # used once when the checkpoint was chosen (D-021)


def load(folder: Path, name: str) -> list[list[dict]]:
    """Episodes of one evaluation, as one list per training seed. Refuses incomplete data."""
    with (folder / f"{name}_episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    seeds = [int(r["seed"]) for r in rows]
    if sorted(seeds) != list(range(TEST_SEED_START, TEST_SEED_START + 3 * N_LAYOUTS)):
        raise SystemExit(f"{name}: not the 150 test episodes, each once")
    blocks: list[list[dict]] = [[], [], []]
    for r in rows:
        blocks[(int(r["seed"]) - TEST_SEED_START) // N_LAYOUTS].append(r)
    return blocks


def count(blocks: list[list[dict]], keep) -> list[tuple[int, int]]:
    return [(sum(keep(r) for r in b), len(b)) for b in blocks]


def without_seen(blocks: list[list[dict]]) -> list[list[dict]]:
    return [
        [r for r in b if (int(r["seed"]) - TEST_SEED_START) % N_LAYOUTS >= SEEN_LAYOUTS]
        for b in blocks
    ]


def judge(perturbed: dict, noisy: dict, success, over) -> dict[str, str]:
    """Every verdict for one task. H3 also needs the other tasks (brief)."""
    s = {c: count(b, success) for c, b in perturbed.items()}
    f = {c: count(b, over) for c, b in perturbed.items()}
    n4 = {c: count(noisy[c, 4.0], success) for c in ("e3", "e4")}
    return {
        "H1: E4 solves more than the VLA alone": compare(s["e4"], s["e1"]),
        "H2: E4 solves more than E3": compare(s["e4"], s["e3"]),
        "H2: the lead grows with noise": widens(s["e4"], s["e3"], n4["e4"], n4["e3"]),
        "H3: E4 solves more than E6 (this task)": compare(s["e4"], s["e6"]),
        "H4: E4 exceeds the force threshold less often": compare(f["e1"], f["e4"]),
    }


def loss_without_force(tables: dict[str, list[dict]]) -> dict[str, dict]:
    """How many more episodes E4 solves than E6, for H3: the brief expects most on the drawer."""
    out = {}
    for task, table in tables.items():
        rows = {
            r["condition"]: r for r in table if r["physics"] == "perturbed" and r["noise"] == 1.0
        }
        e4, e6 = rows["e4"], rows["e6"]
        out[task] = {
            "episodes": e4["successes"] - e6["successes"],
            "of": e4["episodes"],
            "per_seed": [e4[f"successes_s{i}"] - e6[f"successes_s{i}"] for i in range(3)],
        }
    return out


def report(task: str, folder: Path) -> tuple[list[dict], dict]:
    """Writes one task's results table, verdicts and figures. Returns the table and verdicts."""
    from forceres.viz.results import plot_conditions, plot_noise

    reward = yaml.safe_load((REPO_ROOT / "configs/residual.yaml").read_text())["reward"]
    limit = reward["force_threshold_n"][task]

    def success(r: dict) -> bool:
        return r["success"] == "1"

    def over(r: dict) -> bool:
        return float(r["peak_step_force_n"]) > limit

    perturbed = {c: load(folder, f"{task}_{c}") for c in NAMES}
    nominal = {c: load(folder, f"{task}_{c}_nominal") for c in NAMES}
    noisy = {
        (c, k): perturbed[c] if k == 1 else load(folder, f"{task}_{c}_k{k:g}")
        for c in ("e3", "e4")
        for k in NOISE
    }
    groups = [(c, "perturbed", 1.0, b) for c, b in perturbed.items()]
    groups += [(c, "nominal", 1.0, b) for c, b in nominal.items()]
    groups += [(c, "perturbed", k, b) for (c, k), b in noisy.items() if k != 1]
    table = []
    for condition, physics, k, blocks in groups:
        wins, hard = count(blocks, success), count(blocks, over)
        total, n, lo, hi = pooled(wins)
        peaks = [float(r["peak_step_force_n"]) for b in blocks for r in b]
        row = {"condition": condition, "physics": physics, "noise": k, "episodes": n}
        row |= {"successes": total, "ci_low": round(lo, 3), "ci_high": round(hi, 3)}
        row |= {f"successes_s{i}": w for i, (w, _) in enumerate(wins)}
        row["over_threshold"] = pooled(hard)[0]
        row |= {f"over_threshold_s{i}": h for i, (h, _) in enumerate(hard)}
        row["peak_force_median_n"] = round(float(np.median(peaks)), 1)
        row["mean_force_n"] = round(
            float(np.mean([float(r["mean_force_n"]) for b in blocks for r in b])), 1
        )
        table.append(row)
    write_csv(folder / f"{task}_results.csv", table)
    verdicts = {
        "main": judge(perturbed, noisy, success, over),
        "check_without_seen_layouts": judge(
            {c: without_seen(b) for c, b in perturbed.items()},
            {key: without_seen(b) for key, b in noisy.items()},
            success,
            over,
        ),
    }
    (folder / f"{task}_verdicts.json").write_text(json.dumps(verdicts, indent=2) + "\n")

    figures = REPO_ROOT / "results/figures"
    plot_conditions(
        [
            ("Solved, perturbed physics", {c: count(b, success) for c, b in perturbed.items()}),
            ("Solved, normal physics", {c: count(b, success) for c, b in nominal.items()}),
            (f"Above {limit:g} N, perturbed", {c: count(b, over) for c, b in perturbed.items()}),
        ],
        NAMES,
        figures / f"results_{task}.png",
        f"Final results on the {task}",
    )
    plot_noise(
        {NAMES[c]: {k: count(noisy[c, k], success) for k in NOISE} for c in ("e4", "e3")},
        figures / f"noise_{task}.png",
        f"Success against sensor noise, perturbed {task}",
    )
    print(task)
    for r in table:
        print(" ".join(f"{v!s:>9}" for v in r.values()))
    print(json.dumps(verdicts, indent=2))
    return table, verdicts


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--task", choices=TASKS, help="default: both tasks")
    p.add_argument("--folder", type=Path, default=REPO_ROOT / "results/m6")
    args = p.parse_args()
    if args.task:
        report(args.task, args.folder)
        return
    done = {task: report(task, args.folder) for task in TASKS}
    tables = {task: table for task, (table, _) in done.items()}
    write_csv(args.folder / "results.csv", [{"task": t} | r for t in TASKS for r in tables[t]])
    summary = {task: verdicts for task, (_, verdicts) in done.items()}
    summary["H3: lead of E4 over E6"] = loss_without_force(tables)
    (args.folder / "verdicts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["H3: lead of E4 over E6"], indent=2))


if __name__ == "__main__":
    main()
