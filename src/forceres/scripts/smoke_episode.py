"""M0 smoke test: run one LIBERO episode headless and save an agent-view video.

Uses LeRobot's LiberoEnv, the same code path the VLA evaluation uses in M1.
Actions are seeded small random deltas (no policy yet), so success is not expected.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from forceres.envs.headless import configure
from forceres.version import code_version


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--steps", type=int, default=100, help="control steps (20 Hz)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gl", choices=["egl", "osmesa"], default=None, help="MuJoCo GL backend")
    p.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure(args.gl)

    import imageio.v2 as imageio
    from lerobot.envs.libero import LiberoEnv, _get_suite

    suite = _get_suite(args.suite)
    env = LiberoEnv(
        task_suite=suite,
        task_id=args.task_id,
        task_suite_name=args.suite,
        obs_type="pixels_agent_pos",
    )
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    obs, _ = env.reset(seed=args.seed)
    reset_s = time.perf_counter() - t0

    frames = [env.render().copy()]
    step_times = []
    eef_start = obs["robot_state"]["eef"]["pos"].copy()
    for _ in range(args.steps):
        action = np.concatenate([rng.normal(0.0, 0.3, 6), [-1.0]]).clip(-1.0, 1.0)
        t = time.perf_counter()
        obs, _, terminated, _, info = env.step(action.astype(np.float32))
        step_times.append(time.perf_counter() - t)
        frames.append(env.render().copy())
        if terminated:
            break
    eef_end = obs["robot_state"]["eef"]["pos"]
    env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    video = args.out / f"{args.suite}_task{args.task_id}_seed{args.seed}.mp4"
    imageio.mimsave(video, frames, fps=20)

    summary = {
        "host": platform.node(),
        "code_version": code_version(),
        "suite": args.suite,
        "task_id": args.task_id,
        "task": env.task,
        "instruction": env.task_description,
        "mujoco_gl": __import__("os").environ["MUJOCO_GL"],
        "steps": len(step_times),
        "reset_s": round(reset_s, 3),
        "step_ms_mean": round(1e3 * float(np.mean(step_times)), 2),
        "step_ms_p95": round(1e3 * float(np.percentile(step_times, 95)), 2),
        "eef_displacement_m": round(float(np.linalg.norm(eef_end - eef_start)), 4),
        "frame_shape": list(frames[0].shape),
        "frame_std": round(float(np.std(frames[-1])), 2),
        "is_success": bool(info.get("is_success", False)),
        "video": str(video),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
