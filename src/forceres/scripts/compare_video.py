"""Video for the README: the VLA alone and the corrected VLA in the same episode, side by side.

  forceres-compare-video --run plate_fused_s0 --seed 20016 --out docs/media/plate_corrected.gif

Same layout, physics and VLA noise in both. Not for test episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from forceres.envs.episode import TEST_SEED_START, EpisodeSpec, LocalWorker, SimulatedEpisode
from forceres.envs.vec_residual import VecResidualVLA
from forceres.policies.observation import sensed_size
from forceres.policies.residual import ResidualPolicy
from forceres.scripts.evaluate import run_episodes
from forceres.version import REPO_ROOT
from forceres.viz.style import INK, SURFACE

PANEL, HEADER, GAP = 384, 40, 8
GREEN, RED = "#1b7f37", "#b42318"


class FilmedWorker(LocalWorker):
    """Renders every step and keeps the scene images."""

    def __init__(self, make_episode) -> None:
        super().__init__(make_episode)
        self.frames: list[np.ndarray] = []

    def send(self, command: str, *args) -> None:
        super().send(command, *((args[0], True) if command == "step" else args))
        self.frames.append(self.reply.vla_input[0]["pixels"]["image"][::-1, ::-1].copy())


def panel(image: np.ndarray, title: str, outcome: str | None):
    """One robot. `outcome` is None while the episode runs."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 18)
    out = Image.new("RGB", (PANEL, HEADER + PANEL), SURFACE)
    out.paste(Image.fromarray(image).resize((PANEL, PANEL), Image.LANCZOS), (0, HEADER))
    draw = ImageDraw.Draw(out)
    draw.text((10, HEADER // 2), title, INK, font, anchor="lm")
    if outcome:
        colour = GREEN if outcome == "solved" else RED
        draw.text((PANEL - 10, HEADER // 2), outcome, colour, font, anchor="rm")
    return out


def side_by_side(films: list[tuple[str, list[np.ndarray], str]], every: int, hold: int) -> list:
    """Frames of all films next to each other. A finished film stays on its last image."""
    from PIL import Image

    last = max(len(frames) for _, frames, _ in films) - 1
    times = [*range(0, last, every), *[last] * hold]
    out = []
    for t in times:
        canvas = Image.new("RGB", (len(films) * (PANEL + GAP) - GAP, HEADER + PANEL), SURFACE)
        for i, (title, frames, outcome) in enumerate(films):
            done = t >= len(frames) - 1
            image = panel(frames[min(t, len(frames) - 1)], title, outcome if done else None)
            canvas.paste(image, (i * (PANEL + GAP), 0))
        out.append(canvas)
    return out


def save_gif(images: list, path: Path, fps: float) -> None:
    """One palette for all frames and no dithering: smaller, and still areas do not flicker."""
    from PIL import Image

    w, h = images[-1].size
    sample = Image.new("RGB", (w, h + 120), SURFACE)  # with room for the outcome colours, which
    sample.paste(images[-1], (0, 0))  # cover too few pixels to get a palette entry otherwise
    sample.paste(GREEN, (0, h, w, h + 60))
    sample.paste(RED, (0, h + 60, w, h + 120))
    palette = sample.quantize(255, dither=Image.Dither.NONE)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", default="plate_fused_s0")
    p.add_argument("--seed", type=int, default=20_016)
    p.add_argument("--every", type=int, default=2, help="keep every n-th step (20 steps = 1 s)")
    p.add_argument("--speed", type=float, default=1.5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.seed >= TEST_SEED_START and args.seed < 1_000_000:
        p.error("not on test episodes")

    from forceres.policies.vla import BaseVLA

    train = REPO_ROOT / "outputs/train" / args.run
    saved = json.loads((train / "config.json").read_text())
    task, cfg = saved["task"], saved["config"]
    policy = ResidualPolicy.load(train / f"policies/step_{cfg['sac']['total_steps']:07d}.npz")
    ranges = yaml.safe_load((REPO_ROOT / "configs/perturbations.yaml").read_text())["m1"]
    vla = BaseVLA()
    worker = FilmedWorker(lambda: SimulatedEpisode(EpisodeSpec(task, saved["condition"], ranges)))
    films = []
    for title, correction in (("VLA alone", None), ("VLA + correction", policy)):
        worker.frames = []
        env = VecResidualVLA(
            [worker], 1, vla, sensed_size(saved["condition"]), cfg, task, args.seed, max_episodes=1
        )
        (row,) = run_episodes(env, correction)
        films.append((title, worker.frames, "solved" if row["success"] else "failed"))
        print(json.dumps({"video": title} | row), flush=True)
    worker.close()
    images = side_by_side(films, args.every, hold=round(2 * 20 / args.every))
    save_gif(images, args.out, 20 / args.every * args.speed)
    print(f"{args.out}: {len(images)} frames, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
