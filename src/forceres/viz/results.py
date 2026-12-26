"""Figures of the final evaluation (M6). Bars are pooled over seeds, dots are single seeds."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forceres.eval.verdicts import pooled
from forceres.viz.style import INK, INK_SOFT, RC, SERIES, SURFACE


def _save(fig, plt, out: Path, title: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_conditions(panels: list[tuple[str, dict]], names: dict, out: Path, title: str) -> None:
    """One panel per measure: (panel title, {condition: counts per seed})."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            1, len(panels), figsize=(11, 3.6), sharey=True, constrained_layout=True
        )
        for ax, (label, table) in zip(axes, panels, strict=True):
            for y, condition in enumerate(names):
                k, n, lo, hi = pooled(table[condition])
                ax.barh(y, 100 * k / n, height=0.5, color=SERIES[0], alpha=0.35, lw=0)
                ax.plot([100 * lo, 100 * hi], [y, y], color=INK, lw=1.4)
                seeds = [100 * c / m for c, m in table[condition]]
                offsets = y + np.array([-0.14, 0.0, 0.14])
                ax.plot(seeds, offsets, "o", ms=5.5, color=SERIES[0], mec=SURFACE, mew=0.8)
                ax.text(118, y, f"{100 * k / n:.0f}%", ha="right", va="center", fontsize=9)
            ax.set(title=label, xlim=(0, 119), xticks=range(0, 101, 25))
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("% of episodes")
        axes[0].set_yticks(range(len(names)), names.values())
        axes[0].invert_yaxis()
        fig.supxlabel(
            "Bar: 150 test episodes. Dots: 50 per training seed. Line: 95% interval.",
            fontsize=8,
            color=INK_SOFT,
        )
        _save(fig, plt, out, title)


def plot_noise(series: dict[str, dict[float, list]], out: Path, title: str) -> None:
    """Success against the noise multiplier: {name: {k: counts per seed}}."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)
        for i, (name, table) in enumerate(series.items()):
            x = np.log2(list(table)) + (-0.04 if i else 0.04)
            k, n, lo, hi = np.array([pooled(c) for c in table.values()]).T
            ax.plot(x, 100 * k / n, "-o", ms=6, color=SERIES[i], label=name)
            ax.vlines(x, 100 * lo, 100 * hi, color=SERIES[i], lw=1.4)
        ks = list(next(iter(series.values())))
        ax.set_xticks(np.log2(ks), [f"{k:g}x" for k in ks])
        ax.set(xlabel="Sensor noise (1x: as in training)", ylabel="% of episodes", ylim=(0, 100))
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower left")
        _save(fig, plt, out, title)
