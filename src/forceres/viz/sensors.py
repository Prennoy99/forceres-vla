"""Clean vs modelled signals for one episode (M2 acceptance figure)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forceres.sensors.models import DT
from forceres.viz.style import INK_SOFT, RC, SERIES


def plot_sensor_episode(log: dict, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true_c, sensor_c = SERIES[0], SERIES[1]
    t = np.arange(len(log["wrench"])) * DT
    arrived = np.flatnonzero(log["camera_stamp"] >= 0)
    stamps = log["camera_stamp"][arrived]
    near = log["distance"] < 0.05
    with plt.rc_context(RC):
        fig, ax = plt.subplots(3, 2, figsize=(11, 8.2), constrained_layout=True)
        ax = ax.ravel()

        def pair(a, true, sensor, dots=False):
            a.plot(t, true, color=true_c, label="Truth")
            if dots:
                a.plot(t[arrived], sensor, "o", ms=3.5, color=sensor_c, label="Sensor model")
            else:
                a.plot(t, sensor, color=sensor_c, lw=1.1, label="Sensor model")

        force = log["wrench_true"][:, 2]
        pair(ax[0], force, log["wrench"][:, 2])
        ax[0].set(title="Force along the hand's axis, whole episode", ylabel="N")

        pair(ax[1], force, log["wrench"][:, 2])
        quiet = min(len(t), 40)
        around = force[:quiet]
        ax[1].set(
            title="Same signal, first 2 s before contact",
            ylabel="N",
            xlim=(0, t[quiet - 1]),
            ylim=(around.min() - 2.5, around.max() + 2.5),
        )

        error = log["wrench"][:, :3] - log["wrench_true"][np.maximum(log["wrench_stamp"], 0), :3]
        ax[2].plot(t, error[:, 0], color=sensor_c, lw=1.1)
        ax[2].plot(t, log["bias"][:, 0], color=INK_SOFT, lw=1.6)
        ax[2].annotate(
            "bias drift",
            (t[-1], log["bias"][-1, 0]),
            xytext=(4, 0),
            textcoords="offset points",
            color=INK_SOFT,
            fontsize=8,
            va="center",
        )
        ax[2].set(title="Force error in x: noise on top of a slow drift", ylabel="N")

        ax[3].plot(t, 1e3 * (log["joints"][:, 3] - log["joints_true"][:, 3]), color=sensor_c, lw=1)
        ax[3].set(title="Joint 4 encoder error", ylabel="mrad")

        pair(ax[4], log["pixel_true"][:, 0], log["camera"][arrived, 0], dots=True)
        ax[4].set(title="Tracked point in the image, 10 Hz and 100 ms late", ylabel="u (px)")

        offset = 1e3 * np.linalg.norm(log["camera_point"][arrived] - log["target"][stamps], axis=1)
        ax[5].plot(t[arrived], offset, "o", ms=3.5, color=sensor_c)
        ax[5].set(title="3-D error of each camera measurement", ylabel="mm")
        ax[5].set_ylim(0, 1.2 * offset.max())
        for a in (ax[4], ax[5]):
            a.fill_between(
                t, 0, 1, where=near, transform=a.get_xaxis_transform(), color="#efefef", lw=0
            )
        if near.any():
            ax[5].annotate(
                "gripper within 5 cm: half the images are lost",
                (0.99, 0.98),
                xycoords="axes fraction",
                ha="right",
                va="top",
                color=INK_SOFT,
                fontsize=8,
            )
        for a in ax:
            a.set_xlabel("Time (s)")
        handles, labels = ax[4].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncols=2)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
