"""One episode of the fusion layer against ground truth (M3 acceptance figure)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forceres.sensors.models import DT
from forceres.viz.style import INK_SOFT, RC, SERIES


def plot_fusion_episode(episode: dict, result: dict, axis: int, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth_c, camera_c, fused_c = SERIES
    truth, sensors = episode["truth"], episode["sensors"]
    t = np.arange(len(truth["target"])) * DT
    seen = np.flatnonzero(sensors["camera_stamp"] >= 0)
    camera = np.array([episode["camera"].back_project(sensors["camera"][i]) for i in seen])
    contact = result["contact"]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(2, 2, figsize=(11, 6.4), constrained_layout=True)
        ax = ax.ravel()

        a = ax[0]
        a.plot(t[seen], 100 * camera[:, axis], "o", ms=3.5, color=camera_c, label="Raw camera")
        a.plot(t, 100 * truth["target"][:, axis], color=truth_c, label="Truth")
        a.plot(t, 100 * result["position"][:, axis], color=fused_c, label="Fused estimate")
        a.set(title=f"Object position along {'xyz'[axis]}", ylabel="cm")

        a = ax[1]
        a.plot(t[seen], 1e3 * np.linalg.norm(result["raw_at_stamp"], axis=1), "o", ms=3.5,
               color=camera_c)  # fmt: skip
        a.plot(t, 1e3 * np.linalg.norm(result["position_error"], axis=1), color=fused_c)
        a.set(title="3-D position error", ylabel="mm", ylim=(0, None))

        a = ax[2]
        a.plot(t[seen], result["nis"], "o", ms=3.5, color=fused_c)
        for level in (0.216, 9.35):
            a.axhline(level, color=INK_SOFT, lw=1.5, dashes=(6, 4))
        a.annotate("dashed: 95% band, 0.22 to 9.35", (0.995, 0.97), xycoords="axes fraction",
                   ha="right", va="top", fontsize=8, color=INK_SOFT)  # fmt: skip
        a.set(title="Is the uncertainty honest? NIS of each image", ylabel="NIS")
        a.set_ylim(0, max(12.5, 1.1 * result["nis"].max()))

        a = ax[3]
        force = np.array([np.linalg.norm(s.wrench[:3]) for s in result["states"]])
        a.plot(t, truth["contact_force_last"], color=truth_c)
        a.plot(t, force, color=fused_c)
        a.set(title="Contact force (grey: contact detected)", ylabel="N", ylim=(0, None))
        for a in ax:
            a.fill_between(t, 0, 1, where=contact, transform=a.get_xaxis_transform(),
                           color="#efefef", lw=0, zorder=0)  # fmt: skip
            a.set_xlabel("Time (s)")
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncols=3)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
