"""Score the fusion layer on recorded episodes against ground truth."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forceres.fusion.layer import FusionLayer
from forceres.sensors.kinematics import PinholeCamera
from forceres.sensors.models import SensorFrame

TRUE_CONTACT_N = 1.0


def load_episode(path: Path) -> dict:
    import h5py

    with h5py.File(path) as f:
        episode = {g: {k: d[()] for k, d in f[g].items()} for g in ("truth", "sensors")}
        episode["camera"] = PinholeCamera(**{k: d[()] for k, d in f["camera"].items()})
        episode["attrs"] = dict(f.attrs)
    return episode


def frames(episode: dict):
    s = episode["sensors"]
    for i in range(len(s["step"])):
        values = {k: v[i] for k, v in s.items()}
        if np.isnan(values["camera"]).any():
            values["camera"] = None
        values["wrench_stamp"], values["step"] = int(values["wrench_stamp"]), int(values["step"])
        yield SensorFrame(**values)


def replay(episode: dict, cfg: dict | None = None, calibration=None) -> dict:
    """Run the fusion layer over one episode and line its output up with the truth."""
    camera = episode["camera"]
    layer = FusionLayer(episode["attrs"]["task"], camera, cfg, calibration)
    truth = episode["truth"]
    states, nis, raw_at_stamp, raw_held, held = [], [], [], [], None
    for t, frame in enumerate(frames(episode)):
        states.append(layer.step(frame))
        if frame.camera is not None:
            held = camera.back_project(frame.camera)
            raw_at_stamp.append(held - truth["target"][frame.camera_stamp])
            nis.append(layer.ekf.nis)
        raw_held.append(np.full(3, np.nan) if held is None else held - truth["target"][t])
    position = np.array([s.position for s in states])
    velocity = np.array([s.velocity for s in states])
    return {
        "states": states,
        "position_error": position - truth["target"],
        "position": position,
        "velocity": velocity,
        "sigma": np.sqrt([s.variance for s in states]),
        "raw_at_stamp": np.array(raw_at_stamp),
        "raw_held": np.array(raw_held),
        "nis": np.array(nis),
        "resets": layer.ekf.resets,
        "contact": np.array([s.contact for s in states]),
        "true_contact": truth["contact_force_last"] > TRUE_CONTACT_N,
    }


def rmse_mm(errors: np.ndarray) -> float:
    errors = errors[~np.isnan(errors).any(axis=1)]
    return float(1e3 * np.sqrt((errors**2).sum(axis=1).mean()))


def summarise(results: list[dict]) -> dict:
    nis = np.concatenate([r["nis"] for r in results])
    flag = np.concatenate([r["contact"] for r in results])
    # The force sensor is one step late, so the flag at t describes the contact at t - 1.
    late = np.concatenate([np.r_[False, r["true_contact"][:-1]] for r in results])
    now = np.concatenate([r["true_contact"] for r in results])

    def precision_recall(truth):
        hit = (flag & truth).sum()
        return hit / max(flag.sum(), 1), hit / max(truth.sum(), 1)

    moving = [r["position_error"][r["contact"]] for r in results]
    return {
        "episodes": len(results),
        "rmse_mm": rmse_mm(np.concatenate([r["position_error"] for r in results])),
        "median_mm": float(
            1e3
            * np.median(np.linalg.norm(np.vstack([r["position_error"] for r in results]), axis=1))
        ),
        "rmse_in_contact_mm": rmse_mm(np.concatenate(moving)),
        "raw_camera_mm": rmse_mm(np.concatenate([r["raw_at_stamp"] for r in results])),
        "raw_camera_held_mm": rmse_mm(np.concatenate([r["raw_held"] for r in results])),
        "nis_mean": float(nis.mean()),
        "nis_inside_95": float(np.mean((nis > 0.2158) & (nis < 9.3484))),
        "resets": int(sum(r["resets"] for r in results)),
        "contact_precision": float(precision_recall(late)[0]),
        "contact_recall": float(precision_recall(late)[1]),
        "contact_precision_now": float(precision_recall(now)[0]),
        "contact_recall_now": float(precision_recall(now)[1]),
    }
