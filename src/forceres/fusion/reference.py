"""Reference logs for the C++ port: every input and every intermediate result, step by step.

File format: one text line "name:size name:size ...", then rows of little-endian float64.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from forceres.fusion.layer import FusionLayer
from forceres.policies.observation import SensedObservation
from forceres.sensors.kinematics import PinholeCamera
from forceres.sensors.models import SensorFrame


def reference_rows(
    task: str,
    camera: PinholeCamera,
    frames: Iterable[SensorFrame],
    actions: np.ndarray,
    policy,
    n_replan: int,
    max_steps: int,
) -> list[dict[str, np.ndarray]]:
    """Run the fused condition (E4) over one episode. One row per VLA action."""
    layer, builder = FusionLayer(task, camera), SensedObservation("fused")
    rows = []
    for t, (frame, action) in enumerate(zip(frames, actions, strict=False)):
        state = layer.step(frame)
        clocks = [t / max_steps, (t % n_replan) / n_replan]
        obs = np.concatenate([builder.build(frame, state), action, clocks]).astype(np.float32)
        nis = layer.ekf.nis
        row = {
            # inputs
            "step": frame.step,
            "wrench": frame.wrench,
            "wrench_stamp": frame.wrench_stamp,
            "wrench_fresh": frame.wrench_fresh,
            "joints": frame.joints,
            "joint_velocities": frame.joint_velocities,
            "gripper": frame.gripper,
            "camera_valid": frame.camera is not None,
            "camera": np.zeros(3) if frame.camera is None else frame.camera,
            "camera_stamp": frame.camera_stamp,
            "vla_action": action,
            # fusion
            "out_wrench": state.wrench,
            "out_contact": state.contact,
            "out_contact_steps": state.contact_steps,
            "out_position": state.position,
            "out_velocity": state.velocity,
            "out_variance": state.variance,
            "out_nis": -1.0 if nis is None else nis,
            "out_resets": layer.ekf.resets,
            # policy
            "out_observation": obs,
            "out_correction": policy(obs),
        }
        rows.append({k: np.atleast_1d(np.asarray(v, dtype=np.float64)) for k, v in row.items()})
    return rows


def write_reference(path: Path, rows: list[dict[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = " ".join(f"{k}:{len(v)}" for k, v in rows[0].items())
    data = np.array([np.concatenate(list(r.values())) for r in rows]).astype("<f8")
    path.write_bytes(header.encode() + b"\n" + data.tobytes())


def read_reference(path: Path) -> dict[str, np.ndarray]:
    header, data = path.read_bytes().split(b"\n", 1)
    fields = [f.split(":") for f in header.decode().split()]
    sizes = [int(size) for _, size in fields]
    table = np.frombuffer(data, dtype="<f8").reshape(-1, sum(sizes))
    parts = np.split(table, np.cumsum(sizes)[:-1], axis=1)
    return {name: part for (name, _), part in zip(fields, parts, strict=True)}
