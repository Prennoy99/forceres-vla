"""Headless setup for MuJoCo/LIBERO. Call `configure()` before importing libero or lerobot.envs."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import yaml


def _libero_benchmark_root() -> Path:
    # Locate libero/libero without importing it: its __init__ prompts on stdin
    # when ~/.libero/config.yaml is missing, which hangs unattended runs.
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("LIBERO is not installed; install the `sim` extra.")
    return Path(next(iter(spec.submodule_search_locations))) / "libero"


def configure(gl_backend: str | None = None) -> None:
    """Select the MuJoCo GL backend and write LIBERO's default config if missing.

    gl_backend: "egl" (GPU or Mesa EGL, the default) or "osmesa" (pure software fallback).
    An existing MUJOCO_GL in the environment wins over the default but not over an explicit arg.
    """
    if gl_backend is not None:
        os.environ["MUJOCO_GL"] = gl_backend
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")
    if os.environ["MUJOCO_GL"] in ("egl", "osmesa"):
        os.environ["PYOPENGL_PLATFORM"] = os.environ["MUJOCO_GL"]

    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    config_file = config_dir / "config.yaml"
    if config_file.exists():
        return
    root = _libero_benchmark_root()
    paths = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(root.parent / "datasets"),
        "assets": str(root / "assets"),
    }
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump(paths))
