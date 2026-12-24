import os

import pytest
import yaml

import forceres
from forceres.envs import headless


@pytest.fixture(autouse=True)
def restore_gl_settings(monkeypatch):
    """configure() edits os.environ; registering both names here undoes that after each test."""
    for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
        monkeypatch.setenv(name, os.environ[name])


def test_package_imports():
    assert forceres.__name__ == "forceres"


def test_configure_writes_libero_config_without_prompting(tmp_path, monkeypatch):
    fake_root = tmp_path / "site" / "libero" / "libero"
    monkeypatch.setattr(headless, "_libero_benchmark_root", lambda: fake_root)
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "cfg"))
    monkeypatch.delenv("MUJOCO_GL", raising=False)

    headless.configure()

    cfg = yaml.safe_load((tmp_path / "cfg" / "config.yaml").read_text())
    assert set(cfg) == {"benchmark_root", "bddl_files", "init_states", "datasets", "assets"}
    assert cfg["init_states"] == str(fake_root / "init_files")
    assert os.environ["MUJOCO_GL"] == "egl"
    assert os.environ["PYOPENGL_PLATFORM"] == "egl"


def test_configure_keeps_existing_config_and_explicit_backend(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("assets: /custom\n")
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path))
    monkeypatch.setenv("MUJOCO_GL", "egl")

    headless.configure("osmesa")

    assert cfg_file.read_text() == "assets: /custom\n"
    assert os.environ["MUJOCO_GL"] == "osmesa"
    assert os.environ["PYOPENGL_PLATFORM"] == "osmesa"
