"""The final policies in trained/ are complete and fit the observation of their condition."""

import json

import numpy as np
import pytest

from forceres.policies.observation import sensed_size
from forceres.policies.residual import ResidualPolicy, run_folder
from forceres.version import REPO_ROOT

TRAINED = REPO_ROOT / "trained"
RUNS = [
    (task, condition, seed)
    for task in ("drawer", "plate")
    for condition in ("privileged", "raw", "fused", "fused_no_force")
    for seed in range(3)
]


@pytest.mark.parametrize(("task", "condition", "seed"), RUNS)
def test_final_policy(task, condition, seed):
    folder = TRAINED / f"{task}_{condition}_s{seed}"
    saved = json.loads((folder / "config.json").read_text())
    assert (saved["task"], saved["condition"], saved["seed"]) == (task, condition, seed)
    (file,) = (folder / "policies").iterdir()
    assert file.name == f"step_{saved['config']['sac']['total_steps']:07d}.npz"
    size = sensed_size(condition) + 7 + 2  # and the VLA action and two clocks
    correction = ResidualPolicy.load(file)(np.zeros(size, np.float32))
    assert correction.shape == (6,) and np.abs(correction).max() <= 1.0


def test_unknown_run():
    with pytest.raises(FileNotFoundError):
        run_folder("no_such_run")


def test_a_clone_without_training_runs_uses_the_final_policies(tmp_path, monkeypatch):
    (tmp_path / "trained").symlink_to(TRAINED)
    monkeypatch.setattr("forceres.policies.residual.REPO_ROOT", tmp_path)
    assert run_folder("plate_raw_s1") == tmp_path / "trained/plate_raw_s1"
    own = tmp_path / "outputs/train/plate_raw_s1"
    own.mkdir(parents=True)
    (own / "config.json").write_text("{}")
    assert run_folder("plate_raw_s1") == own  # a run made here comes first
