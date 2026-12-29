"""The trained residual as plain NumPy: a small file, and no training library to evaluate it."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forceres.version import REPO_ROOT


def run_folder(run: str) -> Path:
    """A training run made here, or else the final policy that comes with the repository."""
    folders = REPO_ROOT / "outputs/train" / run, REPO_ROOT / "trained" / run
    for folder in folders:
        if (folder / "config.json").exists():
            return folder
    raise FileNotFoundError(f"no training run {run} in outputs/train or trained")


class ResidualPolicy:
    """Deterministic policy: normalise, two ReLU layers, tanh. Output in [-1, 1]."""

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = arrays
        self.layers = sum(name.startswith("weight") for name in arrays)

    @classmethod
    def load(cls, path: Path) -> ResidualPolicy:
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.arrays)

    @classmethod
    def from_model(cls, model) -> ResidualPolicy:
        """From a trained Stable-Baselines3 SAC model inside a VecNormalize environment."""
        env, actor = model.get_vec_normalize_env(), model.actor
        linear = [m for m in actor.latent_pi if hasattr(m, "weight")] + [actor.mu]
        arrays = {
            "mean": env.obs_rms.mean,
            "std": np.sqrt(env.obs_rms.var + env.epsilon),
            "clip": np.array(env.clip_obs),
        }
        for i, layer in enumerate(linear):
            arrays[f"weight{i}"] = layer.weight.detach().cpu().numpy()
            arrays[f"bias{i}"] = layer.bias.detach().cpu().numpy()
        return cls(arrays)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a = self.arrays
        x = np.clip((obs - a["mean"]) / a["std"], -a["clip"], a["clip"]).astype(np.float32)
        for i in range(self.layers):
            x = x @ a[f"weight{i}"].T + a[f"bias{i}"]
            x = np.maximum(x, 0.0) if i < self.layers - 1 else np.tanh(x)
        return x
