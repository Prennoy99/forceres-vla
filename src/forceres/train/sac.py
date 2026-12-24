"""SAC for the residual, on top of Stable-Baselines3.

Changes for learning a correction to a policy that already works:
- The policy starts as "no correction", and the warm-up explores closely around that.
- The policy stays frozen until the critic has learned something. Otherwise it follows random
  value estimates and gives up the good starting point within a few hundred updates.
- The critic uses layer normalisation, which limits overestimation for unseen actions.
- Waiting robots are left out of the replay buffer and of the input statistics.
"""

from __future__ import annotations

import json
import pickle
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.sac.policies import SACPolicy
from torch import nn


class LiveReplayBuffer(ReplayBuffer):
    """Stores one transition per row and drops the ones marked idle."""

    def __init__(self, buffer_size, observation_space, action_space, device="auto", n_envs=1, **kw):
        super().__init__(buffer_size, observation_space, action_space, device, n_envs=1, **kw)
        self.stored = 0  # real transitions ever added

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        for i, info in enumerate(infos):
            if not info["idle"]:
                super().add(obs[i], next_obs[i], action[i], reward[i], done[i], [info])
                self.stored += 1


class LiveNormalize(VecNormalize):
    """Normalises observations with running statistics over running episodes only."""

    def _learn_from(self, obs: np.ndarray) -> None:
        live = self.venv.live
        if live.any():
            self.obs_rms.update(obs[live])

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.old_obs, self.old_reward = obs, rewards
        # Update first: the replay buffer undoes the normalisation of terminal observations, so
        # both directions have to use the same statistics.
        if self.training:
            self._learn_from(obs)
        for info in infos:
            if "terminal_observation" in info:
                info["terminal_observation"] = self.normalize_obs(info["terminal_observation"])
        return self.normalize_obs(obs), rewards, dones, infos

    def reset(self):
        self.old_obs = self.venv.reset()
        if self.training:
            self._learn_from(self.old_obs)
        return self.normalize_obs(self.old_obs)


class LayerNormCriticPolicy(SACPolicy):
    def make_critic(self, features_extractor=None):
        critic = super().make_critic(features_extractor)
        for i, net in enumerate(critic.q_networks):
            layers = []
            for layer in net:
                layers.append(layer)
                if isinstance(layer, nn.Linear) and layer.out_features > 1:
                    layers.append(nn.LayerNorm(layer.out_features))
            critic.q_networks[i] = nn.Sequential(*layers)
            setattr(critic, f"qf{i}", critic.q_networks[i])
        return critic.to(self.device)


class ResidualSAC(SAC):
    def __init__(
        self,
        *args,
        initial_std: float = 0.2,
        warmup_noise: float = 0.3,
        warmup_correlation: float = 0.9,
        policy_starts: int = 0,
        policy_learning_rate: float = 3e-4,
        **kwargs,
    ) -> None:
        self.policy_starts, self.policy_learning_rate = policy_starts, policy_learning_rate
        self.initial_std, self.warmup_noise = initial_std, warmup_noise
        self.warmup_correlation, self.warmup_state = warmup_correlation, None
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        with torch.no_grad():  # overwritten again when a checkpoint is loaded
            self.actor.mu.weight.zero_()
            self.actor.mu.bias.zero_()
            self.actor.log_std.weight.zero_()
            self.actor.log_std.bias.fill_(float(np.log(self.initial_std)))

    def _update_learning_rate(self, optimizers) -> None:
        super()._update_learning_rate(optimizers)
        frozen = self.num_timesteps < self.policy_starts
        for optimizer in optimizers:
            if optimizer is not self.critic.optimizer:  # the policy and the entropy weight
                for group in optimizer.param_groups:
                    group["lr"] = 0.0 if frozen else self.policy_learning_rate

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.num_timesteps >= learning_starts:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        rho = self.warmup_correlation
        shape = (n_envs, *self.action_space.shape)
        fresh = self.warmup_noise * np.random.standard_normal(shape)  # noqa: NPY002, as in SB3
        if self.warmup_state is None:
            self.warmup_state = fresh
        else:  # same spread at every step, but correlated in time
            self.warmup_state = rho * self.warmup_state + np.sqrt(1 - rho**2) * fresh
        action = np.clip(self.warmup_state, -1.0, 1.0).astype(np.float32)
        return action, action


def make_model(env: LiveNormalize, cfg: dict, seed: int, device: str = "auto") -> ResidualSAC:
    return ResidualSAC(
        LayerNormCriticPolicy,
        env,
        learning_rate=cfg["learning_rate"],
        buffer_size=cfg["buffer_size"],
        learning_starts=cfg["warmup_steps"],
        batch_size=cfg["batch_size"],
        tau=cfg["tau"],
        gamma=cfg["gamma"],
        train_freq=(1, "step"),
        gradient_steps=max(1, round(cfg["updates_per_step"] * env.num_envs)),
        replay_buffer_class=LiveReplayBuffer,
        ent_coef=cfg["ent_coef"],
        target_entropy=cfg["target_entropy"],
        policy_kwargs={"net_arch": list(cfg["net_arch"])},
        initial_std=cfg["initial_std"],
        warmup_noise=cfg["warmup_noise"],
        warmup_correlation=cfg["warmup_correlation"],
        policy_starts=cfg["policy_starts"],
        policy_learning_rate=cfg["policy_learning_rate"],
        seed=seed,
        device=device,
    )


# Checkpoints


def save_checkpoint(folder: Path, model: ResidualSAC, state: dict) -> None:
    """Everything needed to continue. The old checkpoint stays valid until the new one is whole."""
    new, latest, old = folder / "new", folder / "latest", folder / "previous"
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    model.save(new / "model.zip")
    model.save_replay_buffer(new / "replay_buffer.pkl")
    model.get_vec_normalize_env().save(str(new / "normalizer.pkl"))
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),  # noqa: NPY002
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    (new / "rng.pkl").write_bytes(pickle.dumps(rng))
    (new / "state.json").write_text(json.dumps(state | {"num_timesteps": model.num_timesteps}))
    shutil.rmtree(old, ignore_errors=True)
    if latest.exists():
        latest.rename(old)
    new.rename(latest)
    shutil.rmtree(old, ignore_errors=True)


def find_checkpoint(folder: Path) -> Path | None:
    """`previous` only exists if a run was killed between the two renames."""
    for name in ("latest", "previous"):
        if (folder / name / "state.json").exists():
            return folder / name
    return None


def load_checkpoint(path: Path, venv, device: str = "auto") -> tuple[ResidualSAC, dict]:
    """The episodes that were running are lost; new ones start with the next seeds."""
    env = LiveNormalize.load(str(path / "normalizer.pkl"), venv)
    model = ResidualSAC.load(path / "model.zip", env=env, device=device)
    model.load_replay_buffer(path / "replay_buffer.pkl")
    model._last_obs = None  # makes learn() reset the new environment
    rng = pickle.loads((path / "rng.pkl").read_bytes())
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])  # noqa: NPY002
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return model, json.loads((path / "state.json").read_text())
