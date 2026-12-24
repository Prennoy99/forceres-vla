"""SAC for the residual, on top of Stable-Baselines3.

Changes for learning a correction to a policy that already works:
- The policy starts as "no correction", and the warm-up explores closely around that.
- The policy stays frozen until the critic has learned something. Otherwise it follows random
  value estimates and gives up the good starting point within a few hundred updates.
- Some robots keep the near-zero corrections of the warm-up for the whole run. The buffer then
  always holds the behaviour that already works, also when the policy goes through a bad phase.
- The entropy bonus is left out of the critic's targets. The policy is narrow, so its entropy is
  negative, and over 200 steps the bonus would add up to several times the +1 for success.
- An anchor pulls the policy towards zero correction. Without it, noise in the critic moves the
  policy in directions that make no difference to the reward.
- The critic starts at exactly zero, because an initial offset fades slowly at a high gamma. It
  uses layer normalisation, which limits overestimation for unseen actions.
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
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.sac.policies import SACPolicy
from torch import nn
from torch.nn import functional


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
            nn.init.zeros_(layers[-1].weight)
            nn.init.zeros_(layers[-1].bias)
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
        ent_learning_rate: float = 3e-4,
        anchor: float = 0.0,
        base_share: float = 0.0,
        **kwargs,
    ) -> None:
        self.anchor, self.ent_learning_rate = anchor, ent_learning_rate
        self.policy_starts, self.policy_learning_rate = policy_starts, policy_learning_rate
        self.initial_std, self.warmup_noise = initial_std, warmup_noise
        self.warmup_correlation, self.warmup_state = warmup_correlation, None
        self.base_share = base_share
        super().__init__(*args, **kwargs)

    @property
    def base_robots(self) -> int:
        """The first so many robots do not follow the policy."""
        return round(self.base_share * self.n_envs)

    def _setup_model(self) -> None:
        super()._setup_model()
        with torch.no_grad():  # overwritten again when a checkpoint is loaded
            self.actor.mu.weight.zero_()
            self.actor.mu.bias.zero_()
            self.actor.log_std.weight.zero_()
            self.actor.log_std.bias.fill_(float(np.log(self.initial_std)))
        self.actor.optimizer.param_groups[0]["lr"] = self.policy_learning_rate
        self.ent_coef_optimizer.param_groups[0]["lr"] = self.ent_learning_rate

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """As in Stable-Baselines3, except for the critic's target and the frozen first phase."""
        self.policy.set_training_mode(True)
        frozen = self.num_timesteps < self.policy_starts
        log = {"critic_loss": [], "actor_loss": [], "ent_coef": [], "q": [], "log_prob": []}
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with torch.no_grad():
                next_actions, _ = self.actor.action_log_prob(data.next_observations)
                next_q = torch.cat(self.critic_target(data.next_observations, next_actions), dim=1)
                next_q = next_q.min(dim=1, keepdim=True).values
                target = data.rewards + (1 - data.dones) * self.gamma * next_q
            values = self.critic(data.observations, data.actions)
            critic_loss = 0.5 * sum(functional.mse_loss(q, target) for q in values)
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()
            log["critic_loss"].append(critic_loss.item())
            log["q"].append(target.mean().item())

            if not frozen:
                actions, log_prob = self.actor.action_log_prob(data.observations)
                log_prob = log_prob.reshape(-1, 1)
                ent_coef = self.log_ent_coef.detach().exp()
                ent_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                self.ent_coef_optimizer.zero_grad()
                ent_loss.backward()
                self.ent_coef_optimizer.step()

                q = torch.cat(self.critic(data.observations, actions), dim=1)
                actor_loss = (ent_coef * log_prob - q.min(dim=1, keepdim=True).values).mean()
                actor_loss = actor_loss + self.anchor * actions.square().mean()
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()
                log["actor_loss"].append(actor_loss.item())
                log["ent_coef"].append(ent_coef.item())
                log["log_prob"].append(log_prob.mean().item())

            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
        self._n_updates += gradient_steps
        for name, values in log.items():
            if values:
                self.logger.record(f"train/{name}", float(np.mean(values)))

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        small = self._small_corrections(n_envs)
        if self.num_timesteps < learning_starts:
            return small, small
        action, _ = super()._sample_action(learning_starts, action_noise, n_envs)
        action[: self.base_robots] = small[: self.base_robots]
        return action, action

    def _small_corrections(self, n_envs: int) -> np.ndarray:
        rho = self.warmup_correlation
        shape = (n_envs, *self.action_space.shape)
        fresh = self.warmup_noise * np.random.standard_normal(shape)  # noqa: NPY002, as in SB3
        if self.warmup_state is None:
            self.warmup_state = fresh
        else:  # same spread at every step, but correlated in time
            self.warmup_state = rho * self.warmup_state + np.sqrt(1 - rho**2) * fresh
        return np.clip(self.warmup_state, -1.0, 1.0).astype(np.float32)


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
        ent_learning_rate=cfg["ent_learning_rate"],
        anchor=cfg["anchor"],
        base_share=cfg["base_share"],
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
