"""VecResidualVLA: several robots, one frozen VLA, and a policy that adds small corrections.

    executed action = clip(VLA action + scale * correction, -1, 1), gripper untouched

One VLA call costs almost the same for 1 robot as for 16, so all robots replan at the same time,
every `n_replan` steps. A robot whose episode ends in between waits for the next shared call. Its
waiting steps are marked `info["idle"]` and must not be learned from. Spare workers prepare the
next episodes in the background, because a reset takes over a second.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from forceres.envs.episode import Packet
from forceres.train.reward import step_reward

ARM = 6  # the action's last entry is the gripper


@dataclass
class Running:
    """An episode in progress."""

    worker: object
    seed: int
    packet: Packet
    stream: object  # this episode's VLA noise
    t: int = 0
    chunk: np.ndarray | None = None
    rewards: float = 0.0
    forces: list[float] = field(default_factory=list)
    corrections: list[float] = field(default_factory=list)


class VecResidualVLA(VecEnv):
    def __init__(
        self,
        workers: list,
        n_envs: int,
        vla,
        sensed_size: int,
        cfg: dict,
        task: str,
        first_seed: int,
        max_episodes: int | None = None,
    ) -> None:
        """Workers beyond `n_envs` are spares. Episodes use seeds first_seed, first_seed + 1, ...
        and stop after `max_episodes`, after which robots stay idle."""
        assert len(workers) >= n_envs
        self.workers, self.vla, self.task = workers, vla, task
        self.wrapper, self.reward_cfg = cfg["wrapper"], cfg["reward"]
        self.n_replan, self.max_steps = self.wrapper["n_replan"], self.wrapper["max_steps"]
        self.scale = np.array(self.wrapper["residual_scale"], dtype=np.float32)
        self.first_seed, self.max_episodes = first_seed, max_episodes
        self.episodes_prepared = 0  # counts seeds handed out; set it before reset() to resume
        self.preparing: deque[tuple[object, int]] = deque()
        self.slots: list[Running | None] = [None] * n_envs
        self.clock = 0
        self.started = False
        self.size = sensed_size + 7 + 2
        super().__init__(
            n_envs,
            spaces.Box(-np.inf, np.inf, (self.size,), np.float32),
            spaces.Box(-1.0, 1.0, (ARM,), np.float32),
        )

    # Episodes

    def _prepare(self, worker) -> None:
        if self.max_episodes is not None and self.episodes_prepared >= self.max_episodes:
            return
        seed = self.first_seed + self.episodes_prepared
        self.episodes_prepared += 1
        worker.send("reset", seed)
        self.preparing.append((worker, seed))

    def _fill_slots(self) -> None:
        for i, slot in enumerate(self.slots):
            if slot is None and self.preparing:
                worker, seed = self.preparing.popleft()  # first in, first out: deterministic
                self.slots[i] = Running(worker, seed, worker.recv(), self.vla.noise_stream(seed))

    def _plan(self, episodes: list[Running]) -> None:
        if not episodes:
            return
        inputs = [e.packet.vla_input for e in episodes]
        chunks = self.vla.plan(
            [obs for obs, _ in inputs],
            [text for _, text in inputs],
            self.n_replan,
            [e.stream for e in episodes],
        )
        for e, chunk in zip(episodes, chunks, strict=True):
            e.chunk = np.asarray(chunk, dtype=np.float32)
            e.packet.vla_input = None  # images are no longer needed

    def _observe(self, e: Running) -> np.ndarray:
        phase = e.t % self.n_replan
        clocks = [e.t / self.max_steps, phase / self.n_replan]
        return np.concatenate([e.packet.sensed, e.chunk[phase], clocks]).astype(np.float32)

    def _observations(self) -> np.ndarray:
        obs = np.zeros((self.num_envs, self.size), dtype=np.float32)
        for i, slot in enumerate(self.slots):
            if slot is not None:
                obs[i] = self._observe(slot)
        return obs

    @property
    def live(self) -> np.ndarray:
        """Which rows of the current observation belong to a running episode."""
        return np.array([slot is not None for slot in self.slots])

    # VecEnv interface

    def reset(self) -> np.ndarray:
        if self.started:
            raise RuntimeError("episodes restart by themselves; create a new env to start over")
        self.started = True
        for worker in self.workers:
            self._prepare(worker)
        self._fill_slots()
        self._plan([s for s in self.slots if s is not None])
        return self._observations()

    def executed_action(self, e: Running, correction: np.ndarray) -> np.ndarray:
        action = e.chunk[e.t % self.n_replan].copy()
        action[:ARM] = np.clip(action[:ARM] + self.scale * correction, -1.0, 1.0)
        return action

    def step_async(self, actions: np.ndarray) -> None:
        self.corrections = np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)
        render = (self.clock + 1) % self.n_replan == 0
        for slot, correction in zip(self.slots, self.corrections, strict=True):
            if slot is not None:
                slot.worker.send("step", self.executed_action(slot, correction), render)

    def step_wait(self):
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict] = [{"idle": slot is None} for slot in self.slots]
        self.clock += 1
        finished: list[tuple[int, Running]] = []
        for i, slot in enumerate(self.slots):
            if slot is None:
                continue
            before, slot.packet = slot.packet.progress, slot.worker.recv()
            slot.t += 1
            p, correction = slot.packet, self.corrections[i]
            rewards[i] = step_reward(
                p.success,
                p.progress - before,
                correction,
                p.contact_force,
                self.reward_cfg,
                self.task,
            )
            slot.rewards += float(rewards[i])
            slot.forces.append(p.contact_force)
            slot.corrections.append(float(np.mean(np.abs(correction))))
            if p.success or p.truncated:
                dones[i] = True
                finished.append((i, slot))
                self.slots[i] = None
                self._prepare(slot.worker)

        # A time-out is not a failure state: its last observation is still used for learning, so
        # it needs a VLA action too (D-013).
        plan = [e for _, e in finished if e.packet.truncated and e.packet.vla_input is not None]
        if self.clock % self.n_replan == 0:
            self._fill_slots()
            plan += [s for s in self.slots if s is not None]
        self._plan(plan)
        for i, e in finished:
            infos[i] |= {
                "terminal_observation": self._observe(e),
                "TimeLimit.truncated": e.packet.truncated and not e.packet.success,
                "is_success": e.packet.success,
                "episode": {"r": e.rewards, "l": e.t, "t": 0.0},  # read by the SB3 logger
                "summary": self._summary(e),
            }
        return self._observations(), rewards, dones, infos

    def _summary(self, e: Running) -> dict:
        threshold = self.reward_cfg["force_threshold_n"][self.task]
        return {
            "seed": e.seed,
            "success": int(e.packet.success),
            "steps": e.t,
            "reward": round(e.rewards, 4),
            "peak_step_force_n": round(max(e.forces), 3),
            "mean_force_n": round(float(np.mean(e.forces)), 3),
            "steps_over_threshold": int(np.sum(np.array(e.forces) > threshold)),
            "mean_correction": round(float(np.mean(e.corrections)), 4),
            **e.packet.summary,
        }

    def close(self) -> None:
        for worker in self.workers:
            worker.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
