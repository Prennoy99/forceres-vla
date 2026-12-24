"""LIBERO-Goal environment with perturbed physics, a time limit and substep contact force."""

from __future__ import annotations

from forceres.envs.headless import configure

configure()  # must run before LIBERO is imported (D-018)

from lerobot.envs.libero import LiberoEnv, _get_suite, get_libero_dummy_action  # noqa: E402

from forceres.envs.contact import ContactForceRecorder  # noqa: E402
from forceres.envs.perturbations import TASKS, Perturbation, apply  # noqa: E402

SUITE = "libero_goal"


class PerturbedLiberoEnv(LiberoEnv):
    """`reset(seed, perturbation)` picks the scene layout by seed and changes the physics.

    official_layouts=False generates a layout from the seed (training and dev).
    official_layouts=True uses LIBERO's 50 fixed layouts, which are for the final test (D-022).
    """

    def __init__(self, task: str, official_layouts: bool = False) -> None:
        super().__init__(
            task_suite=_get_suite(SUITE),
            task_id=TASKS[task],
            task_suite_name=SUITE,
            obs_type="pixels_agent_pos",
            init_states=official_layouts,
        )
        self.task_key = task
        self.contact: ContactForceRecorder | None = None
        self._t = 0

    def reset(self, seed=None, perturbation: Perturbation | None = None, layout: int | None = None):
        if layout is not None:
            self.init_state_id = layout
        # Change the physics before the scene settles, so skip the parent's settling steps.
        settle, self.num_steps_wait = self.num_steps_wait, 0
        try:
            _, info = super().reset(seed=seed)
        finally:
            self.num_steps_wait = settle
        # A hard reset compiles a new model, so nothing carries over from the last episode.
        sim = self._env.env.sim
        apply(sim.model._model, perturbation or Perturbation())
        sim.forward()
        self.contact = ContactForceRecorder(sim)
        for _ in range(settle):
            raw, _, _, _ = self._env.step(get_libero_dummy_action())
        self.contact.drain()
        self._t = 0
        return self._format_raw_obs(raw), info

    def step(self, action):
        obs, reward, terminated, _, info = super().step(action)
        self._t += 1
        force = self.contact.drain()
        info["contact_force_max"] = float(force.max())
        info["contact_force_mean"] = float(force.mean())
        info["contact_force_last"] = float(force[-1])  # when the F/T sensor is read
        truncated = not terminated and self._t >= self._max_episode_steps
        return obs, reward, terminated, truncated, info
