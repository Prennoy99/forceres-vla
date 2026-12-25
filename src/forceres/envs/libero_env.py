"""LIBERO-Goal environment with perturbed physics, a time limit and substep contact force."""

from __future__ import annotations

import ctypes
import gc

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
        self.render = True  # set to False before a step to skip its camera images
        self._t = 0

    def reset(self, seed=None, perturbation: Perturbation | None = None, layout: int | None = None):
        if layout is not None:
            self.init_state_id = layout
        if self.contact is not None:
            self.contact.release()
            self.contact = None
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
        self._make_rendering_optional()
        _return_freed_memory()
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

    def _make_rendering_optional(self) -> None:
        """While `render` is False the camera observables repeat their last image. They keep
        their own timing, so an image that is rendered is the same as without this."""
        for name, observable in self._env.env._observables.items():
            # A hard reset restores the original sensors, so they are wrapped again each episode.
            if name.endswith("_image") and not hasattr(observable._sensor, "optional"):
                observable.set_sensor(self._optional(observable._sensor, observable.obs))

    def _optional(self, sensor, last):
        def read(cache):
            nonlocal last
            if self.render:
                last = sensor(cache)
            return last

        read.__modality__, read.optional = sensor.__modality__, True
        return read


def _return_freed_memory() -> None:
    """Every reset builds a new simulator of several hundred MB. The C library keeps the memory of
    the old one for itself, which adds up over the 40 workers of two training runs."""
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
