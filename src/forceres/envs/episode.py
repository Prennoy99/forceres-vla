"""One simulated robot in its own process: LIBERO, perturbation, sensor models and fusion."""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field

import numpy as np

from forceres.envs.perturbations import Perturbation, sample
from forceres.train.reward import task_progress

TEST_SEED_START = 30_000  # test seeds run to 30149: 50 per training seed (D-034)
N_LAYOUTS = 50  # LIBERO's fixed layouts per task


@dataclass
class Packet:
    """What a worker sends back after a reset or a step."""

    sensed: np.ndarray  # sensed part of the residual observation
    vla_input: tuple[dict, str] | None  # images, robot state and instruction, if rendered
    success: bool = False
    truncated: bool = False
    progress: float = 0.0  # share of the task done, for the reward only
    contact_force: float = 0.0  # true, averaged over the step: for the reward and statistics
    summary: dict = field(default_factory=dict)  # only at the end of an episode


@dataclass(frozen=True)
class EpisodeSpec:
    task: str
    condition: str  # see policies.observation.CONDITIONS
    ranges: dict | None  # perturbation ranges, None for the original physics
    _: KW_ONLY
    nominal_share: float = 0.0  # share of episodes with the original physics, for training
    noise_scale: float = 1.0  # k in the sensor models
    official_layouts: bool = False  # the 50 test layouts, M6 only (D-022)
    match_noise: bool = False  # tell the fusion layer the noise level (D-036)
    cap_object_std: bool = False  # keep the reported uncertainty in the training range (D-036)


def episode_physics(spec: EpisodeSpec, seed: int) -> Perturbation:
    """Depends only on the spec and the seed."""
    nominal = np.random.default_rng([seed, 0xA0]).random() < spec.nominal_share
    return Perturbation() if nominal or not spec.ranges else sample(spec.task, spec.ranges, seed)


def official_layout(spec: EpisodeSpec, seed: int) -> int | None:
    """Which of the 50 official layouts a test seed uses, or None to generate one from the seed.
    Test seeds and official layouts only go together, so neither can slip into other runs."""
    is_test = TEST_SEED_START <= seed < TEST_SEED_START + 3 * N_LAYOUTS
    if is_test != spec.official_layouts:
        raise ValueError(f"seed {seed} does not go with official_layouts={spec.official_layouts}")
    return (seed - TEST_SEED_START) % N_LAYOUTS if is_test else None


class SimulatedEpisode:
    """`reset(seed)` and `step(action, render)`. The seed fixes layout, physics and sensor noise."""

    def __init__(self, spec: EpisodeSpec) -> None:
        from forceres.envs.libero_env import PerturbedLiberoEnv
        from forceres.fusion.layer import load_calibration, load_config, match_noise

        self.spec = spec
        self.env = PerturbedLiberoEnv(spec.task, spec.official_layouts)
        self.fusion_cfg, self.calibration = load_config(), load_calibration()
        self.object_std_cap = self.fusion_cfg["object_std_cap"] if spec.cap_object_std else None
        if spec.match_noise:
            self.fusion_cfg = match_noise(self.fusion_cfg, spec.noise_scale)

    def reset(self, seed: int) -> Packet:
        from forceres.envs.signals import CleanSignalReader
        from forceres.fusion.layer import FusionLayer
        from forceres.policies.observation import SensedObservation
        from forceres.sensors.models import SensorSuite

        spec = self.spec
        layout = official_layout(spec, seed)
        self.physics = episode_physics(spec, seed)
        self.reader = None  # it refers to the old simulator, which can go now
        self.env.render = True
        obs, _ = self.env.reset(seed=seed, perturbation=self.physics, layout=layout)
        self.reader = CleanSignalReader(self.env)
        self.camera, clean = self.reader.camera(), self.reader.read()
        self.sensors = SensorSuite(self.camera, spec.noise_scale)
        self.fusion = FusionLayer(
            spec.task,
            self.camera,
            self.fusion_cfg,
            self.calibration,
            use_force=spec.condition != "fused_no_force",
        )
        self.builder = SensedObservation(spec.condition, self.calibration, self.object_std_cap)
        self.squared_error, self.steps, self.start = 0.0, 0, clean.target
        return Packet(
            self._sense(self.sensors.reset(seed, clean), clean, 0.0),
            (obs, self.env.task_description),
        )

    def step(self, action: np.ndarray, render: bool) -> Packet:
        self.env.render = render
        obs, _, terminated, truncated, info = self.env.step(action)
        clean = self.reader.read()
        sensed = self._sense(self.sensors.step(clean), clean, info["contact_force_last"])
        packet = Packet(
            sensed,
            (obs, self.env.task_description) if render else None,
            success=bool(info["is_success"]),
            truncated=bool(truncated),
            progress=task_progress(self.spec.task, self.start, clean.target),
            contact_force=info["contact_force_mean"],
        )
        if terminated or truncated:
            rmse = float(np.sqrt(self.squared_error / (self.steps)))
            packet.summary = self.physics.as_dict() | {
                "progress": round(packet.progress, 3),
                "tracking_rmse_mm": round(1e3 * rmse, 2),
            }
        return packet

    def _sense(self, frame, clean, contact_force: float) -> np.ndarray:
        fused = self.fusion.step(frame)
        self.frame, self.fused = frame, fused  # for the C++ controller (D-040)
        self.squared_error += float(np.sum((fused.position - clean.target) ** 2))
        self.steps += 1
        truth = None
        if self.spec.condition == "privileged":
            from forceres.policies.observation import Truth

            truth = Truth(clean, contact_force, physics_features(self.spec.task, self.physics))
        return self.builder.build(frame, fused, truth)

    def close(self) -> None:
        self.env.close()


def physics_features(task: str, physics) -> np.ndarray:
    values = {
        "drawer": (np.log(physics.drawer_damping), physics.drawer_friction_n / 50.0),
        "plate": (np.log(physics.plate_mass), np.log(physics.slide_friction)),
        "knob": (np.log(physics.knob_damping), physics.knob_offset_m / 0.02),
    }
    return np.array(values[task])


class LocalWorker:
    """Same interface as ProcessWorker, but runs in this process. For tests."""

    def __init__(self, make_episode: Callable) -> None:
        self.episode, self.reply = make_episode(), None

    def send(self, command: str, *args) -> None:
        assert self.reply is None, "the last reply was not collected"
        self.reply = getattr(self.episode, command)(*args)

    def recv(self) -> Packet:
        reply, self.reply = self.reply, None
        return reply

    def close(self) -> None:
        self.episode.close()


def _serve(pipe, spec: EpisodeSpec) -> None:
    episode = SimulatedEpisode(spec)
    while True:
        try:
            command, args = pipe.recv()
        except EOFError:  # the training process is gone
            break
        pipe.send(getattr(episode, command)(*args))
    episode.close()


class ProcessWorker:
    def __init__(self, spec: EpisodeSpec) -> None:
        os.environ["OMP_NUM_THREADS"] = "1"  # inherited: many workers share the CPU
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(child, spec), daemon=True)
        self.process.start()
        child.close()

    def send(self, command: str, *args) -> None:
        self.pipe.send((command, args))

    def recv(self) -> Packet:
        try:
            return self.pipe.recv()
        except EOFError:
            raise RuntimeError("a simulator worker died; see its error above") from None

    def close(self) -> None:
        # It may be in the middle of a reset, and it holds nothing that needs saving.
        self.process.terminate()
        self.process.join(timeout=10)
