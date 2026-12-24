"""Physical perturbations for the three tasks (brief, D-007, D-023).

Pure sampling and a small `apply` on a compiled MuJoCo model; no LIBERO import here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

TASKS = {"drawer": 0, "plate": 5, "knob": 7}  # libero_goal task IDs
TASK_NAMES = {v: k for k, v in TASKS.items()}

# Parameters sampled for each task. Multipliers are sampled log-uniformly around x1, absolute
# quantities uniformly from zero.
MULTIPLIERS = {
    "drawer": ("drawer_damping",),
    "plate": ("plate_mass", "slide_friction"),
    "knob": ("knob_damping",),
}
ABSOLUTE = {
    "drawer": ("drawer_friction_n",),
    "plate": (),
    "knob": ("knob_offset_m", "knob_friction_nm"),
}

TRAIN_WIDENING = 1.25  # D-007


@dataclass(frozen=True)
class Perturbation:
    """One episode's physics. The defaults leave the original LIBERO scene unchanged."""

    drawer_damping: float = 1.0  # multiplier
    drawer_friction_n: float = 0.0  # dry friction in N; LIBERO's own value is 0
    plate_mass: float = 1.0  # multiplier
    slide_friction: float = 1.0  # multiplier on plate-on-table sliding friction
    knob_damping: float = 1.0  # multiplier
    knob_friction_nm: float = 0.0  # dry friction torque in Nm; LIBERO's own value is 0
    knob_offset_m: float = 0.0  # distance of the knob from its original place
    knob_angle_rad: float = 0.0  # direction of that offset

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


Ranges = dict[str, tuple[float, float]]


def widen(ranges: Ranges) -> Ranges:
    """Training ranges from evaluation ranges, 25% wider on both sides (D-007)."""
    multipliers = {n for names in MULTIPLIERS.values() for n in names}
    return {
        k: (lo**TRAIN_WIDENING, hi**TRAIN_WIDENING)
        if k in multipliers
        else (lo / TRAIN_WIDENING, hi * TRAIN_WIDENING)
        for k, (lo, hi) in ranges.items()
    }


def sample(task: str, ranges: Ranges, seed: int) -> Perturbation:
    """Draw one episode's perturbation. Depends only on (task, ranges, seed)."""
    rng = np.random.default_rng([seed, TASKS[task], 0x5EED])
    values: dict[str, float] = {}
    for name in MULTIPLIERS[task]:
        lo, hi = ranges[name]
        values[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    for name in ABSOLUTE[task]:
        lo, hi = ranges[name]
        values[name] = float(rng.uniform(lo, hi))
    if task == "knob":
        values["knob_angle_rad"] = float(rng.uniform(0.0, 2.0 * np.pi))
    return Perturbation(**values)


def apply(model, p: Perturbation) -> None:
    """Write the perturbation into a freshly compiled MjModel. Call once per model."""
    import mujoco

    drawer = model.joint("wooden_cabinet_1_middle_level").dofadr[0]
    model.dof_damping[drawer] *= p.drawer_damping
    model.dof_frictionloss[drawer] += p.drawer_friction_n

    plate = model.body("plate_1_main").id
    model.body_mass[plate] *= p.plate_mass
    model.body_inertia[plate] *= p.plate_mass
    # MuJoCo uses the larger friction of the two geoms in contact, so both have to change.
    plate_geoms = np.flatnonzero(model.geom_bodyid == plate)
    model.geom_friction[plate_geoms, 0] *= p.slide_friction
    model.geom_friction[model.geom("table_collision").id, 0] *= p.slide_friction

    knob = model.joint("flat_stove_1_button")
    model.dof_damping[knob.dofadr[0]] *= p.knob_damping
    model.dof_frictionloss[knob.dofadr[0]] += p.knob_friction_nm
    direction = np.array([np.cos(p.knob_angle_rad), np.sin(p.knob_angle_rad)])
    knob_body = model.jnt_bodyid[knob.id]
    model.body_pos[knob_body, :2] += p.knob_offset_m * direction
    if p.knob_offset_m > 0:
        _let_knob_overlap_stove(model, knob_body)

    # Refresh quantities derived from mass and position, using scratch data.
    mujoco.mj_setConst(model, mujoco.MjData(model))


def _let_knob_overlap_stove(model, knob_body: int) -> None:
    """Stop knob-stove collisions: a shifted knob can start inside the burner, and the solver then
    throws them apart with huge forces. Both still collide with the gripper and other objects.

    Two geoms collide if either one's contype matches the other's conaffinity. Everything else
    uses 1/1, so contypes 2 and 4 still meet it through the other geom's contype.
    """
    names = [model.body(b).name for b in range(model.nbody)]
    stove = [b for b, n in enumerate(names) if n.startswith("flat_stove_1") and b != knob_body]
    solid = (model.geom_contype | model.geom_conaffinity) > 0
    model.geom_contype[solid & (model.geom_bodyid == knob_body)] = 2
    model.geom_contype[solid & np.isin(model.geom_bodyid, stove)] = 4
