import numpy as np
import pytest

from forceres.envs.perturbations import Perturbation, apply, sample, widen

RANGES = {
    "drawer_damping": (0.5, 4.0),
    "drawer_friction_n": (0.0, 20.0),
    "plate_mass": (0.5, 3.0),
    "slide_friction": (0.5, 2.0),
    "knob_damping": (1.0, 3.0),
    "knob_offset_m": (0.0, 0.02),
    "knob_friction_nm": (0.0, 2.0),
}


@pytest.mark.parametrize("task", ["drawer", "plate", "knob"])
def test_sampling_is_seeded_and_in_range(task):
    draws = [sample(task, RANGES, s) for s in range(300)]
    assert draws[7] == sample(task, RANGES, 7)
    assert len(set(draws)) == 300
    for name, (lo, hi) in RANGES.items():
        values = np.array([getattr(d, name) for d in draws])
        default = getattr(Perturbation(), name)
        if (values == default).all():
            continue  # belongs to another task
        assert lo <= values.min() and values.max() <= hi
        assert values.max() - values.min() > 0.9 * (hi - lo)


def test_each_task_only_changes_its_own_physics():
    d = sample("drawer", RANGES, 0)
    assert (d.plate_mass, d.slide_friction, d.knob_damping, d.knob_offset_m) == (1, 1, 1, 0)


def test_multipliers_are_log_uniform():
    logs = np.log([sample("drawer", RANGES, s).drawer_damping for s in range(4000)])
    assert logs.mean() == pytest.approx(np.log(0.5 * 4.0) / 2, abs=0.05)


def test_training_range_matches_d007():
    wide = widen(RANGES)
    assert wide["drawer_damping"] == pytest.approx((0.42, 5.66), abs=0.01)
    assert wide["plate_mass"] == pytest.approx((0.42, 3.95), abs=0.01)
    assert wide["knob_offset_m"] == pytest.approx((0.0, 0.025))
    assert widen({"drawer_friction_n": (20.0, 60.0)})["drawer_friction_n"] == (16.0, 75.0)


XML = """
<mujoco><worldbody>
  <geom name="table_collision" type="box" size="2 2 .05" pos="0 0 -.05" friction=".6 .005 .0001"/>
  <body name="cabinet" pos="0 1.5 .2">
    <joint name="wooden_cabinet_1_middle_level" type="slide" axis="1 0 0" damping="50"/>
    <geom size=".05" mass="3" contype="0" conaffinity="0"/></body>
  <body name="plate_1_main" pos="0 0 .02"><freejoint name="plate"/>
    <geom type="box" size=".05 .05 .02" mass=".0115" friction=".95 .3 .1"/></body>
  <body name="flat_stove_1_burner" pos="0 -1.4 .2"><geom size=".05"/></body>
  <body name="knob" pos="0 -1.5 .2">
    <joint name="flat_stove_1_button" type="hinge" axis="0 0 1" damping="1"/>
    <geom size=".049" mass="3"/></body>
</worldbody></mujoco>
"""


def _push(p: Perturbation, dof: int, force: float) -> float:
    """Displacement of one degree of freedom after a constant 0.5 s push."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(XML)
    model.opt.gravity[2] = -9.81
    apply(model, p)
    data = mujoco.MjData(model)
    for _ in range(int(0.5 / model.opt.timestep)):
        data.qfrc_applied[dof] = force
        mujoco.mj_step(model, data)
    return float(data.qpos[dof])


@pytest.mark.sim
def test_drawer_perturbations_resist_the_pull():
    free = _push(Perturbation(), 0, 10.0)
    assert _push(Perturbation(drawer_damping=4.0), 0, 10.0) < 0.5 * free
    assert _push(Perturbation(drawer_friction_n=5.0), 0, 10.0) < 0.7 * free
    assert abs(_push(Perturbation(drawer_friction_n=20.0), 0, 10.0)) < 0.05 * free  # sticks


@pytest.mark.sim
def test_table_friction_changes_the_real_contact():
    # Weight 0.113 N: at x1 (mu 0.95) sliding needs 0.107 N, at x0.5 only 0.054 N.
    assert abs(_push(Perturbation(), 1, 0.08)) < 0.005
    assert _push(Perturbation(slide_friction=0.5), 1, 0.08) > 0.05


@pytest.mark.sim
def test_apply_changes_exactly_the_requested_values():
    import mujoco

    base, m = (mujoco.MjModel.from_xml_string(XML) for _ in range(2))
    apply(m, Perturbation())
    for name in ("body_mass", "dof_damping", "dof_frictionloss", "geom_friction", "body_pos"):
        np.testing.assert_array_equal(getattr(m, name), getattr(base, name))
    apply(m, Perturbation(plate_mass=3, knob_offset_m=0.02, knob_angle_rad=np.pi / 2))
    assert m.body("plate_1_main").mass[0] == pytest.approx(0.0345)
    np.testing.assert_allclose(m.body("knob").pos, [0, -1.48, 0.2], atol=1e-12)


@pytest.mark.sim
def test_shifted_knob_ignores_the_stove_but_not_other_things():
    import mujoco

    m = mujoco.MjModel.from_xml_string(XML)
    apply(m, Perturbation(knob_offset_m=0.02, knob_angle_rad=np.pi / 2))  # into the burner
    d = mujoco.MjData(m)
    d.joint("plate").qpos[:3] = [0, -1.44, 0.26]  # rests on both
    mujoco.mj_forward(m, d)
    touching = {frozenset(m.body(m.geom_bodyid[g]).name for g in pair) for pair in d.contact.geom}
    assert frozenset({"knob", "flat_stove_1_burner"}) not in touching
    assert frozenset({"knob", "plate_1_main"}) in touching
    assert frozenset({"flat_stove_1_burner", "plate_1_main"}) in touching


def test_nominal_share_of_training_episodes():
    from forceres.envs.episode import EpisodeSpec, episode_physics

    ranges = {"drawer_damping": [0.5, 4.0], "drawer_friction_n": [20.0, 60.0]}
    mixed = EpisodeSpec("drawer", "fused", ranges, nominal_share=0.2)
    drawn = [episode_physics(mixed, seed) for seed in range(2000)]
    nominal = [p == Perturbation() for p in drawn]
    assert 0.17 < np.mean(nominal) < 0.23
    assert drawn[:50] == [episode_physics(mixed, seed) for seed in range(50)]
    # Switching the share on or off leaves the other episodes as they were.
    plain = [episode_physics(EpisodeSpec("drawer", "fused", ranges), s) for s in range(2000)]
    assert not any(p == Perturbation() for p in plain)
    assert all(a == b for a, b, n in zip(drawn, plain, nominal, strict=True) if not n)
    assert episode_physics(EpisodeSpec("drawer", "fused", None), 3) == Perturbation()
