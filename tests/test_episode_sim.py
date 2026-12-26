import numpy as np
import pytest

pytestmark = pytest.mark.sim

RANGES = {"drawer_damping": [0.5, 4.0], "drawer_friction_n": [20.0, 60.0]}
ACTION = np.array([0.4, -0.2, -0.5, 0.1, 0.0, 0.2, -1.0], np.float32)


@pytest.fixture
def make_episode():
    from forceres.envs.episode import EpisodeSpec, SimulatedEpisode

    episodes = []

    def make(condition):
        episodes.append(SimulatedEpisode(EpisodeSpec("drawer", condition, RANGES)))
        return episodes[-1]

    yield make
    for e in episodes:  # one simulator at a time: each needs over 1 GB
        e.close()


def test_skipping_images_changes_nothing_else(make_episode):
    episode, runs = make_episode("fused"), []
    for always in (True, False):
        episode.reset(7)
        packets = [episode.step(ACTION, always or t % 10 == 0) for t in range(1, 13)]
        runs.append((packets, episode.env._env.env.sim.data.qpos.copy()))
    (full, qpos_full), (sparse, qpos_sparse) = runs
    np.testing.assert_array_equal(qpos_full, qpos_sparse)
    for a, b in zip(full, sparse, strict=True):
        np.testing.assert_array_equal(a.sensed, b.sensed)
    assert [p.vla_input is not None for p in sparse] == [t == 10 for t in range(1, 13)]
    for name, image in full[9].vla_input[0]["pixels"].items():
        np.testing.assert_array_equal(image, sparse[9].vla_input[0]["pixels"][name])
        assert not np.array_equal(image, full[0].vla_input[0]["pixels"][name])


@pytest.mark.parametrize("condition", ["privileged", "raw", "fused_no_force"])
def test_every_condition_runs_in_the_simulator(make_episode, condition):
    from forceres.policies.observation import sensed_size

    episode = make_episode(condition)
    for packet in (episode.reset(8), *(episode.step(ACTION, False) for _ in range(5))):
        assert packet.sensed.shape == (sensed_size(condition),)
        assert np.isfinite(packet.sensed).all() and np.abs(packet.sensed).max() < 300


def test_official_layouts_are_used_and_keep_the_perturbation():
    from forceres.envs.episode import EpisodeSpec, SimulatedEpisode

    episode = SimulatedEpisode(EpisodeSpec("drawer", "fused", RANGES, official_layouts=True))
    try:
        starts = []
        for seed in (30_003, 30_053, 30_004):  # layouts 3, 3 and 4, all used once for D-021
            episode.reset(seed)
            sim = episode.env._env.env.sim
            model = sim.model._model
            free = [int(model.jnt_qposadr[j]) for j in range(model.njnt) if model.jnt_type[j] == 0]
            flat = [a + k for a in free for k in (0, 1)]  # x and y: the objects drop onto the table
            # The first entry of a saved state is the time.
            layouts = np.asarray(episode.env._init_states)[:, 1 : 1 + model.nq][:, flat]
            distance = np.abs(layouts - sim.data.qpos[flat]).max(axis=1)
            assert distance.argmin() == (seed - 30_000) % 50 and distance.min() < 0.01
            drawer = model.joint("wooden_cabinet_1_middle_level").dofadr[0]
            friction = model.dof_frictionloss[drawer]
            assert friction >= episode.physics.drawer_friction_n >= 20.0
            starts.append((sim.data.qpos.copy(), episode.physics.drawer_friction_n))
        assert starts[0][1] != starts[1][1]  # same layout, its own perturbation
        same = np.abs(starts[0][0] - starts[1][0]).max()
        assert same < 0.1 * np.abs(starts[0][0] - starts[2][0]).max()
    finally:
        episode.close()
