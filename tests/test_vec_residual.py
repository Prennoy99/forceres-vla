import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from forceres.envs.episode import LocalWorker, Packet  # noqa: E402
from forceres.envs.vec_residual import VecResidualVLA  # noqa: E402

CFG = {
    "wrapper": {"n_replan": 10, "max_steps": 40, "residual_scale": [0.3] * 3 + [0.15] * 3},
    "reward": {
        "success": 1.0,
        "progress": 0.5,
        "residual_penalty": 0.01,
        "force_penalty": 0.1,
        "force_threshold_n": {"drawer": 100.0},
    },
}
SENSED = 3


class ToyEpisode:
    """Lasts 13 + seed % 7 steps and then succeeds; every fourth seed runs into the time limit."""

    def __init__(self, log):
        self.log = log

    def reset(self, seed):
        self.seed, self.t = seed, 0
        self.length = 40 if seed % 4 == 3 else 13 + seed % 7
        return self._packet(True)

    def step(self, action, render):
        self.t += 1
        self.log.append((self.seed, self.t, action.copy(), render))
        return self._packet(render)

    def _packet(self, render):
        over = self.t == self.length
        return Packet(
            sensed=np.array([self.seed, self.t, 1.0], np.float32),
            vla_input=({"seed": self.seed, "t": self.t}, "do it") if render else None,
            success=over and self.length < 40,
            truncated=over and self.length == 40,
            progress=0.1 * min(self.t, 4),
            contact_force=150.0 if self.t == 2 else 0.0,
            summary={"tracking_rmse_mm": 1.0} if over else {},
        )

    def close(self):
        pass


class ToyVLA:
    """Plans step i of a chunk made at time t as the constant (t + i) / 100."""

    def __init__(self):
        self.calls = []

    def noise_stream(self, seed):
        return seed

    def plan(self, observations, instructions, n, streams):
        self.calls.append([o["seed"] for o in observations])
        assert [o["seed"] for o in observations] == list(streams)
        base = np.array([o["t"] for o in observations])[:, None, None]
        return np.broadcast_to((base + np.arange(n)[None, :, None]) / 100, (len(base), n, 7))


def make(n_envs=3, spares=1, **kw):
    log, vla = [], ToyVLA()
    workers = [LocalWorker(lambda: ToyEpisode(log)) for _ in range(n_envs + spares)]
    env = VecResidualVLA(workers, n_envs, vla, SENSED, CFG, "drawer", first_seed=0, **kw)
    return env, vla, log


def run(env, steps, action=0.0):
    history, obs = [], env.reset()
    for _ in range(steps):
        new, r, d, infos = env.step(np.full((env.num_envs, 6), action, np.float32))
        history.append((obs, new, r, d, infos))
        obs = new
    return history


def test_zero_correction_executes_the_vla_plan_exactly():
    env, _, log = make()
    run(env, 60)
    for _, t, action, render in log:
        np.testing.assert_allclose(action, (t - 1) / 100, rtol=1e-6)
        assert render == (t % 10 == 0)  # images exactly when the next step needs a new plan


def test_correction_is_scaled_clipped_and_leaves_the_gripper_alone():
    env, _, log = make()
    run(env, 5, action=1.0)
    _, _, action, _ = log[0]
    np.testing.assert_allclose(action, [0.3] * 3 + [0.15] * 3 + [0.0], atol=1e-6)
    env, vla, log = make()
    vla.plan = lambda o, i, n, s: np.full((len(o), n, 7), 0.9)
    run(env, 1, action=1.0)
    np.testing.assert_allclose(log[0][2], [1.0] * 6 + [0.9], atol=1e-6)


def test_observation_shows_the_action_about_to_be_executed_and_the_clocks():
    env, _, _ = make()
    for obs, _, _, _, infos in run(env, 60):
        for row, info in zip(obs, infos, strict=True):
            if not info["idle"]:
                t = row[1]
                np.testing.assert_allclose(row[SENSED : SENSED + 7], t / 100, atol=1e-6)
                np.testing.assert_allclose(row[-2:], [t / 40, (t % 10) / 10], atol=1e-6)


def test_robots_replan_together_and_wait_idle_until_then():
    env, vla, _ = make()
    history = run(env, 100)
    assert len(vla.calls) == 11  # one at the start, then one every 10 steps
    # Seed 0 succeeds after 13 steps, so slot 0 waits for 7 steps and then runs seed 3.
    idle = [infos[0]["idle"] for *_, infos in history[:30]]
    assert idle == [False] * 13 + [True] * 7 + [False] * 10
    assert history[19][1][0][0] == 3 and history[19][1][0][1] == 0


def test_timeout_is_truncation_and_success_is_not():
    env, _, _ = make()
    seen = {}
    for _, _, _, dones, infos in run(env, 120):
        for done, info in zip(dones, infos, strict=True):
            assert done == ("terminal_observation" in info)
            if done:
                s = info["summary"]
                seen[s["seed"]] = (info["TimeLimit.truncated"], s["success"], s["steps"])
                last = info["terminal_observation"]
                assert last[0] == s["seed"] and last[1] == s["steps"]
                if info["TimeLimit.truncated"]:  # planned from the last image, not left empty
                    np.testing.assert_allclose(last[SENSED], 0.40, atol=1e-6)
    assert seen[0] == (False, 1, 13)
    assert seen[3] == (True, 0, 40)
    assert sorted(seen) == list(range(len(seen)))  # no seed is skipped or repeated


def test_reward_parts():
    env, _, _ = make()
    history = run(env, 20, action=0.5)
    rewards = [r[0] for _, _, r, _, _ in history]
    small = -0.01 * 0.25
    moved = 0.5 * 0.1  # progress in each of the first four steps
    np.testing.assert_allclose(rewards[0], small + moved, atol=1e-6)
    np.testing.assert_allclose(rewards[1], small + moved - 0.1 * 0.5, atol=1e-6)  # 150 of 100 N
    np.testing.assert_allclose(rewards[5], small, atol=1e-6)
    np.testing.assert_allclose(rewards[12], 1.0 + small, atol=1e-6)
    assert rewards[13:] == [0.0] * 7  # idle


def test_episode_limit_and_resume_point():
    env, _, _ = make(max_episodes=5)
    done = [i["summary"]["seed"] for *_, infos in run(env, 100) for i in infos if "summary" in i]
    assert sorted(done) == [0, 1, 2, 3, 4]
    assert not env.live.any() and not env.preparing
    env, _, _ = make()
    env.episodes_prepared = 50
    assert list(env.reset()[:, 0]) == [50, 51, 52]


def test_drawer_progress():
    from forceres.train.reward import task_progress

    start = np.array([0.69, -0.13, 0.10])
    for moved, share in ((0.0, 0.0), (-0.01, 0.0), (0.07, 0.5), (0.2, 1.0)):
        done = task_progress("drawer", start, start + [0.0, moved, 0.0])
        np.testing.assert_allclose(done, share, atol=1e-9)


def test_plate_progress():
    from forceres.train.reward import task_progress

    start = np.array([0.71, -0.02, 0.0])  # typical; the goal square starts at x = 0.65, y = 0.17
    for x, y, share in (
        (0.71, -0.02, 0.0),
        (0.75, -0.10, 0.0),  # pushed away from the goal
        (0.68, 0.075, 0.5),
        (0.64, 0.18, 1.0),  # just inside
        (0.61, 0.21, 1.0),
    ):
        done = task_progress("plate", start, np.array([x, y, 0.0]))
        np.testing.assert_allclose(done, share, atol=1e-9)
    edge = task_progress("plate", start, np.array([0.60, 0.26, 0.0]))
    assert task_progress("plate", start, np.array([0.60, 0.36, 0.0])) < edge < 1.0  # overshoot


def test_evaluation_refuses_mislabelled_physics():
    from forceres.envs.episode import EpisodeSpec
    from forceres.envs.perturbations import Perturbation
    from forceres.scripts.evaluate import check_physics

    normal, stiff = Perturbation().as_dict(), Perturbation(drawer_friction_n=30.0).as_dict()
    check_physics([normal] * 2, nominal=True)
    check_physics([stiff] * 2, nominal=False)
    for rows, nominal in (([normal, stiff], True), ([normal, stiff], False)):
        with pytest.raises(RuntimeError):
            check_physics(rows, nominal)
    with pytest.raises(TypeError):  # optional settings only by name
        EpisodeSpec("drawer", "fused", None, 1.0)


def test_test_seeds_and_official_layouts_only_go_together():
    from forceres.envs.episode import EpisodeSpec, official_layout
    from forceres.scripts.baseline import DEV_SEED_START
    from forceres.scripts.evaluate import first_test_seed

    test = EpisodeSpec("drawer", "fused", None, official_layouts=True)
    other = EpisodeSpec("drawer", "fused", None)
    blocks = [[first_test_seed(s) + i for i in range(50)] for s in range(3)]
    assert sorted(sum(blocks, [])) == list(range(30_000, 30_150))
    for block in blocks:  # every policy meets each official layout once
        assert [official_layout(test, seed) for seed in block] == list(range(50))
    for seed in (30_000, 30_149):
        with pytest.raises(ValueError):
            official_layout(other, seed)
    for seed in (DEV_SEED_START, 20_000, 29_999, 30_150, 1_000_000):
        assert official_layout(other, seed) is None
        with pytest.raises(ValueError):
            official_layout(test, seed)
    with pytest.raises(ValueError):
        first_test_seed(3)
