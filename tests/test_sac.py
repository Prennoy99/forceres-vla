import copy

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

import torch  # noqa: E402

from forceres.envs.episode import LocalWorker  # noqa: E402
from forceres.envs.vec_residual import VecResidualVLA  # noqa: E402
from forceres.policies.residual import ResidualPolicy  # noqa: E402
from forceres.train.sac import (  # noqa: E402
    LiveNormalize,
    find_checkpoint,
    load_checkpoint,
    make_model,
    save_checkpoint,
)
from test_vec_residual import CFG, SENSED, ToyEpisode, ToyVLA, make  # noqa: E402

SAC = {
    "warmup_steps": 60,
    "warmup_noise": 0.3,
    "warmup_correlation": 0.9,
    "initial_std": 0.2,
    "policy_starts": 0,
    "policy_learning_rate": 3e-4,
    "ent_learning_rate": 3e-4,
    "anchor": 0.0,
    "base_share": 0.0,
    "learning_rate": 3e-4,
    "buffer_size": 1000,
    "batch_size": 32,
    "gamma": 0.99,
    "tau": 0.005,
    "updates_per_step": 0.3,
    "net_arch": [32, 32],
    "ent_coef": "auto_0.01",
    "target_entropy": -6.0,
}


def model_for_tests(**changes):
    env, _, _ = make()
    return make_model(LiveNormalize(env, norm_reward=False), SAC | changes, seed=0, device="cpu")


def test_policy_starts_as_no_correction():
    model = model_for_tests()
    obs = np.random.default_rng(0).normal(size=(64, SENSED + 9)).astype(np.float32)
    np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], 0.0)
    noisy = np.arctanh(np.concatenate([model.predict(obs)[0] for _ in range(50)]))
    np.testing.assert_allclose(noisy.std(), 0.2, rtol=0.05)


def test_warmup_noise_is_small_and_lasts():
    model = model_for_tests()
    a = np.array([model._sample_action(60, None, 200)[0] for _ in range(200)])
    np.testing.assert_allclose(a.std(), 0.3, rtol=0.05)
    np.testing.assert_allclose(np.mean(a[1:] * a[:-1]) / np.mean(a**2), 0.9, atol=0.02)


def test_buffer_and_statistics_leave_out_waiting_robots():
    model = model_for_tests(warmup_steps=10_000)
    model.learn(300)
    buffer = model.replay_buffer
    assert 0 < buffer.pos == buffer.stored < 300
    obs, new = buffer.observations[: buffer.pos, 0], buffer.next_observations[: buffer.pos, 0]
    for rows in (obs, new):  # rows of a waiting robot would be all zero
        np.testing.assert_allclose(rows[:, 2], 1.0, atol=1e-5)
    np.testing.assert_allclose(obs[:, 0], new[:, 0], atol=1e-4)  # same episode on both sides
    np.testing.assert_allclose(new[:, 1] - obs[:, 1], 1.0, atol=1e-4)  # consecutive steps
    over = buffer.dones[: buffer.pos, 0] == 1
    np.testing.assert_array_equal(buffer.timeouts[: buffer.pos, 0][over] == 1, new[over, 1] > 39.9)
    env = model.get_vec_normalize_env()
    np.testing.assert_allclose(env.obs_rms.mean[2], 1.0, atol=1e-3)


def test_numpy_policy_matches_the_trained_network(tmp_path):
    model = model_for_tests()
    model.learn(200)
    path = tmp_path / "policy.npz"
    ResidualPolicy.from_model(model).save(path)
    raw = model.replay_buffer.observations[:50, 0]
    expected = model.predict(model.get_vec_normalize_env().normalize_obs(raw), deterministic=True)[
        0
    ]
    assert np.abs(expected).max() > 1e-4  # it has learned something other than zero
    np.testing.assert_allclose(ResidualPolicy.load(path)(raw), expected, atol=1e-6)


def fresh_venv():
    workers = [LocalWorker(lambda: ToyEpisode([])) for _ in range(4)]
    return VecResidualVLA(workers, 3, ToyVLA(), SENSED, CFG, "drawer", first_seed=0)


def test_resume_restores_everything_and_continues(tmp_path):
    model = model_for_tests()
    model.learn(200)
    env = model.get_vec_normalize_env()
    save_checkpoint(tmp_path, model, {"episodes_prepared": env.venv.episodes_prepared})
    before = copy.deepcopy(model.policy.state_dict())
    adam = copy.deepcopy(model.actor.optimizer.state_dict()["state"][0]["exp_avg"])
    draw = np.random.random(3), torch.rand(3)  # noqa: NPY002

    venv = fresh_venv()
    loaded, state = load_checkpoint(find_checkpoint(tmp_path), venv, device="cpu")
    venv.episodes_prepared = state["episodes_prepared"]
    for name, value in loaded.policy.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    torch.testing.assert_close(loaded.actor.optimizer.state_dict()["state"][0]["exp_avg"], adam)
    torch.testing.assert_close(loaded.log_ent_coef, model.log_ent_coef)
    np.testing.assert_array_equal(np.random.random(3), draw[0])  # noqa: NPY002
    torch.testing.assert_close(torch.rand(3), draw[1])
    assert loaded.replay_buffer.stored == model.replay_buffer.stored
    np.testing.assert_array_equal(loaded.get_vec_normalize_env().obs_rms.mean, env.obs_rms.mean)

    start, stored = loaded.num_timesteps, loaded.replay_buffer.stored
    loaded.learn(90, reset_num_timesteps=False)
    assert loaded.num_timesteps == start + 90 and loaded.replay_buffer.stored > stored
    new = loaded.replay_buffer.observations[stored : loaded.replay_buffer.pos, 0, 0]
    assert new.min() >= state["episodes_prepared"]  # no seed is used twice


def test_a_kill_while_saving_leaves_a_usable_checkpoint(tmp_path):
    model = model_for_tests()
    model.learn(60)
    save_checkpoint(tmp_path, model, {"episodes_prepared": 1})
    (tmp_path / "new").mkdir()  # killed while writing the next one
    assert find_checkpoint(tmp_path) == tmp_path / "latest"
    (tmp_path / "latest").rename(tmp_path / "previous")  # killed between the renames
    assert find_checkpoint(tmp_path) == tmp_path / "previous"
    save_checkpoint(tmp_path, model, {"episodes_prepared": 2})
    assert (
        load_checkpoint(find_checkpoint(tmp_path), fresh_venv(), "cpu")[1]["episodes_prepared"] == 2
    )


def test_policy_is_frozen_until_the_critic_has_learned():
    model = model_for_tests(policy_starts=150)
    critic = model.critic.q_networks[0][0].weight.detach().clone()
    model.learn(120)
    assert not torch.equal(model.critic.q_networks[0][0].weight, critic)
    assert model.actor.mu.weight.abs().max() == 0 and model.log_ent_coef.exp().item() < 0.0101
    model.learn(90, reset_num_timesteps=False)
    assert model.actor.mu.weight.abs().max() > 0


def test_critic_starts_at_zero():
    model = model_for_tests()
    obs, actions = torch.randn(20, SENSED + 9), torch.rand(20, 6)
    assert all((q == 0).all() for q in model.critic(obs, actions))


def test_critic_layer_norms_are_trained_and_copied_to_the_target():
    model = model_for_tests()
    names = [n for n, m in model.critic.named_modules() if isinstance(m, torch.nn.LayerNorm)]
    assert len(names) == 4  # two hidden layers in each of the two critics
    trained = {id(p) for g in model.critic.optimizer.param_groups for p in g["params"]}
    assert trained == {id(p) for p in model.critic.parameters()}
    for a, b in zip(model.critic.parameters(), model.critic_target.parameters(), strict=True):
        assert torch.equal(a, b)


def test_critic_target_leaves_out_the_entropy_bonus():
    """With constant reward 0 and no success the value stays 0, however narrow the policy is."""
    model = model_for_tests(warmup_steps=150, ent_coef="auto_1.0", learning_rate=3e-3)
    model.learn(150)
    model.replay_buffer.rewards[:] = 0.0
    model.train(400, 64)
    obs = torch.as_tensor(model.replay_buffer.observations[:100, 0])
    with torch.no_grad():
        q = model.critic(obs, torch.zeros(100, 6))[0]
    assert model.log_ent_coef.exp() > 0.5 and q.abs().max() < 0.05


def test_policy_learns_which_way_to_push():
    """Reward for a positive first action: the policy has to move there, and only there."""
    changes = {"warmup_steps": 600, "warmup_correlation": 0.0, "policy_learning_rate": 3e-3}
    model = model_for_tests(**changes, anchor=0.5)
    model.learn(600)
    buffer = model.replay_buffer
    n = buffer.pos
    buffer.rewards[:n, 0], buffer.dones[:n] = buffer.actions[:n, 0, 0], 1.0
    buffer.timeouts[:n] = 0.0
    model.train(400, 128)
    obs = model.get_vec_normalize_env().normalize_obs(buffer.observations[:50, 0])
    action = model.predict(obs, deterministic=True)[0].mean(axis=0)
    assert action[0] > 0.3 and action[0] > 2 * np.abs(action[1:]).max()


def test_some_robots_keep_the_small_corrections():
    model = model_for_tests(warmup_steps=0, warmup_noise=0.01, base_share=0.25)
    model._setup_learn(100)
    model.actor.mu.bias.data.fill_(2.0)  # a policy that pushes hard
    model.num_timesteps, model.n_envs = 1000, 12
    model._last_obs = np.zeros((12, SENSED + 9), np.float32)
    action, stored = model._sample_action(0, None, 12)
    np.testing.assert_array_equal(action, stored)
    assert model.base_robots == 3
    assert np.abs(action[:3]).max() < 0.1 and action[3:].min() > 0.5
