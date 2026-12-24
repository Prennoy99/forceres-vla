"""The frozen base policy: batched SmolVLA action chunks in the environment's action space."""

from __future__ import annotations

import time

import numpy as np

CHECKPOINT = "lerobot/smolvla_libero"  # D-021
REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
RENAME = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def stack_observations(observations: list[dict]) -> dict:
    """List of nested per-environment observations -> one nested batch."""
    first = observations[0]
    return {
        k: stack_observations([o[k] for o in observations])
        if isinstance(first[k], dict)
        else np.stack([o[k] for o in observations])
        for k in first
    }


class BaseVLA:
    """`plan` returns the next `n_replan` actions for each environment in the batch."""

    def __init__(self, device: str = "cuda") -> None:
        from huggingface_hub import snapshot_download
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies.factory import make_policy, make_pre_post_processors

        path = snapshot_download(CHECKPOINT, revision=REVISION)
        env_cfg = LiberoEnvConfig(task="libero_goal")
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path, cfg.device = path, device
        self.policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map=RENAME).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=path,
            preprocessor_overrides={
                "device_processor": {"device": device},
                "rename_observations_processor": {"rename_map": RENAME},
            },
        )
        self.env_pre, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
        self.device = device
        self.last_plan_s = 0.0

    def noise_stream(self, seed: int):
        """One episode's own noise, so its actions do not depend on what else is in the batch."""
        import torch

        return torch.Generator(self.device).manual_seed(seed)

    def plan(
        self, observations: list[dict], instructions: list[str], n_replan: int, streams=None
    ) -> np.ndarray:
        """Shape (batch, n_replan, 7). `streams` has one `noise_stream` per observation."""
        import torch
        from lerobot.envs.utils import preprocess_observation

        start = time.perf_counter()
        obs = preprocess_observation(stack_observations(observations))
        obs["task"] = list(instructions)
        noise = None
        if streams is not None:
            shape = (1, self.policy.config.chunk_size, self.policy.config.max_action_dim)
            noise = torch.cat(
                [torch.randn(shape, generator=g, device=self.device) for g in streams]
            )
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.pre(self.env_pre(obs)), noise=noise)
            steps = [self.post(chunk[:, i]).to("cpu").numpy() for i in range(n_replan)]
        self.last_plan_s = time.perf_counter() - start  # includes the copy back, so GPU is done
        return np.stack(steps, axis=1)
