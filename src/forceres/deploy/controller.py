"""The C++ controller as the policy of a VecResidualVLA, checked against Python at every step."""

from __future__ import annotations

import numpy as np

from forceres.deploy.link import Link, encode_step


class RemoteController:
    """Moves the robot with the remote correction. The Python fusion layer and policy run alongside
    on the same sensor readings, only to compare. Works for one robot at a time."""

    def __init__(self, link: Link, env, episode, policy) -> None:
        assert env.num_envs == 1 and len(env.workers) == 1
        self.link, self.env, self.episode, self.policy = link, env, episode, policy
        self.checks: dict[int, dict] = {}  # by episode seed

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        slot = self.env.slots[0]
        if slot is None:  # between two episodes
            return np.zeros((1, 6), np.float32)
        frame, fused = self.episode.frame, self.episode.fused
        phase = slot.t % self.env.n_replan
        if frame.step != slot.t:
            raise RuntimeError(f"sensor readings of step {frame.step} in step {slot.t}")
        self.link.send(encode_step(frame, slot.chunk[phase], phase))
        reply = self.link.receive()
        if reply is None:
            raise RuntimeError("the bridge closed the connection")
        correction = np.array(reply["correction"], dtype=np.float32)
        if correction.shape != (6,) or not np.isfinite(correction).all():
            raise RuntimeError(f"invalid correction {reply['correction']}")
        check = self.checks.setdefault(
            slot.seed,
            {
                "steps_checked": 0,
                "correction_error": 0.0,
                "position_error_m": 0.0,
                "contact_mismatches": 0,
                "max_compute_us": 0.0,
            },
        )
        check["steps_checked"] += 1
        for name, a, b in (
            ("correction_error", correction, self.policy(obs[0])),
            ("position_error_m", np.array(reply["position"]), fused.position),
        ):
            check[name] = max(check[name], float(np.abs(a - b).max()))
        check["contact_mismatches"] += int(reply["contact"] != bool(fused.contact))
        check["max_compute_us"] = max(check["max_compute_us"], reply["compute_us"])
        return correction[None]
