"""On-policy runner extension for XHand RL tasks.

Sets ``env.unwrapped.max_common_steps`` so step-progress curricula (disturbance ramp,
etc.) know the total horizon across both fresh and resumed training runs.
"""
from __future__ import annotations

from mjlab.rl import MjlabOnPolicyRunner


class XHandOnPolicyRunner(MjlabOnPolicyRunner):
    def __init__(
        self,
        env,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        env.unwrapped.max_common_steps = (
            int(train_cfg["max_iterations"]) * int(train_cfg["num_steps_per_env"])
        )
        super().__init__(env, train_cfg, log_dir, device)

    def learn(
        self,
        num_learning_iterations: int,
        init_at_random_ep_len: bool = False,
    ) -> None:
        total_iterations = self.current_learning_iteration + num_learning_iterations
        self.env.unwrapped.max_common_steps = (
            int(total_iterations) * int(self.cfg["num_steps_per_env"])
        )
        super().learn(num_learning_iterations, init_at_random_ep_len)
