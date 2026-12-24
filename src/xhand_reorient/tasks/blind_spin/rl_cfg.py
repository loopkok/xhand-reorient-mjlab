"""PPO + Asymmetric Actor-Critic (1-layer GRU 256 Actor / MLP Critic) config for M3."""
from __future__ import annotations

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def xhand_blind_spin_ppo_runner_cfg(
    run_name: str = "EXP001_BlindSpinZ",
    experiment_name: str = "xhand_blind_spin",
    max_iterations: int = 1000,
) -> RslRlOnPolicyRunnerCfg:
    """50 Hz GRU Actor + Privileged MLP Critic PPO configuration."""
    return RslRlOnPolicyRunnerCfg(
        obs_groups={"actor": ("policy",), "critic": ("critic",)},
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "rsl_rl.modules:HeteroscedasticGaussianDistribution",
                "init_std": 0.45,
                "std_range": (0.10, 0.80),
                "std_type": "scalar",
            },
            rnn_type="gru",
            rnn_hidden_dim=256,
            rnn_num_layers=1,
            class_name="RNNModel",
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            class_name="MLPModel",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=0.5,
            use_clipped_value_loss=False,
            clip_param=0.2,
            entropy_coef=0.0005,
            num_learning_epochs=4,
            num_mini_batches=32,
            learning_rate=3.0e-4,
            schedule="adaptive",
            desired_kl=0.01,
            gamma=0.995,
            lam=0.95,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        logger="tensorboard",
        wandb_project="",
        run_name=run_name,
        save_interval=100,
        num_steps_per_env=48,
        max_iterations=max_iterations,
    )
