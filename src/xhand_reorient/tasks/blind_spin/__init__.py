"""Register M3 BlindSpinZ baseline (EXP-001) and controlled ablation tasks (EXP-002..005)."""
from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task

from xhand_reorient.rl import XHandOnPolicyRunner
from .env_cfg import make_blind_spin_env_cfg
from .rl_cfg import xhand_blind_spin_ppo_runner_cfg

# EXP-001: M3 Baseline (36D GRU + M2 20ms delay DR + M2 friction/PD DR + Jerk reg)
register_mjlab_task(
    task_id="XHandRight-BlindSpinZ-50Hz",
    env_cfg=make_blind_spin_env_cfg(num_envs=4096),
    play_env_cfg=make_blind_spin_env_cfg(play=True),
    rl_cfg=xhand_blind_spin_ppo_runner_cfg(run_name="EXP001_BlindSpinZ", max_iterations=1000),
    runner_cls=XHandOnPolicyRunner,
)

# EXP-002: Ablation 1 — remove qpos_error from Actor obs (36D -> 24D)
register_mjlab_task(
    task_id="XHandRight-BlindSpinZ-NoQposErr",
    env_cfg=make_blind_spin_env_cfg(num_envs=4096, use_qpos_error=False),
    play_env_cfg=make_blind_spin_env_cfg(play=True, use_qpos_error=False),
    rl_cfg=xhand_blind_spin_ppo_runner_cfg(run_name="EXP002_NoQposErr", max_iterations=1000),
    runner_cls=XHandOnPolicyRunner,
)

# EXP-003: Ablation 2 — disable action_hf (Jerk penalty weight = 0.0)
register_mjlab_task(
    task_id="XHandRight-BlindSpinZ-NoJerk",
    env_cfg=make_blind_spin_env_cfg(num_envs=4096, action_hf_weight=0.0),
    play_env_cfg=make_blind_spin_env_cfg(play=True, action_hf_weight=0.0),
    rl_cfg=xhand_blind_spin_ppo_runner_cfg(run_name="EXP003_NoJerk", max_iterations=1000),
    runner_cls=XHandOnPolicyRunner,
)

# EXP-004: Ablation 3 — disable M2 20ms delay queue & friction/PD/bias DR
register_mjlab_task(
    task_id="XHandRight-BlindSpinZ-NoDelayFricDR",
    env_cfg=make_blind_spin_env_cfg(num_envs=4096, enable_delay_and_friction_dr=False),
    play_env_cfg=make_blind_spin_env_cfg(play=True, enable_delay_and_friction_dr=False),
    rl_cfg=xhand_blind_spin_ppo_runner_cfg(run_name="EXP004_NoDelayFricDR", max_iterations=1000),
    runner_cls=XHandOnPolicyRunner,
)

# EXP-005a: Ablation 4 — palm_detach = 0.0
register_mjlab_task(
    task_id="XHandRight-BlindSpinZ-NoPalmDetach",
    env_cfg=make_blind_spin_env_cfg(num_envs=4096, palm_detach_weight=0.0),
    play_env_cfg=make_blind_spin_env_cfg(play=True, palm_detach_weight=0.0),
    rl_cfg=xhand_blind_spin_ppo_runner_cfg(run_name="EXP005a_NoPalmDetach", max_iterations=1000),
    runner_cls=XHandOnPolicyRunner,
)
