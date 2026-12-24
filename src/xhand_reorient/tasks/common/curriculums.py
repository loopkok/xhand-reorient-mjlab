"""Curriculum helpers shared across XHand RL tasks."""
from __future__ import annotations

import torch
from mjlab.envs.mdp.events import resolve_env_ids


def get_linear_progress(
    env,
    warmup_frac: float = 0.05,
    rampup_frac: float = 0.60,
) -> float:
    max_steps = max(float(getattr(env, "max_common_steps", 1.0)), 1.0)
    step = float(getattr(env, "common_step_counter", 0))
    warmup = float(warmup_frac) * max_steps
    rampup = float(rampup_frac) * max_steps
    if step <= warmup:
        return 0.0
    if step >= rampup:
        return 1.0
    return float((step - warmup) / max(rampup - warmup, 1.0))


def get_curriculum_value(env, term_name: str, default: float = 1.0) -> float:
    attr = f"_{term_name}_curriculum"
    return float(getattr(env, attr, default))


def adaptive_episode_curriculum(
    env,
    env_ids: torch.Tensor | None,
    target_steps: int = 800,
    inc_rate: float = 0.1,
    dec_rate: float = 0.2,
    min_scale: float = 0.05,
    drop_gamma: float = 1.0,
) -> dict[str, float]:
    """Scale disturbance difficulty up as survival approaches ``target_steps``."""
    attr = "_adaptive_episode_curriculum"
    if not hasattr(env, attr):
        setattr(env, attr, float(min_scale))

    env_ids = resolve_env_ids(env, env_ids)
    cur = float(getattr(env, attr))
    if env_ids.numel() == 0:
        return {"value": cur}

    target_steps = max(int(target_steps), 1)
    ep_steps = env.episode_length_buf[env_ids].float()
    progress = torch.clamp(ep_steps / float(target_steps), 0.0, 1.0)
    reached = ep_steps >= float(target_steps)

    terminated = getattr(env.termination_manager, "terminated", None)
    if terminated is None:
        terminated = torch.zeros_like(reached)
    else:
        terminated = terminated[env_ids]
    early_drop = terminated & ~reached

    inc = reached.float() * float(inc_rate)
    pen = early_drop.float() * torch.pow(1.0 - progress, float(drop_gamma)) * float(dec_rate)
    delta = float((inc - pen).sum().item() / float(env.num_envs))
    cur = float(max(min(cur + delta, 1.0), float(min_scale)))
    setattr(env, attr, cur)
    return {
        "value": cur,
        "mean_episode_steps": float(ep_steps.mean().item()),
        "reached_target_frac": float(reached.float().mean().item()),
        "early_drop_frac": float(early_drop.float().mean().item()),
    }
