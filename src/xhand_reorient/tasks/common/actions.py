"""Offset + EMA + M2 Transport-Delay Action Term for XHand 1 Right Hand.

Pipeline per 50 Hz control tick:
  1. Clamp raw policy action ``a_t`` to ``[-1, 1]``.
  2. Map offset around default cage pose:
       ``raw_target = clamp(q_default + action_scale * a_t, soft_low, effective_high)``
     where ``effective_high`` optionally clamps high-resistance joints (e.g. J03 <= 0.20 rad).
  3. Exponential moving average smoothing:
       ``q_ema = ema_alpha * raw_target + (1 - ema_alpha) * q_ema_prev``
  4. Warmup override: for ``episode_length_buf < warmup_steps`` hold ``q_default``.
  5. M2 System-ID RS485 + firmware transport delay ring buffer:
     each env samples ``d ~ UniformInt(delay_steps_range)`` at reset (default ``{1, 2}``
     policy steps = ``20 / 40 ms`` @ 50 Hz; ``(1, 1)`` nominal in play; ``(0, 0)`` for ablation).
     ``processed_action`` exposes instantaneous ``q_ema`` (for ``qpos_error`` & Jerk penalty,
     matching real deploy controller memory), while ``apply_actions()`` writes
     ``delayed_q_ema - encoder_bias`` to the MuJoCo actuators.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg


def warmup_steps(warmup_time_s: float, step_dt: float) -> int:
    """Exact integer count of warmup steps matching deploy side."""
    if step_dt <= 0.0:
        raise ValueError(f"step_dt must be positive, got {step_dt}")
    return max(0, math.ceil(warmup_time_s / step_dt - 1e-9))


class JointPositionOffsetEMADelayAction(JointPositionAction):
    cfg: "JointPositionOffsetEMADelayActionCfg"

    def __init__(self, cfg: "JointPositionOffsetEMADelayActionCfg", env) -> None:
        super().__init__(cfg, env)

        self._action_scale = float(cfg.action_scale)
        self._ema_alpha = float(cfg.ema_alpha)
        self._warmup_steps = warmup_steps(cfg.warmup_time_s, env.step_dt)

        min_d, max_d = int(cfg.delay_steps_range[0]), int(cfg.delay_steps_range[1])
        if min_d < 0 or max_d < min_d:
            raise ValueError(f"Invalid delay_steps_range={cfg.delay_steps_range}")
        self._min_delay = min_d
        self._max_delay = max_d

        self._default_joint_pos = self._entity.data.default_joint_pos[
            :, self._target_ids
        ].clone()

        soft_limits = self._entity.data.soft_joint_pos_limits[:, self._target_ids]
        self._lower_limits = soft_limits[..., 0].clone()
        self._upper_limits = soft_limits[..., 1].clone()

        # Apply optional conservative per-joint upper target clamps (e.g. PIT-009 J03 <= 0.20 rad).
        if cfg.per_joint_upper_overrides:
            if isinstance(self._target_ids, slice):
                target_names = list(self._entity.joint_names[self._target_ids])
            else:
                target_names = [self._entity.joint_names[i] for i in self._target_ids]
            for jname, cap in cfg.per_joint_upper_overrides.items():
                if jname in target_names:
                    col = target_names.index(jname)
                    self._upper_limits[:, col] = torch.minimum(
                        self._upper_limits[:, col],
                        torch.full_like(self._upper_limits[:, col], float(cap)),
                    )

        self._prev_target = self._default_joint_pos.clone()
        self._processed_actions.copy_(self._default_joint_pos)

        # Delay FIFO: index 0 is newest (current tick), index d is d policy steps ago.
        buf_len = self._max_delay + 1
        self._delay_buffer = (
            self._default_joint_pos.unsqueeze(1).repeat(1, buf_len, 1).clone()
        )
        self._env_delay = torch.full(
            (self.num_envs,), self._min_delay, dtype=torch.long, device=self.device
        )
        self._delayed_actions = self._default_joint_pos.clone()
        self._env_idx = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self._sample_delays(self._env_idx)

    def _sample_delays(self, env_ids: torch.Tensor) -> None:
        if self._min_delay == self._max_delay:
            self._env_delay[env_ids] = self._min_delay
        else:
            self._env_delay[env_ids] = torch.randint(
                self._min_delay,
                self._max_delay + 1,
                (env_ids.numel(),),
                dtype=torch.long,
                device=self.device,
            )

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        clamped = torch.clamp(actions, -1.0, 1.0)

        raw_target = self._default_joint_pos + clamped * self._action_scale
        raw_target = torch.clamp(raw_target, self._lower_limits, self._upper_limits)

        smoothed = (
            self._ema_alpha * raw_target + (1.0 - self._ema_alpha) * self._prev_target
        )

        in_warmup = (self._env.episode_length_buf < self._warmup_steps).unsqueeze(-1)
        self._processed_actions = torch.where(
            in_warmup, self._default_joint_pos, smoothed
        )
        self._prev_target = self._processed_actions.clone()

        # Shift FIFO and insert current tick at slot 0.
        if self._max_delay > 0:
            self._delay_buffer[:, 1:, :] = self._delay_buffer[:, :-1, :].clone()
        self._delay_buffer[:, 0, :] = self._processed_actions
        self._delayed_actions = self._delay_buffer[self._env_idx, self._env_delay, :]

    def apply_actions(self) -> None:
        encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
        target = self._delayed_actions - encoder_bias
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)

    @property
    def processed_action(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def delayed_action(self) -> torch.Tensor:
        return self._delayed_actions

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            ids = self._env_idx
        else:
            ids = env_ids.long()
        if ids.numel() == 0:
            return
        self._prev_target[ids] = self._default_joint_pos[ids]
        self._processed_actions[ids] = self._default_joint_pos[ids]
        self._delay_buffer[ids] = self._default_joint_pos[ids].unsqueeze(1)
        self._delayed_actions[ids] = self._default_joint_pos[ids]
        self._sample_delays(ids)


@dataclass(kw_only=True)
class JointPositionOffsetEMADelayActionCfg(JointPositionActionCfg):
    """Configuration for offset + EMA + M2 transport-delay action with warmup."""

    action_scale: float = 0.5
    ema_alpha: float = 0.3
    warmup_time_s: float = 0.4
    delay_steps_range: tuple[int, int] = (1, 2)
    per_joint_upper_overrides: dict[str, float] = field(default_factory=dict)

    def build(self, env) -> JointPositionOffsetEMADelayAction:
        return JointPositionOffsetEMADelayAction(self, env)
