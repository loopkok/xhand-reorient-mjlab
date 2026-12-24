"""Dynamic palm-frame AABB cage penalty & drop termination for XHand 1 Right Hand.

Computes a tight axis-aligned bounding box in ``right_hand_link`` local frame spanning all
hand bodies (palm + 5 fingers) with a lateral ``margin`` and a palm-normal ``up_margin``.
If the cube center leaves this dynamic cage, an escalating counter increments every tick
and fires ``cage_drop`` termination once ``counter >= max_outside_steps``.
"""
from __future__ import annotations

import torch
from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from xhand_reorient.assets.xhand_right_constants import (
    CAGE_BODY_NAMES,
    PALM_NORMAL_AXIS_LOCAL,
    PALM_NORMAL_SIGN_LOCAL,
)

_CAGE_COUNTER_ATTR = "_xhand_cage_penalty_counter"
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot", body_names=CAGE_BODY_NAMES, preserve_order=True)


def _compute_cage_bounds_in_palm(
    hand_in_palm: torch.Tensor,
    margin: float,
    up_margin: float,
    up_axis: int = PALM_NORMAL_AXIS_LOCAL,
    up_sign: float = PALM_NORMAL_SIGN_LOCAL,
) -> tuple[torch.Tensor, torch.Tensor]:
    lo = hand_in_palm.min(dim=1).values - margin
    hi = hand_in_palm.max(dim=1).values + margin
    if up_sign >= 0.0:
        hi[:, up_axis] = hand_in_palm[:, :, up_axis].max(dim=1).values + up_margin
    else:
        lo[:, up_axis] = hand_in_palm[:, :, up_axis].min(dim=1).values - up_margin
    return lo, hi


def compute_cage_escape_dist(
    env,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
    margin: float = 0.015,
    up_margin: float = 0.035,
    up_axis: int = PALM_NORMAL_AXIS_LOCAL,
    up_sign: float = PALM_NORMAL_SIGN_LOCAL,
) -> torch.Tensor:
    obj: Entity = env.scene[object_cfg.name]
    robot: Entity = env.scene[robot_cfg.name]

    hand_ids = robot_cfg.body_ids
    if isinstance(hand_ids, slice):
        palm_id = list(range(len(robot.body_names)))[hand_ids][0]
    else:
        palm_id = hand_ids[0]
    palm_pos = robot.data.body_link_pose_w[:, palm_id, :3]
    palm_quat = robot.data.body_link_pose_w[:, palm_id, 3:7]

    hand_pos_w = robot.data.body_link_pose_w[:, hand_ids, :3]
    hand_rel = hand_pos_w - palm_pos.unsqueeze(1)
    palm_quat_b = palm_quat.unsqueeze(1).expand(-1, hand_rel.shape[1], -1)
    hand_in_palm = quat_apply_inverse(palm_quat_b, hand_rel)

    cube_rel = obj.data.root_link_pos_w - palm_pos
    cube_in_palm = quat_apply_inverse(palm_quat, cube_rel)

    lo, hi = _compute_cage_bounds_in_palm(
        hand_in_palm, margin=margin, up_margin=up_margin, up_axis=up_axis, up_sign=up_sign
    )
    return (torch.relu(lo - cube_in_palm) + torch.relu(cube_in_palm - hi)).sum(dim=-1)


def read_cage_penalty_counter(env) -> torch.Tensor | None:
    return getattr(env, _CAGE_COUNTER_ATTR, None)


class CageEscapePenalty(ManagerTermBase):
    """Escalating penalty while the cube sits outside the dynamic hand AABB cage."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        if cfg.weight == 0.0:
            raise ValueError(
                "CageEscapePenalty weight must be non-zero because cage_drop depends on its counter."
            )
        p = cfg.params
        self._object_cfg: SceneEntityCfg = p.get("object_cfg", _DEFAULT_OBJECT_CFG)
        self._robot_cfg: SceneEntityCfg = p.get("robot_cfg", _DEFAULT_ROBOT_CFG)
        self._margin: float = float(p.get("margin", 0.015))
        self._up_margin: float = float(p.get("up_margin", 0.035))
        self._up_axis: int = int(p.get("up_axis", PALM_NORMAL_AXIS_LOCAL))
        self._up_sign: float = float(p.get("up_sign", PALM_NORMAL_SIGN_LOCAL))
        self._max_outside_steps: int = max(int(p.get("max_outside_steps", 25)), 1)
        self._drop_scale: float = float(p.get("drop_scale", 4.0))
        self._counter_decay_rate: float = float(p.get("counter_decay_rate", 0.5))
        self._max_count: float = float(p.get("max_count", 37.5))
        if self._max_count < self._max_outside_steps:
            raise ValueError(
                f"max_count ({self._max_count}) must be >= max_outside_steps ({self._max_outside_steps})"
            )
        self._counter = torch.zeros(env.num_envs, device=env.device)
        setattr(env, _CAGE_COUNTER_ATTR, self._counter)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._counter.zero_()
        else:
            self._counter[env_ids] = 0.0
        setattr(self._env, _CAGE_COUNTER_ATTR, self._counter)

    def __call__(self, env, **_kwargs) -> torch.Tensor:
        escape_dist = compute_cage_escape_dist(
            env,
            self._object_cfg,
            self._robot_cfg,
            margin=self._margin,
            up_margin=self._up_margin,
            up_axis=self._up_axis,
            up_sign=self._up_sign,
        )
        outside = escape_dist > 0.0
        self._counter = torch.where(
            outside,
            self._counter + 1.0,
            (self._counter - self._counter_decay_rate).clamp(min=0.0),
        ).clamp(max=self._max_count)
        setattr(env, _CAGE_COUNTER_ATTR, self._counter)
        return outside.float() * (self._counter / float(self._max_outside_steps)) * self._drop_scale


def cage_drop(env, max_outside_steps: int = 25) -> torch.Tensor:
    counter = read_cage_penalty_counter(env)
    if counter is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return counter >= float(max_outside_steps)


def cage_counter_progress(env, max_outside_steps: int = 25) -> torch.Tensor:
    counter = read_cage_penalty_counter(env)
    if counter is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    return (counter / float(max(max_outside_steps, 1))).clamp(0.0, 1.0).unsqueeze(-1)
