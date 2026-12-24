"""Diagnostic metrics logged to TensorBoard every episode."""
from __future__ import annotations

import math

import torch
from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from xhand_reorient.assets.xhand_right_constants import (
    PALM_BODY_NAME,
    PALM_NORMAL_AXIS_LOCAL,
    PALM_NORMAL_SIGN_LOCAL,
)
from .cage import read_cage_penalty_counter
from .observations import _resolve_palm_pose_w
from .rewards import build_xhand_fingertip_binding

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_DEFAULT_PALM_CFG = SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,))


def spin_angvel_z(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
    spin_axis: int = PALM_NORMAL_AXIS_LOCAL,
    spin_sign: float = PALM_NORMAL_SIGN_LOCAL,
) -> torch.Tensor:
    """Raw (unclipped) cube angular velocity around palm normal (rad/s)."""
    obj: Entity = env.scene[object_cfg.name]
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    omega_palm = quat_apply_inverse(palm_quat_w, obj.data.root_link_ang_vel_w)
    return float(spin_sign) * omega_palm[:, int(spin_axis)]


class CumulativeSpinRevolutions(ManagerTermBase):
    """Cumulative revolutions around palm normal per episode (``integral(omega_z dt) / 2pi``)."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        p = cfg.params
        self._object_cfg = p.get("object_cfg", _DEFAULT_OBJECT_CFG)
        self._palm_cfg = p.get("palm_cfg", _DEFAULT_PALM_CFG)
        self._spin_axis = int(p.get("spin_axis", PALM_NORMAL_AXIS_LOCAL))
        self._spin_sign = float(p.get("spin_sign", PALM_NORMAL_SIGN_LOCAL))
        self._cum_rad = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._cum_rad.zero_()
        else:
            self._cum_rad[env_ids] = 0.0

    def __call__(self, env, **_kwargs) -> torch.Tensor:
        omega = spin_angvel_z(
            env, self._object_cfg, self._palm_cfg, self._spin_axis, self._spin_sign
        )
        self._cum_rad += omega * float(env.step_dt)
        return self._cum_rad / (2.0 * math.pi)


def cube_survival_steps(env) -> torch.Tensor:
    return env.episode_length_buf.float()


def cage_escape_frequency(env) -> torch.Tensor:
    counter = read_cage_penalty_counter(env)
    if counter is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (counter > 0).float()


def torque_saturation_ratio(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    threshold_frac: float = 0.9,
) -> torch.Tensor:
    robot: Entity = env.scene[asset_cfg.name]
    torques = robot.data.actuator_force[:, asset_cfg.actuator_ids]
    ctrl_ids = robot.indexing.ctrl_ids[asset_cfg.actuator_ids]
    limits = env.sim.model.actuator_forcerange[:, ctrl_ids, :].abs().amax(dim=-1)
    return (torques.abs() > float(threshold_frac) * limits).float().mean(dim=-1)


def finger_collision_frequency(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_collision"),
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_cfg.name]
    if sensor.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return ((sensor.data.found > 0).any(dim=-1)).float()


def palm_detach_frequency(
    env,
    palm_sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_found"),
    distal_sensor_cfg: SceneEntityCfg = SceneEntityCfg("distal_finger_object_found"),
) -> torch.Tensor:
    p_s: ContactSensor = env.scene[palm_sensor_cfg.name]
    d_s: ContactSensor = env.scene[distal_sensor_cfg.name]
    if p_s.data.found is None or d_s.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (~(p_s.data.found > 0).any(dim=-1) & (d_s.data.found > 0).any(dim=-1)).float()


class FingertipContactCount(ManagerTermBase):
    """Number of distinct fingers (0..5) whose tactile pad is contacting the cube."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        p = cfg.params
        self._sensor: ContactSensor = env.scene[p["sensor_cfg"].name]
        _, self._indices = build_xhand_fingertip_binding(
            env, p["robot_cfg"], p["sensor_cfg"]
        )

    def __call__(self, env, **_kwargs) -> torch.Tensor:
        found = self._sensor.data.found
        if found is None:
            return torch.zeros(env.num_envs, device=env.device)
        return (found > 0)[:, self._indices].any(dim=-1).float().sum(dim=-1)


def cube_height_above_palm(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
) -> torch.Tensor:
    obj: Entity = env.scene[object_cfg.name]
    palm_pos_w, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    in_palm = quat_apply_inverse(palm_quat_w, obj.data.root_link_pos_w - palm_pos_w)
    return float(PALM_NORMAL_SIGN_LOCAL) * in_palm[:, PALM_NORMAL_AXIS_LOCAL]
