"""Reward terms shared across M3 (BlindSpinZ) and M4 (Reorient)."""
from __future__ import annotations

import re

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
from .observations import _resolve_palm_pose_w

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_DEFAULT_PALM_CFG = SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,))


def cube_spin_angvel_palm(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
    spin_axis: int = PALM_NORMAL_AXIS_LOCAL,
    spin_sign: float = PALM_NORMAL_SIGN_LOCAL,
    clip_min: float = -2.0,
    clip_max: float = 2.0,
) -> torch.Tensor:
    """Clipped cube angular velocity around the palm outward normal (rad/s).

    Upper-clipped at ``clip_max`` so the policy cannot reward-hack by flicking the cube
    into the air for a brief angular velocity spike.
    """
    obj: Entity = env.scene[object_cfg.name]
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    omega_palm = quat_apply_inverse(palm_quat_w, obj.data.root_link_ang_vel_w)
    omega_spin = float(spin_sign) * omega_palm[:, int(spin_axis)]
    return torch.clamp(omega_spin, min=float(clip_min), max=float(clip_max))


def cube_off_axis_angvel_palm(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
    spin_axis: int = PALM_NORMAL_AXIS_LOCAL,
    max_sq: float = 25.0,
) -> torch.Tensor:
    """Squared off-axis angular velocity in palm frame (penalizes tumbling/pitching)."""
    obj: Entity = env.scene[object_cfg.name]
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    omega_palm = quat_apply_inverse(palm_quat_w, obj.data.root_link_ang_vel_w)
    other_axes = [i for i in (0, 1, 2) if i != int(spin_axis)]
    off_sq = omega_palm[:, other_axes[0]].square() + omega_palm[:, other_axes[1]].square()
    return torch.clamp(off_sq, max=float(max_sq))


def cube_linvel_palm_penalty(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
    max_sq: float = 4.0,
) -> torch.Tensor:
    """Squared cube linear velocity in palm frame (suppresses bouncing/sliding)."""
    obj: Entity = env.scene[object_cfg.name]
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    v_palm = quat_apply_inverse(palm_quat_w, obj.data.root_link_lin_vel_w)
    return torch.clamp(torch.sum(torch.square(v_palm), dim=-1), max=float(max_sq))


def palm_detach_reward(
    env,
    palm_sensor_cfg: SceneEntityCfg = SceneEntityCfg("palm_object_found"),
    distal_sensor_cfg: SceneEntityCfg = SceneEntityCfg("distal_finger_object_found"),
) -> torch.Tensor:
    """1.0 when cube is supported by distal fingers without resting on the palm."""
    palm_sensor: ContactSensor = env.scene[palm_sensor_cfg.name]
    distal_sensor: ContactSensor = env.scene[distal_sensor_cfg.name]
    if palm_sensor.data.found is None or distal_sensor.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)
    palm_found = (palm_sensor.data.found > 0).any(dim=-1)
    distal_found = (distal_sensor.data.found > 0).any(dim=-1)
    return (~palm_found & distal_found).float()


def torque_penalty(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Sum of squared normalized actuator torques (normalized by per-env forcerange)."""
    robot: Entity = env.scene[asset_cfg.name]
    torques = robot.data.actuator_force[:, asset_cfg.actuator_ids]
    ctrl_ids = robot.indexing.ctrl_ids[asset_cfg.actuator_ids]
    limits = env.sim.model.actuator_forcerange[:, ctrl_ids, :].abs().amax(dim=-1).clamp_min(1e-3)
    return torch.sum(torch.square(torques / limits), dim=-1)


def finger_self_collision_penalty(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_collision"),
) -> torch.Tensor:
    """Count of active self-collision pairs among finger geoms."""
    sensor: ContactSensor = env.scene[sensor_cfg.name]
    if sensor.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum((sensor.data.found > 0).float(), dim=-1)


def hand_pose_penalty(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Squared joint angle deviation from default cradling cage pose."""
    robot: Entity = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    q_def = robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(q - q_def), dim=-1)


class ActionHighFreqPenalty(ManagerTermBase):
    """Squared second-order finite difference (Jerk) of EMA-smoothed joint target."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        self._c1: torch.Tensor | None = None
        self._c2: torch.Tensor | None = None
        self._age: torch.Tensor | None = None

    def reset(self, env_ids=None) -> None:
        if self._c1 is None:
            return
        if env_ids is None:
            self._c1.zero_()
            self._c2.zero_()
            self._age.zero_()
        else:
            self._c1[env_ids] = 0.0
            self._c2[env_ids] = 0.0
            self._age[env_ids] = 0

    def __call__(self, env) -> torch.Tensor:
        c = env.action_manager.get_term("joint_pos").processed_action
        if self._c1 is None:
            self._c1 = torch.zeros_like(c)
            self._c2 = torch.zeros_like(c)
            self._age = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
        jerk = c - 2.0 * self._c1 + self._c2
        pen = torch.sum(torch.square(jerk), dim=-1)
        pen = torch.where(self._age >= 2, pen, torch.zeros_like(pen))
        self._c2 = self._c1
        self._c1 = c.clone()
        self._age = self._age + 1
        return pen


def build_xhand_fingertip_binding(
    env, robot_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg
) -> tuple[list[int], torch.Tensor]:
    """Bind XHand's 7 tactile pad collision geoms (3 on thumb + 1 each on fingers 2-5)
    onto the 5 ordered fingertip sites ``right_finger[1-5]_tip``.
    """
    robot: Entity = env.scene[robot_cfg.name]
    sensor: ContactSensor = env.scene[sensor_cfg.name]
    if isinstance(robot_cfg.site_ids, slice):
        site_ids = list(range(len(robot.site_names)))[robot_cfg.site_ids]
    else:
        site_ids = list(robot_cfg.site_ids)
    site_names = [robot.site_names[i] for i in site_ids]
    geom_names = list(sensor.primary_names)

    def _finger_tag(name: str) -> str:
        m = re.search(r"finger([1-5])", name)
        if not m:
            raise ValueError(f"Cannot extract finger index from {name!r}")
        return m.group(1)

    site_fingers = [_finger_tag(n) for n in site_names]
    geom_fingers = [_finger_tag(n) for n in geom_names]
    num_slots = int(sensor.cfg.num_slots)
    columns = []
    for f in site_fingers:
        cols = [
            gi * num_slots + slot
            for gi, gf in enumerate(geom_fingers)
            if gf == f
            for slot in range(num_slots)
        ]
        if not cols:
            raise ValueError(f"No contact geom matched finger {f}: geoms={geom_names}")
        columns.append(cols)
    width = max(len(c) for c in columns)
    indices = torch.tensor(
        [c + [c[0]] * (width - len(c)) for c in columns],
        dtype=torch.long,
        device=env.device,
    )
    return site_ids, indices


class TipSlidePenalty(ManagerTermBase):
    """Penalizes relative linear velocity between contacting fingertip pads and the cube."""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        p = cfg.params
        self._robot: Entity = env.scene[p["robot_cfg"].name]
        self._object: Entity = env.scene[p.get("object_cfg", _DEFAULT_OBJECT_CFG).name]
        self._sensor: ContactSensor = env.scene[p["sensor_cfg"].name]
        self._site_ids, self._indices = build_xhand_fingertip_binding(
            env, p["robot_cfg"], p["sensor_cfg"]
        )

    def __call__(self, env, **_kwargs) -> torch.Tensor:
        found = self._sensor.data.found
        if found is None:
            return torch.zeros(env.num_envs, device=env.device)
        in_contact = (found > 0)[:, self._indices].any(dim=-1).float()  # (N, 5)
        tip_vel = self._robot.data.site_lin_vel_w[:, self._site_ids, :]
        obj_vel = self._object.data.root_link_lin_vel_w.unsqueeze(1)
        rel_speed = torch.norm(tip_vel - obj_vel, dim=-1)
        return torch.sum(rel_speed * in_contact, dim=-1)
