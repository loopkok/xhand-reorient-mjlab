"""Observation terms shared across M3 (BlindSpinZ) and M4 (Reorient)."""
from __future__ import annotations

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
)

from xhand_reorient.assets.xhand_right_constants import PALM_BODY_NAME

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_DEFAULT_PALM_CFG = SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,))


def _resolve_palm_pose_w(
    env, palm_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    robot: Entity = env.scene[palm_cfg.name]
    body_ids = palm_cfg.body_ids
    if isinstance(body_ids, slice):
        resolved, _ = robot.find_bodies(palm_cfg.body_names)
        palm_id = resolved[0]
    else:
        palm_id = body_ids[0]
    pose = robot.data.body_link_pose_w[:, palm_id]
    return pose[:, :3], pose[:, 3:7]


def joint_pos_limit_normalized(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Joint positions normalized to ``[-1, 1]`` using soft joint limits."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    soft = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    center = 0.5 * (soft[..., 0] + soft[..., 1])
    half = 0.5 * (soft[..., 1] - soft[..., 0])
    return ((q - center) / (half + 1e-6)).clamp(-1.0, 1.0)


def joint_pos_target_error(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Implicit contact/stall proxy: ``norm(q) - norm(q_ema_target)``."""
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    soft = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    center = 0.5 * (soft[..., 0] + soft[..., 1])
    half = 0.5 * (soft[..., 1] - soft[..., 0])
    q_norm = ((q - center) / (half + 1e-6)).clamp(-1.0, 1.0)

    target = env.action_manager.get_term("joint_pos").processed_action[:, asset_cfg.joint_ids]
    t_norm = ((target - center) / (half + 1e-6)).clamp(-1.0, 1.0)
    return q_norm - t_norm


def previous_raw_action(env) -> torch.Tensor:
    """Previous raw policy action ``a_{t-1}`` (12D)."""
    return env.action_manager.prev_action


def fingertip_pos_in_palm(
    env,
    site_cfg: SceneEntityCfg,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
    scale: float = 5.0,
) -> torch.Tensor:
    """5 fingertip site positions expressed in palm local frame (15D)."""
    robot: Entity = env.scene[site_cfg.name]
    palm_pos_w, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    tip_pos_w = robot.data.site_pos_w[:, site_cfg.site_ids, :]  # (N, 5, 3)
    rel = tip_pos_w - palm_pos_w.unsqueeze(1)
    q_b = palm_quat_w.unsqueeze(1).expand(-1, rel.shape[1], -1)
    in_palm = quat_apply_inverse(q_b, rel)
    return (in_palm * scale).flatten(start_dim=1)


def cube_pos_in_palm(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
    scale: float = 5.0,
) -> torch.Tensor:
    """Cube center position in palm frame (3D)."""
    obj: Entity = env.scene[object_cfg.name]
    palm_pos_w, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    return quat_apply_inverse(palm_quat_w, obj.data.root_link_pos_w - palm_pos_w) * scale


def cube_rot_6d_in_palm(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
) -> torch.Tensor:
    """Cube orientation in palm frame as 6D rotation (last 2 rows of 3x3 matrix)."""
    obj: Entity = env.scene[object_cfg.name]
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    q_in_palm = quat_mul(quat_inv(palm_quat_w), obj.data.root_link_quat_w)
    rot = matrix_from_quat(q_in_palm)
    return rot.reshape(*rot.shape[:-2], 9)[..., 3:]


def cube_lin_vel_in_palm(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
) -> torch.Tensor:
    """Cube linear velocity expressed in palm local frame (3D)."""
    obj: Entity = env.scene[object_cfg.name]
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    return quat_apply_inverse(palm_quat_w, obj.data.root_link_lin_vel_w)


def cube_ang_vel_in_palm(
    env,
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
) -> torch.Tensor:
    """Cube angular velocity expressed in palm local frame (3D).

    Note: In ``right_hand_link`` frame, component 0 (+X) is the palm outward normal
    (world +Z when palm-up).
    """
    obj: Entity = env.scene[object_cfg.name]
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    return quat_apply_inverse(palm_quat_w, obj.data.root_link_ang_vel_w)


def palm_rot_6d_w(
    env,
    palm_cfg: SceneEntityCfg = _DEFAULT_PALM_CFG,
) -> torch.Tensor:
    """Palm orientation in world frame as 6D rotation (6D)."""
    _, palm_quat_w = _resolve_palm_pose_w(env, palm_cfg)
    rot = matrix_from_quat(palm_quat_w)
    return rot.reshape(*rot.shape[:-2], 9)[..., 3:]


def dr_params_privileged(
    env,
    robot_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """6D normalized DR parameter summary for privileged critic:
    ``[friction_ratio, cube_mass_ratio, kp_ratio, kv_ratio, frictionloss_ratio, cube_size_ratio]``.
    """
    if env.scene.device == "meta":
        return torch.ones((env.num_envs, 6), device=env.device)

    robot: Entity = env.scene[robot_cfg.name]
    obj: Entity = env.scene[object_cfg.name]
    n = env.num_envs
    env_ids = torch.arange(n, device=env.device, dtype=torch.long)

    r_geom_ids = robot.indexing.geom_ids[robot_cfg.geom_ids].long()
    eg, gg = torch.meshgrid(env_ids, r_geom_ids, indexing="ij")
    cur_fric = env.sim.model.geom_friction[eg, gg, 0]
    def_fric = env.sim.get_default_field("geom_friction")[r_geom_ids, 0]
    fric_ratio = (cur_fric / def_fric.clamp_min(1e-8)).mean(dim=-1, keepdim=True)

    o_body_ids = obj.indexing.body_ids[object_cfg.body_ids].long()
    eb, bb = torch.meshgrid(env_ids, o_body_ids, indexing="ij")
    cur_mass = env.sim.model.body_mass[eb, bb]
    def_mass = env.sim.get_default_field("body_mass")[o_body_ids]
    mass_ratio = (cur_mass / def_mass.clamp_min(1e-8)).mean(dim=-1, keepdim=True)

    r_act_ids = robot.indexing.ctrl_ids[robot_cfg.actuator_ids].long()
    ea, aa = torch.meshgrid(env_ids, r_act_ids, indexing="ij")
    cur_kp = env.sim.model.actuator_gainprm[ea, aa, 0]
    def_kp = env.sim.get_default_field("actuator_gainprm")[r_act_ids, 0]
    kp_ratio = (cur_kp / def_kp.clamp_min(1e-8)).mean(dim=-1, keepdim=True)

    cur_kv = env.sim.model.actuator_biasprm[ea, aa, 2]
    def_kv = env.sim.get_default_field("actuator_biasprm")[r_act_ids, 2]
    kv_ratio = (cur_kv / def_kv.clamp(max=-1e-8)).mean(dim=-1, keepdim=True)

    r_dof_ids = robot.indexing.joint_v_adr[robot_cfg.joint_ids].long()
    ej, jj = torch.meshgrid(env_ids, r_dof_ids, indexing="ij")
    cur_fl = env.sim.model.dof_frictionloss[ej, jj]
    def_fl = env.sim.get_default_field("dof_frictionloss")[r_dof_ids]
    fl_ratio = (cur_fl / def_fl.clamp_min(1e-8)).mean(dim=-1, keepdim=True)

    o_geom_ids = obj.indexing.geom_ids[object_cfg.geom_ids].long()
    eog, ogg = torch.meshgrid(env_ids, o_geom_ids, indexing="ij")
    cur_sz = env.sim.model.geom_size[eog, ogg]
    def_sz = env.sim.get_default_field("geom_size")[o_geom_ids]
    sz_ratio = (cur_sz / def_sz.clamp_min(1e-8)).reshape(n, -1).mean(dim=-1, keepdim=True)

    return torch.cat(
        (fric_ratio, mass_ratio, kp_ratio, kv_ratio, fl_ratio, sz_ratio), dim=-1
    )
