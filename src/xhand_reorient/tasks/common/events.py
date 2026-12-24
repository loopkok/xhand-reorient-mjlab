"""Reset, disturbance, and Domain Randomization event terms for XHand RL tasks."""
from __future__ import annotations

import math

import torch
from mjlab.entity import Entity
from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
)

from xhand_reorient.assets.xhand_right_constants import (
    DEFAULT_CUBE_SPAWN_IN_PALM,
    PALM_BODY_NAME,
    PALM_CENTER_IN_ROOT,
)
from .curriculums import get_curriculum_value, get_linear_progress
from .math_utils import random_axis_angle_quat, random_quat_uniform

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_OBJECT_CFG = SceneEntityCfg("object")
_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def reset_root_pose_about_world_axes(
    env,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    pivot_in_root: tuple[float, float, float] = PALM_CENTER_IN_ROOT,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
    """Reset mocap hand root with world-frame pitch/roll/yaw about ``pivot_in_root``.

    Pivoting about ``PALM_CENTER_IN_ROOT`` keeps the palm center stationary in world space
    while tilting the hand.
    """
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    if not asset.is_fixed_base or not asset.is_mocap:
        raise ValueError(f"Expected fixed-base mocap entity, got {asset_cfg.name!r}")

    default_state = asset.data.default_root_state[env_ids]
    ranges = torch.tensor(
        [pose_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device
    )
    sampled = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), env.device)
    delta = quat_from_euler_xyz(sampled[:, 3], sampled[:, 4], sampled[:, 5])

    root_pos, root_quat = default_state[:, :3], default_state[:, 3:7]
    pivot = torch.as_tensor(pivot_in_root, device=env.device, dtype=root_pos.dtype)
    center = root_pos + quat_apply(root_quat, pivot.expand_as(root_pos))
    positions = (
        center
        + quat_apply(delta, root_pos - center)
        + sampled[:, :3]
        + env.scene.env_origins[env_ids]
    )
    orientations = quat_mul(delta, root_quat)
    asset.write_mocap_pose_to_sim(
        torch.cat((positions, orientations), dim=-1), env_ids=env_ids
    )


def reset_object_in_palm_frame(
    env,
    env_ids: torch.Tensor | None,
    pos_in_palm: tuple[float, float, float] = DEFAULT_CUBE_SPAWN_IN_PALM,
    pos_noise: float = 0.008,
    rot_mode: str = "yaw_palm",
    object_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,)),
) -> None:
    """Spawn cube relative to the (already tilted) hand root pose so ``t0Pen = 0.00 mm``.

    Args:
        rot_mode: ``"yaw_palm"`` randomizes 360 deg spin around palm normal (M3 BlindSpinZ);
            ``"so3"`` samples uniform SO(3) orientation (M4 Reorient).
    """
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return

    robot: Entity = env.scene[robot_cfg.name]
    obj: Entity = env.scene[object_cfg.name]

    # Read freshly-written mocap pose (which already includes env_origins + pitch DR).
    mocap_pose = env.sim.data.mocap_pos[env_ids, robot.indexing.mocap_id]
    mocap_quat = env.sim.data.mocap_quat[env_ids, robot.indexing.mocap_id]

    offset = torch.as_tensor(
        pos_in_palm, device=env.device, dtype=mocap_pose.dtype
    ).unsqueeze(0).expand(env_ids.numel(), 3)
    if pos_noise > 0.0:
        jitter = (torch.rand_like(offset) * 2.0 - 1.0) * float(pos_noise)
        # Keep palm-normal jitter positive-biased so cube never spawns inside palm surface.
        jitter[:, 0] = jitter[:, 0].abs() * 0.5
        offset = offset + jitter

    cube_pos_w = mocap_pose + quat_apply(mocap_quat, offset)

    if rot_mode == "so3":
        cube_quat_w = random_quat_uniform(env_ids.numel(), env.device)
    elif rot_mode == "yaw_palm":
        # Rotate randomly around palm normal (+X in palm frame), then compose with palm orientation
        # so cube sits flat-faced above the palm at arbitrary initial Z-yaw.
        yaw_q = random_axis_angle_quat(
            env_ids.numel(), (1.0, 0.0, 0.0), (-math.pi, math.pi), env.device
        )
        cube_quat_w = quat_mul(mocap_quat, yaw_q)
    else:
        raise ValueError(f"Unsupported rot_mode={rot_mode!r}")

    zeros_vel = torch.zeros((env_ids.numel(), 6), device=env.device, dtype=cube_pos_w.dtype)
    obj.write_root_link_pose_to_sim(
        torch.cat((cube_pos_w, cube_quat_w), dim=-1), env_ids=env_ids
    )
    obj.write_root_link_velocity_to_sim(zeros_vel, env_ids=env_ids)


def reset_joints_within_limits_range(
    env,
    env_ids: torch.Tensor | None,
    position_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
    """Reset robot joints by additive offset around default cage pose, clamped to soft limits."""
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.default_joint_pos[env_ids].clone()
    qd = torch.zeros_like(q)
    soft = asset.data.soft_joint_pos_limits[env_ids]

    for pattern, (lo_off, hi_off) in position_range.items():
        jids, _ = asset.find_joints(pattern)
        if not jids:
            continue
        delta = torch.empty((env_ids.numel(), len(jids)), device=env.device).uniform_(
            float(lo_off), float(hi_off)
        )
        q[:, jids] = torch.clamp(
            q[:, jids] + delta,
            min=soft[:, jids, 0],
            max=soft[:, jids, 1],
        )
    asset.write_joint_state_to_sim(q, qd, env_ids=env_ids)


def apply_velocity_disturbance(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    min_speed: float = 0.03,
    max_speed: float = 0.10,
    warmup_time_s: float = 3.0,
    warmup_frac: float = 0.05,
    rampup_frac: float = 0.60,
    adaptive_curriculum_term: str = "adaptive_episode",
) -> None:
    """Apply periodic random linear velocity impulse to the cube (curriculum-ramped)."""
    env_ids = resolve_env_ids(env, env_ids)
    if env_ids.numel() == 0:
        return
    ep_time = env.episode_length_buf[env_ids].float() * env.step_dt
    active = env_ids[ep_time >= float(warmup_time_s)]
    if active.numel() == 0:
        return

    lin_prog = get_linear_progress(env, warmup_frac=warmup_frac, rampup_frac=rampup_frac)
    adapt = get_curriculum_value(env, adaptive_curriculum_term, 1.0) if adaptive_curriculum_term else 1.0
    curr_max = float(min_speed) + (float(max_speed) - float(min_speed)) * lin_prog * adapt

    direction = torch.randn((active.numel(), 3), device=env.device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    speed = torch.empty((active.numel(), 1), device=env.device).uniform_(
        float(min_speed), max(float(min_speed), curr_max)
    )
    asset: Entity = env.scene[asset_cfg.name]
    root_vel = asset.data.root_link_vel_w[active].clone()
    root_vel[:, :3] += direction * speed
    asset.write_root_link_velocity_to_sim(root_vel, env_ids=active)


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_body_mass_and_inertia(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    scale_range: tuple[float, float] = (0.5, 1.5),
) -> None:
    env_ids = resolve_env_ids(env, env_ids).long()
    if env_ids.numel() == 0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    body_ids = asset.indexing.body_ids[asset_cfg.body_ids].long()
    def_m = env.sim.get_default_field("body_mass")[body_ids].unsqueeze(0)
    def_i = env.sim.get_default_field("body_inertia")[body_ids].unsqueeze(0)
    scales = torch.empty((env_ids.numel(), body_ids.numel()), device=env.device).uniform_(
        float(scale_range[0]), float(scale_range[1])
    )
    eg, bg = torch.meshgrid(env_ids, body_ids, indexing="ij")
    env.sim.model.body_mass[eg, bg] = def_m * scales
    env.sim.model.body_inertia[eg, bg] = def_i * scales.unsqueeze(-1)


@requires_model_fields("body_inertia", recompute=RecomputeLevel.set_const_0)
def randomize_body_inertia(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    scale_range: tuple[float, float] = (0.5, 1.5),
) -> None:
    env_ids = resolve_env_ids(env, env_ids).long()
    if env_ids.numel() == 0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    body_ids = asset.indexing.body_ids[asset_cfg.body_ids].long()
    def_i = env.sim.get_default_field("body_inertia")[body_ids].unsqueeze(0)
    scales = torch.empty(
        (env_ids.numel(), body_ids.numel(), 3), device=env.device
    ).uniform_(float(scale_range[0]), float(scale_range[1]))
    eg, bg = torch.meshgrid(env_ids, body_ids, indexing="ij")
    env.sim.model.body_inertia[eg, bg] = def_i * scales


@requires_model_fields("geom_solref", "geom_solimp")
def randomize_contact_params(
    env,
    env_ids: torch.Tensor | None,
    robot_cfg: SceneEntityCfg,
    solref_timeconst_range: tuple[float, float] = (1.0, 2.0),
    solref_dampratio_range: tuple[float, float] = (0.8, 1.2),
    solimp_width_range: tuple[float, float] = (1.0, 2.5),
    solimp_dmin_range: tuple[float, float] | None = (0.5, 1.0),
) -> None:
    """Randomize contact solver compliance (soft tactile pads vs hard finger shells)."""
    env_ids = resolve_env_ids(env, env_ids).long()
    if env_ids.numel() == 0:
        return
    asset: Entity = env.scene[robot_cfg.name]
    geom_ids = asset.indexing.geom_ids[robot_cfg.geom_ids].long()
    def_ref = env.sim.get_default_field("geom_solref")[geom_ids]
    def_imp = env.sim.get_default_field("geom_solimp")[geom_ids]
    eg, gg = torch.meshgrid(env_ids, geom_ids, indexing="ij")

    tc = torch.empty((env_ids.numel(), 1), device=env.device).uniform_(*solref_timeconst_range)
    dr = torch.empty((env_ids.numel(), 1), device=env.device).uniform_(*solref_dampratio_range)
    wd = torch.empty((env_ids.numel(), 1), device=env.device).uniform_(*solimp_width_range)
    env.sim.model.geom_solref[eg, gg, 0] = def_ref[:, 0].unsqueeze(0) * tc
    env.sim.model.geom_solref[eg, gg, 1] = def_ref[:, 1].unsqueeze(0) * dr
    env.sim.model.geom_solimp[eg, gg, 2] = def_imp[:, 2].unsqueeze(0) * wd
    if solimp_dmin_range is not None:
        dm = torch.empty((env_ids.numel(), 1), device=env.device).uniform_(*solimp_dmin_range)
        env.sim.model.geom_solimp[eg, gg, 0] = def_imp[:, 0].unsqueeze(0) * dm


@requires_model_fields("geom_size", "geom_rbound", "geom_aabb")
def randomize_geom_size_uniform(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_OBJECT_CFG,
    scale_range: tuple[float, float] = (0.90, 1.10),
) -> None:
    """Uniformly scale primitive geoms (box/capsule) and recompute broadphase bounds."""
    env_ids = resolve_env_ids(env, env_ids).long()
    if env_ids.numel() == 0:
        return
    asset: Entity = env.scene[asset_cfg.name]
    geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids].long()
    def_sz = env.sim.get_default_field("geom_size")[geom_ids]
    scales = torch.empty((env_ids.numel(), 1, 1), device=env.device).uniform_(
        float(scale_range[0]), float(scale_range[1])
    )
    eg, gg = torch.meshgrid(env_ids, geom_ids, indexing="ij")
    env.sim.model.geom_size[eg, gg] = def_sz.unsqueeze(0) * scales
    _recompute_geom_bounds(env, env_ids.int(), asset_cfg)
