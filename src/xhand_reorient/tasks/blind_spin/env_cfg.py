"""M3 Task v0: XHandRight-BlindSpinZ-50Hz (pure proprioception Z-axis in-hand spin).

Strictly follows Master Document V2.1 §4.1, with M2 System-ID dynamics (kp=130, kd=120,
500 mA, 20 ms delay) and calibrated per-second reward budgets so task spin (+16.0/s max)
cleanly dominates regularization without drop-suicide pathology.
"""
from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, SensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from xhand_reorient.assets.xhand_right_cfg import get_cube_cfg, get_xhand_right_cfg
from xhand_reorient.assets.xhand_right_constants import (
    ACTION_JOINT_UPPER_OVERRIDES,
    ALL_COLLISION_GEOM_PATTERNS,
    ALL_FINGER_CAPSULE_PATTERNS,
    CAGE_BODY_NAMES,
    DEFAULT_CUBE_EDGE_M,
    DEFAULT_CUBE_MASS_KG,
    DEFAULT_CUBE_SPAWN_IN_PALM,
    DISTAL_TIP_BODY_NAMES,
    HARD_FINGER_CAPSULE_PATTERNS,
    PALM_BODY_NAME,
    PALM_CENTER_IN_ROOT,
    PALM_NORMAL_AXIS_LOCAL,
    PALM_NORMAL_SIGN_LOCAL,
    TACTILE_PAD_GEOM_PATTERNS,
    TIP_SITE_NAMES,
)
from xhand_reorient.tasks import common as mdp

_PLAY_DISABLED_EVENTS = frozenset(
    {
        "object_disturbance_force",
        "object_com",
        "object_size",
        "object_mass",
        "robot_friction",
        "robot_geom_size",
        "contact_params_tactile_pads",
        "contact_params_hard_fingers",
        "pd_gains",
        "robot_dof_armature",
        "robot_dof_frictionloss",
        "robot_effort_limits",
        "encoder_bias",
        "robot_link_mass",
        "robot_link_inertia",
    }
)


def _build_sensors() -> tuple[SensorCfg, ...]:
    tip_object_contact = ContactSensorCfg(
        name="tip_object_contact",
        primary=ContactMatch(mode="geom", pattern=TACTILE_PAD_GEOM_PATTERNS, entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="cube_col", entity="object"),
        fields=("found", "force"),
        reduce="mindist",
        num_slots=1,
    )
    palm_object_found = ContactSensorCfg(
        name="palm_object_found",
        primary=ContactMatch(mode="body", pattern=(PALM_BODY_NAME,), entity="robot"),
        secondary=ContactMatch(mode="body", pattern="reorient_cube", entity="object"),
        fields=("found",),
        reduce="mindist",
        num_slots=1,
    )
    distal_finger_object_found = ContactSensorCfg(
        name="distal_finger_object_found",
        primary=ContactMatch(mode="body", pattern=DISTAL_TIP_BODY_NAMES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="reorient_cube", entity="object"),
        fields=("found",),
        reduce="mindist",
        num_slots=1,
    )
    finger_collision = ContactSensorCfg(
        name="finger_collision",
        primary=ContactMatch(mode="geom", pattern=ALL_FINGER_CAPSULE_PATTERNS, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=PALM_BODY_NAME, entity="robot"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=5,
    )
    return (
        tip_object_contact,
        palm_object_found,
        distal_finger_object_found,
        finger_collision,
    )


def _build_observations(
    *,
    use_qpos_error: bool = True,
    max_outside_steps: int = 25,
) -> dict[str, ObservationGroupCfg]:
    palm_cfg = SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,))
    tip_site_cfg = SceneEntityCfg("robot", site_names=TIP_SITE_NAMES, preserve_order=True)

    # Actor policy obs: 36D (or 24D when EXP-002 ablates qpos_error), fed to 1-layer GRU(256).
    policy_terms: dict[str, ObservationTermCfg] = {
        "noisy_joint_angles": ObservationTermCfg(
            func=mdp.joint_pos_limit_normalized,
            noise=Unoise(n_min=-0.04, n_max=0.04),
        ),
    }
    if use_qpos_error:
        policy_terms["qpos_error"] = ObservationTermCfg(
            func=mdp.joint_pos_target_error,
        )
    policy_terms["action_history"] = ObservationTermCfg(
        func=mdp.previous_raw_action,
    )

    # Privileged Critic obs: 103D clean state + cube kinematics + DR ratios.
    critic_terms: dict[str, ObservationTermCfg] = {
        "joint_angles": ObservationTermCfg(func=mdp.joint_pos_limit_normalized),
        "qpos_error": ObservationTermCfg(func=mdp.joint_pos_target_error),
        "action_history": ObservationTermCfg(func=mdp.previous_raw_action),
        "true_joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
        "true_joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
        "fingertip_pos_palm": ObservationTermCfg(
            func=mdp.fingertip_pos_in_palm,
            params={"site_cfg": tip_site_cfg, "palm_cfg": palm_cfg, "scale": 5.0},
        ),
        "cube_pos_palm": ObservationTermCfg(
            func=mdp.cube_pos_in_palm,
            params={"palm_cfg": palm_cfg, "scale": 5.0},
        ),
        "cube_rot_6d_palm": ObservationTermCfg(
            func=mdp.cube_rot_6d_in_palm,
            params={"palm_cfg": palm_cfg},
        ),
        "cube_lin_vel_palm": ObservationTermCfg(
            func=mdp.cube_lin_vel_in_palm,
            params={"palm_cfg": palm_cfg},
        ),
        "cube_ang_vel_palm": ObservationTermCfg(
            func=mdp.cube_ang_vel_in_palm,
            params={"palm_cfg": palm_cfg},
        ),
        "cage_counter": ObservationTermCfg(
            func=mdp.cage_counter_progress,
            params={"max_outside_steps": max_outside_steps},
        ),
        "dr_params": ObservationTermCfg(
            func=mdp.dr_params_privileged,
            params={
                "robot_cfg": SceneEntityCfg(
                    "robot",
                    geom_names=ALL_COLLISION_GEOM_PATTERNS,
                    actuator_names=(".*",),
                    joint_names=(".*",),
                ),
                "object_cfg": SceneEntityCfg(
                    "object",
                    body_names=("reorient_cube",),
                    geom_names=("cube_col",),
                ),
            },
        ),
        "palm_rot_6d": ObservationTermCfg(
            func=mdp.palm_rot_6d_w,
            params={"palm_cfg": palm_cfg},
        ),
    }

    return {
        "policy": ObservationGroupCfg(
            terms=policy_terms,
            concatenate_terms=True,
            enable_corruption=True,
            history_length=1,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=1,
        ),
    }


def _build_actions(
    *,
    delay_steps_range: tuple[int, int] = (1, 2),
) -> dict[str, ActionTermCfg]:
    return {
        "joint_pos": mdp.JointPositionOffsetEMADelayActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            action_scale=0.75,
            ema_alpha=0.3,
            warmup_time_s=0.4,
            delay_steps_range=delay_steps_range,
            per_joint_upper_overrides=dict(ACTION_JOINT_UPPER_OVERRIDES),
        )
    }


def _build_events(
    *,
    enable_delay_and_friction_dr: bool = True,
) -> dict[str, EventTermCfg]:
    events: dict[str, EventTermCfg] = {
        # Order matters: reset hand mocap pose first, then spawn cube relative to tilted palm!
        "reset_robot_pose": EventTermCfg(
            mode="reset",
            func=mdp.reset_root_pose_about_world_axes,
            params={
                "pose_range": {"pitch": (-0.15, 0.10)},
                "pivot_in_root": PALM_CENTER_IN_ROOT,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "reset_robot_joints": EventTermCfg(
            mode="reset",
            func=mdp.reset_joints_within_limits_range,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                # Mild symmetric jitter around fingertip-cup pose keeping t0Pen = 0.00 mm.
                "position_range": {
                    "right_hand_thumb_bend_joint": (-0.06, 0.04),
                    "right_hand_thumb_rota_joint1": (-0.08, 0.04),
                    "right_hand_thumb_rota_joint2": (-0.08, 0.04),
                    "right_hand_index_bend_joint": (-0.02, 0.04),
                    "right_hand_.*_joint1": (-0.08, 0.04),
                    "right_hand_.*_joint2": (-0.08, 0.04),
                },
            },
        ),
        "reset_object_pose": EventTermCfg(
            mode="reset",
            func=mdp.reset_object_in_palm_frame,
            params={
                "pos_in_palm": DEFAULT_CUBE_SPAWN_IN_PALM,
                "pos_noise": 0.008,
                "rot_mode": "yaw_palm",
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,)),
            },
        ),
        # Note: Random velocity kicks (`object_disturbance_force`) are reserved for M4 vision-guided
        # Reorient; in M3 100% blind spin they incentivized a static death-grip over cyclic re-grasping.
        # Startup DR centered on M2 SYSID-003 (kp=130, kd=120, 500 mA) & ADR-007 (58 mm, 60 g).
        "object_com": EventTermCfg(
            mode="startup",
            func=mdp.dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("object", body_names=("reorient_cube",)),
                "operation": "add",
                "ranges": (-0.003, 0.003),
            },
        ),
        "object_size": EventTermCfg(
            mode="startup",
            func=mdp.randomize_geom_size_uniform,
            params={
                "asset_cfg": SceneEntityCfg("object", geom_names=("cube_col", "cube_visual")),
                "scale_range": (0.90, 1.10),
            },
        ),
        "object_mass": EventTermCfg(
            mode="startup",
            func=mdp.randomize_body_mass_and_inertia,
            params={
                "asset_cfg": SceneEntityCfg("object", body_names=("reorient_cube",)),
                "scale_range": (0.50, 1.50),
            },
        ),
        "robot_friction": EventTermCfg(
            mode="startup",
            func=mdp.dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=ALL_COLLISION_GEOM_PATTERNS),
                "operation": "scale",
                "ranges": (0.55, 1.45),
            },
        ),
        "robot_geom_size": EventTermCfg(
            mode="startup",
            func=mdp.randomize_geom_size_uniform,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=ALL_FINGER_CAPSULE_PATTERNS),
                "scale_range": (0.97, 1.03),
            },
        ),
        "contact_params_tactile_pads": EventTermCfg(
            mode="startup",
            func=mdp.randomize_contact_params,
            params={
                "robot_cfg": SceneEntityCfg("robot", geom_names=TACTILE_PAD_GEOM_PATTERNS),
                "solref_timeconst_range": (1.0, 2.0),
                "solref_dampratio_range": (0.8, 1.2),
                "solimp_width_range": (1.0, 3.0),
                "solimp_dmin_range": (0.6, 1.0),
            },
        ),
        "contact_params_hard_fingers": EventTermCfg(
            mode="startup",
            func=mdp.randomize_contact_params,
            params={
                "robot_cfg": SceneEntityCfg("robot", geom_names=HARD_FINGER_CAPSULE_PATTERNS),
                "solref_timeconst_range": (1.0, 1.8),
                "solref_dampratio_range": (0.8, 1.2),
                "solimp_width_range": (1.0, 2.0),
                "solimp_dmin_range": (0.7, 1.0),
            },
        ),
        "pd_gains": EventTermCfg(
            mode="startup",
            func=mdp.dr.pd_gains,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "kp_range": (0.75, 1.35),
                "kd_range": (0.50, 1.80),
                "distribution": "log_uniform",
                "operation": "scale",
            },
        ),
        "robot_dof_armature": EventTermCfg(
            mode="startup",
            func=mdp.dr.dof_armature,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "operation": "scale",
                "ranges": (0.75, 1.30),
            },
        ),
        "robot_dof_frictionloss": EventTermCfg(
            mode="startup",
            func=mdp.dr.dof_frictionloss,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "operation": "scale",
                "ranges": (0.50, 1.80),
            },
        ),
        "robot_effort_limits": EventTermCfg(
            mode="startup",
            func=mdp.dr.effort_limits,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "effort_limit_range": (0.80, 1.10),
                "operation": "scale",
            },
        ),
        "encoder_bias": EventTermCfg(
            mode="startup",
            func=mdp.dr.encoder_bias,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "bias_range": (-0.02, 0.02),
            },
        ),
        "robot_link_mass": EventTermCfg(
            mode="startup",
            func=mdp.dr.body_mass,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "operation": "scale",
                "ranges": (0.60, 1.40),
            },
        ),
        "robot_link_inertia": EventTermCfg(
            mode="startup",
            func=mdp.randomize_body_inertia,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "scale_range": (0.60, 1.40),
            },
        ),
    }

    if not enable_delay_and_friction_dr:
        # EXP-004 ablation: remove M2 friction/actuator/surface-friction DR to test Sim2Sim gap.
        for k in (
            "robot_friction",
            "robot_dof_frictionloss",
            "pd_gains",
            "robot_effort_limits",
            "encoder_bias",
        ):
            events.pop(k, None)

    return events


def _build_rewards(
    *,
    action_hf_weight: float = -5.0,
    palm_detach_weight: float = 1.0,
    tip_slide_weight: float = 0.0,
    max_outside_steps: int = 25,
) -> dict[str, RewardTermCfg]:
    palm_cfg = SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,))
    cage_robot_cfg = SceneEntityCfg("robot", body_names=CAGE_BODY_NAMES, preserve_order=True)
    tip_site_cfg = SceneEntityCfg("robot", site_names=TIP_SITE_NAMES, preserve_order=True)

    # Calibrated per-second reward budget (EXP-001 v3, PIT-012):
    #   angvel_z @ 2.0 rad/s = +50.0 / s (clipped [-2.0, +2.5] -> up to +62.5 / s = +1250 / ep!)
    #   One full 360-deg revolution (+157) cleanly outweighs drop risk (-52), motivating cyclic
    #   finger release & re-grasp gaits instead of a static fixed-point hold.
    rewards: dict[str, RewardTermCfg] = {
        "angvel_z": RewardTermCfg(
            func=mdp.cube_spin_angvel_palm,
            weight=25.0,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "palm_cfg": palm_cfg,
                "spin_axis": PALM_NORMAL_AXIS_LOCAL,
                "spin_sign": PALM_NORMAL_SIGN_LOCAL,
                "clip_min": -2.0,
                "clip_max": 2.5,
            },
        ),
        "off_axis_angvel": RewardTermCfg(
            func=mdp.cube_off_axis_angvel_palm,
            weight=-0.3,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "palm_cfg": palm_cfg,
                "spin_axis": PALM_NORMAL_AXIS_LOCAL,
                "max_sq": 25.0,
            },
        ),
        "cube_linvel": RewardTermCfg(
            func=mdp.cube_linvel_palm_penalty,
            weight=-4.0,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "palm_cfg": palm_cfg,
                "max_sq": 4.0,
            },
        ),
        "palm_detach": RewardTermCfg(
            func=mdp.palm_detach_reward,
            weight=float(palm_detach_weight),
            params={
                "palm_sensor_cfg": SceneEntityCfg("palm_object_found"),
                "distal_sensor_cfg": SceneEntityCfg("distal_finger_object_found"),
            },
        ),
        "cage_escape": RewardTermCfg(
            func=mdp.CageEscapePenalty,
            weight=-50.0,
            params={
                "object_cfg": SceneEntityCfg("object"),
                "robot_cfg": cage_robot_cfg,
                "margin": 0.015,
                "up_margin": 0.035,
                "up_axis": PALM_NORMAL_AXIS_LOCAL,
                "up_sign": PALM_NORMAL_SIGN_LOCAL,
                "max_outside_steps": max_outside_steps,
                "drop_scale": 4.0,
                "counter_decay_rate": 0.5,
                "max_count": 37.5,
            },
        ),
        "torque": RewardTermCfg(
            func=mdp.torque_penalty,
            weight=-0.3,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",))},
        ),
        "action_hf": RewardTermCfg(
            func=mdp.ActionHighFreqPenalty,
            weight=float(action_hf_weight),
        ),
        "finger_collision": RewardTermCfg(
            func=mdp.finger_self_collision_penalty,
            weight=-0.5,
            params={"sensor_cfg": SceneEntityCfg("finger_collision")},
        ),
        "hand_pose": RewardTermCfg(
            func=mdp.hand_pose_penalty,
            weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "tip_slide": RewardTermCfg(
            func=mdp.TipSlidePenalty,
            weight=float(tip_slide_weight),
            params={
                "robot_cfg": tip_site_cfg,
                "object_cfg": SceneEntityCfg("object"),
                "sensor_cfg": SceneEntityCfg("tip_object_contact"),
            },
        ),
    }
    return rewards


def _build_metrics() -> dict[str, MetricsTermCfg]:
    palm_cfg = SceneEntityCfg("robot", body_names=(PALM_BODY_NAME,))
    tip_site_cfg = SceneEntityCfg("robot", site_names=TIP_SITE_NAMES, preserve_order=True)
    return {
        "spin_angvel_z": MetricsTermCfg(
            func=mdp.spin_angvel_z,
            params={"object_cfg": SceneEntityCfg("object"), "palm_cfg": palm_cfg},
        ),
        "spin_revolutions": MetricsTermCfg(
            func=mdp.CumulativeSpinRevolutions,
            reduce="last",
            params={"object_cfg": SceneEntityCfg("object"), "palm_cfg": palm_cfg},
        ),
        "cube_survival_steps": MetricsTermCfg(
            func=mdp.cube_survival_steps,
            reduce="last",
        ),
        "cage_escape_frequency": MetricsTermCfg(func=mdp.cage_escape_frequency),
        "torque_saturation_ratio": MetricsTermCfg(
            func=mdp.torque_saturation_ratio,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",))},
        ),
        "fingertip_contact_count": MetricsTermCfg(
            func=mdp.FingertipContactCount,
            params={
                "robot_cfg": tip_site_cfg,
                "sensor_cfg": SceneEntityCfg("tip_object_contact"),
            },
        ),
        "palm_detach_frequency": MetricsTermCfg(
            func=mdp.palm_detach_frequency,
            params={
                "palm_sensor_cfg": SceneEntityCfg("palm_object_found"),
                "distal_sensor_cfg": SceneEntityCfg("distal_finger_object_found"),
            },
        ),
        "finger_collision_frequency": MetricsTermCfg(
            func=mdp.finger_collision_frequency,
            params={"sensor_cfg": SceneEntityCfg("finger_collision")},
        ),
        "cube_height_above_palm": MetricsTermCfg(
            func=mdp.cube_height_above_palm,
            params={"object_cfg": SceneEntityCfg("object"), "palm_cfg": palm_cfg},
        ),
    }


def make_blind_spin_env_cfg(
    *,
    play: bool = False,
    num_envs: int = 4096,
    cube_edge_m: float = DEFAULT_CUBE_EDGE_M,
    cube_mass_kg: float = DEFAULT_CUBE_MASS_KG,
    use_qpos_error: bool = True,
    action_hf_weight: float = -5.0,
    enable_delay_and_friction_dr: bool = True,
    palm_detach_weight: float = 1.0,
    tip_slide_weight: float = 0.0,
) -> ManagerBasedRlEnvCfg:
    """Build XHandRight-BlindSpinZ-50Hz ManagerBasedRlEnvCfg."""
    max_outside_steps = 25
    if not enable_delay_and_friction_dr:
        delay_range = (0, 0)
    elif play:
        # Nominal M2 measured delay = 20 ms = 1 step @ 50 Hz
        delay_range = (1, 1)
    else:
        delay_range = (1, 2)

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": get_xhand_right_cfg(),
                "object": get_cube_cfg(edge_m=cube_edge_m, mass_kg=cube_mass_kg),
            },
            num_envs=num_envs,
            env_spacing=0.6,
            extent=0.6,
            sensors=_build_sensors(),
        ),
        observations=_build_observations(
            use_qpos_error=use_qpos_error,
            max_outside_steps=max_outside_steps,
        ),
        actions=_build_actions(delay_steps_range=delay_range),
        events=_build_events(enable_delay_and_friction_dr=enable_delay_and_friction_dr),
        rewards=_build_rewards(
            action_hf_weight=action_hf_weight,
            palm_detach_weight=palm_detach_weight,
            tip_slide_weight=tip_slide_weight,
            max_outside_steps=max_outside_steps,
        ),
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "cage_drop": TerminationTermCfg(
                func=mdp.cage_drop,
                params={"max_outside_steps": max_outside_steps},
            ),
            "nan_guard": TerminationTermCfg(func=mdp.nan_detection),
        },
        curriculum={
            "adaptive_episode": CurriculumTermCfg(
                func=mdp.adaptive_episode_curriculum,
                params={
                    "target_steps": 800,
                    "inc_rate": 0.1,
                    "dec_rate": 0.2,
                    "min_scale": 0.05,
                    "drop_gamma": 1.0,
                },
            ),
        },
        metrics=_build_metrics(),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name=PALM_BODY_NAME,
            distance=0.45,
            elevation=-28.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            nconmax=64,
            njmax=256,
            mujoco=MujocoCfg(
                timestep=0.005,
                integrator="implicitfast",
                iterations=10,
                ls_iterations=20,
            ),
        ),
        decimation=4,  # 200 Hz implicitfast physics / 4 = 50 Hz policy control (PIT-010)
        episode_length_s=20.0,  # 1000 steps @ 50 Hz
    )

    if play:
        cfg.scene.num_envs = 16
        cfg.episode_length_s = 30.0
        cfg.observations["policy"].enable_corruption = False
        cfg.events["reset_robot_pose"].params["pose_range"] = {"pitch": (0.0, 0.0)}
        cfg.events["reset_object_pose"].params["pos_noise"] = 0.0
        for key in _PLAY_DISABLED_EVENTS:
            cfg.events.pop(key, None)
        cfg.curriculum.clear()

    return cfg
