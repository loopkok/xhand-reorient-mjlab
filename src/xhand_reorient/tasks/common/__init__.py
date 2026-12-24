"""Shared MDP components for XHand 1 Right Hand RL tasks."""
from mjlab.envs.mdp import dr as dr
from mjlab.envs.mdp.observations import joint_pos_rel as joint_pos_rel
from mjlab.envs.mdp.observations import joint_vel_rel as joint_vel_rel
from mjlab.envs.mdp.terminations import nan_detection as nan_detection
from mjlab.envs.mdp.terminations import time_out as time_out

from .actions import (
    JointPositionOffsetEMADelayAction,
    JointPositionOffsetEMADelayActionCfg,
    warmup_steps,
)
from .cage import (
    CageEscapePenalty,
    cage_counter_progress,
    cage_drop,
    read_cage_penalty_counter,
)
from .curriculums import (
    adaptive_episode_curriculum,
    get_curriculum_value,
    get_linear_progress,
)
from .events import (
    apply_velocity_disturbance,
    randomize_body_inertia,
    randomize_body_mass_and_inertia,
    randomize_contact_params,
    randomize_geom_size_uniform,
    reset_joints_within_limits_range,
    reset_object_in_palm_frame,
    reset_root_pose_about_world_axes,
)
from .metrics import (
    CumulativeSpinRevolutions,
    FingertipContactCount,
    cage_escape_frequency,
    cube_height_above_palm,
    cube_survival_steps,
    finger_collision_frequency,
    palm_detach_frequency,
    spin_angvel_z,
    torque_saturation_ratio,
)
from .observations import (
    cube_ang_vel_in_palm,
    cube_lin_vel_in_palm,
    cube_pos_in_palm,
    cube_rot_6d_in_palm,
    dr_params_privileged,
    fingertip_pos_in_palm,
    joint_pos_limit_normalized,
    joint_pos_target_error,
    palm_rot_6d_w,
    previous_raw_action,
)
from .rewards import (
    ActionHighFreqPenalty,
    TipSlidePenalty,
    cube_linvel_palm_penalty,
    cube_off_axis_angvel_palm,
    cube_spin_angvel_palm,
    finger_self_collision_penalty,
    hand_pose_penalty,
    palm_detach_reward,
    torque_penalty,
)

__all__ = [
    "ActionHighFreqPenalty",
    "CageEscapePenalty",
    "CumulativeSpinRevolutions",
    "FingertipContactCount",
    "JointPositionOffsetEMADelayAction",
    "JointPositionOffsetEMADelayActionCfg",
    "TipSlidePenalty",
    "adaptive_episode_curriculum",
    "apply_velocity_disturbance",
    "cage_counter_progress",
    "cage_drop",
    "cage_escape_frequency",
    "cube_ang_vel_in_palm",
    "cube_height_above_palm",
    "cube_lin_vel_in_palm",
    "cube_linvel_palm_penalty",
    "cube_off_axis_angvel_palm",
    "cube_pos_in_palm",
    "cube_rot_6d_in_palm",
    "cube_spin_angvel_palm",
    "cube_survival_steps",
    "dr",
    "dr_params_privileged",
    "finger_collision_frequency",
    "finger_self_collision_penalty",
    "fingertip_pos_in_palm",
    "get_curriculum_value",
    "get_linear_progress",
    "hand_pose_penalty",
    "joint_pos_limit_normalized",
    "joint_pos_rel",
    "joint_pos_target_error",
    "joint_vel_rel",
    "nan_detection",
    "palm_detach_frequency",
    "palm_detach_reward",
    "palm_rot_6d_w",
    "previous_raw_action",
    "randomize_body_inertia",
    "randomize_body_mass_and_inertia",
    "randomize_contact_params",
    "randomize_geom_size_uniform",
    "read_cage_penalty_counter",
    "reset_joints_within_limits_range",
    "reset_object_in_palm_frame",
    "reset_root_pose_about_world_axes",
    "spin_angvel_z",
    "time_out",
    "torque_penalty",
    "torque_saturation_ratio",
    "warmup_steps",
]
