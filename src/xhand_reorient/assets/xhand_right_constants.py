"""Single source of truth for XHand 1 Right Hand (12-DOF) RL & Sim2Real constants.

All joint orders, names, limits, and axes strictly match MORLA:
- `src/robots/nero/xnero_workstation_description/urdf/nero/xhand_nero_description.urdf`
- `src/robots/xhand/morla_xhand_hand/config/xhand1_manual_limits.json`
- `src/robots/xhand/morla_xhand_hand/config/xhand_adapter_right.yaml`
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
XHAND_RIGHT_XML = REPO_ROOT / "assets" / "robots" / "xhand_right" / "model.xml"
CUBE_XML = REPO_ROOT / "assets" / "objects" / "cube" / "cube.xml"

# Canonical 0..11 SDK / ROS2 joint order (NEVER reorder alphabetically!)
HAND_JOINT_NAMES_SHORT: tuple[str, ...] = (
    "thumb_bend_joint",
    "thumb_rota_joint1",
    "thumb_rota_joint2",
    "index_bend_joint",
    "index_joint1",
    "index_joint2",
    "mid_joint1",
    "mid_joint2",
    "ring_joint1",
    "ring_joint2",
    "pinky_joint1",
    "pinky_joint2",
)

HAND_JOINT_NAMES: tuple[str, ...] = tuple(
    f"right_hand_{name}" for name in HAND_JOINT_NAMES_SHORT
)

NUM_JOINTS: int = 12

# Official hardware limits (radians) from XHAND 1 manual v1.3 / xhand1_manual_limits.json
JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = {
    "right_hand_thumb_bend_joint": (0.0, 1.5707963267948966),
    "right_hand_thumb_rota_joint1": (-1.0471975511965976, 1.5707963267948966),
    "right_hand_thumb_rota_joint2": (0.0, 1.5707963267948966),
    "right_hand_index_bend_joint": (-0.08726646259971647, 0.29670597283903605),
    "right_hand_index_joint1": (0.0, 1.9198621771937625),
    "right_hand_index_joint2": (0.0, 1.9198621771937625),
    "right_hand_mid_joint1": (0.0, 1.9198621771937625),
    "right_hand_mid_joint2": (0.0, 1.9198621771937625),
    "right_hand_ring_joint1": (0.0, 1.9198621771937625),
    "right_hand_ring_joint2": (0.0, 1.9198621771937625),
    "right_hand_pinky_joint1": (0.0, 1.9198621771937625),
    "right_hand_pinky_joint2": (0.0, 1.9198621771937625),
}

# M2 System-ID locked real-hardware deployment profile (verified on SN 012R320220260204030,
# SDK 1.4.2, palm FW 1.4.3 @ 50 Hz RS485 — see MORLA XHAND_RIGHT_REORIENT_RL_MASTER.md ADR-009).
# Note: Use these exact scalar gains in MORLA xhand_adapter_right.yaml when deploying M3-M6 policies!
SYSID_HARDWARE_PROFILE: dict[str, int] = {
    "mode": 3,
    "kp": 130,
    "ki": 0,
    "kd": 120,
    "effort_limit_ma": 500,
}

# Measured closed-loop RS485 + firmware transport delay (identical across Profile 1 & Profile 3 fits)
SYSID_TRANSPORT_DELAY_MS: float = 20.0
SYSID_DELAY_POLICY_STEPS_50HZ: int = 1
SYSID_DELAY_PHYSICS_SUBSTEPS_100HZ: int = 2

# M2 System-ID identified per-joint MuJoCo actuator & joint dynamics (Profile 3: kp=130, ki=0, kd=120, 500mA).
# Held-out validation RMSE: 10.56 mrad (500Hz implicitfast) / 11.32 mrad (100Hz Euler mjlab) vs 3.23 mrad HW floor.
# Keys per joint: kp (N·m/rad), kv (N·m·s/rad), armature (kg·m²), damping (N·m·s/rad),
#                 frictionloss (N·m), forcerange (N·m).
SYSID_ACTUATOR_PARAMS: dict[str, dict[str, float]] = {
    "right_hand_thumb_bend_joint":  {"kp": 3.555, "kv": 0.1359, "armature": 0.0019, "damping": 0.005, "frictionloss": 0.0472, "forcerange": 0.636},
    "right_hand_thumb_rota_joint1": {"kp": 9.328, "kv": 0.3304, "armature": 0.0058, "damping": 0.005, "frictionloss": 0.0598, "forcerange": 1.375},
    "right_hand_thumb_rota_joint2": {"kp": 2.376, "kv": 0.0499, "armature": 0.0026, "damping": 0.005, "frictionloss": 0.0145, "forcerange": 0.500},
    "right_hand_index_bend_joint":  {"kp": 2.069, "kv": 0.0392, "armature": 0.0015, "damping": 0.005, "frictionloss": 0.0742, "forcerange": 0.223},
    "right_hand_index_joint1":      {"kp": 8.653, "kv": 0.3118, "armature": 0.0039, "damping": 0.005, "frictionloss": 0.0350, "forcerange": 1.369},
    "right_hand_index_joint2":      {"kp": 1.725, "kv": 0.0329, "armature": 0.0020, "damping": 0.005, "frictionloss": 0.0128, "forcerange": 0.469},
    "right_hand_mid_joint1":        {"kp": 9.255, "kv": 0.3469, "armature": 0.0041, "damping": 0.005, "frictionloss": 0.0270, "forcerange": 1.375},
    "right_hand_mid_joint2":        {"kp": 1.822, "kv": 0.0378, "armature": 0.0020, "damping": 0.005, "frictionloss": 0.0115, "forcerange": 0.500},
    "right_hand_ring_joint1":       {"kp": 9.492, "kv": 0.3564, "armature": 0.0040, "damping": 0.005, "frictionloss": 0.0484, "forcerange": 1.375},
    "right_hand_ring_joint2":       {"kp": 1.739, "kv": 0.0327, "armature": 0.0019, "damping": 0.005, "frictionloss": 0.0134, "forcerange": 0.481},
    "right_hand_pinky_joint1":      {"kp": 8.836, "kv": 0.3376, "armature": 0.0051, "damping": 0.005, "frictionloss": 0.0458, "forcerange": 1.367},
    "right_hand_pinky_joint2":      {"kp": 1.603, "kv": 0.0276, "armature": 0.0019, "damping": 0.005, "frictionloss": 0.0148, "forcerange": 0.494},
}

# Convenience aliases (kept aligned with M2 SysID)
ACTUATOR_GAINS: dict[str, tuple[float, float]] = {
    j: (p["kp"], p["kv"]) for j, p in SYSID_ACTUATOR_PARAMS.items()
}
PROVISIONAL_ACTUATOR_GAINS = ACTUATOR_GAINS

SPEC_FORCE_LIMITS_NM: dict[str, float] = {
    "right_hand_thumb_bend_joint": 1.1,
    "right_hand_thumb_rota_joint1": 1.1,
    "right_hand_thumb_rota_joint2": 0.4,
    "right_hand_index_bend_joint": 0.4,
    "right_hand_index_joint1": 1.1,
    "right_hand_index_joint2": 0.4,
    "right_hand_mid_joint1": 1.1,
    "right_hand_mid_joint2": 0.4,
    "right_hand_ring_joint1": 1.1,
    "right_hand_ring_joint2": 0.4,
    "right_hand_pinky_joint1": 1.1,
    "right_hand_pinky_joint2": 0.4,
}

# Palm-up world pose for standalone desktop stand simulation:
# In right_hand_link local frame: +X = palm outward normal, +Z = wrist->fingers, +Y = pinky->thumb.
# quat=(0, sqrt(2)/2, 0, sqrt(2)/2) maps:
#   local +X (palm normal) -> world +Z (UP)
#   local +Z (fingers)     -> world +X (FORWARD)
#   local +Y (thumb side)  -> world -Y (RIGHT, anatomically accurate right palm-up!)
PALM_UP_ROOT_POS: tuple[float, float, float] = (0.0, 0.0, 0.25)
PALM_UP_ROOT_QUAT: tuple[float, float, float, float] = (
    0.0,
    0.7071067811865476,
    0.0,
    0.7071067811865476,
)
PALM_NORMAL_AXIS_LOCAL: int = 0  # +X in right_hand_link frame
PALM_NORMAL_SIGN_LOCAL: float = 1.0

# Initial cradling "fingertip-cup" joint pose (radians) for palm-up cube manipulation.
# Calibrated in M3 (PIT-011): shallow MCP (joint1) + hooked PIP/DIP (joint2) + opposing thumb
# places all 5 fingertips symmetrically ~53-57 mm from the 58 mm cube center with t0Pen = 0.00 mm
# and immediate multi-finger contact discovery on gentle exploration.
REORIENT_DEFAULT_JOINT_POS: dict[str, float] = {
    "right_hand_thumb_bend_joint": 1.25,
    "right_hand_thumb_rota_joint1": 0.35,
    "right_hand_thumb_rota_joint2": 0.35,
    "right_hand_index_bend_joint": 0.05,
    "right_hand_index_joint1": 0.62,
    "right_hand_index_joint2": 0.75,
    "right_hand_mid_joint1": 0.58,
    "right_hand_mid_joint2": 0.72,
    "right_hand_ring_joint1": 0.62,
    "right_hand_ring_joint2": 0.75,
    "right_hand_pinky_joint1": 0.70,
    "right_hand_pinky_joint2": 0.80,
}

# Cube initial spawn centered inside the 5-finger cup in world frame (root at PALM_UP_ROOT_POS/QUAT).
# Settles cleanly to world (0.100, -0.004, 0.310) with t0Pen = 0.00 mm and resting off_sq = 0.0006.
DEFAULT_CUBE_EDGE_M: float = 0.058
DEFAULT_CUBE_MASS_KG: float = 0.060
DEFAULT_CUBE_SPAWN_POS: tuple[float, float, float] = (0.115, -0.005, 0.350)
DEFAULT_CUBE_SPAWN_QUAT: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

# Same spawn position expressed in right_hand_link local frame so cube stays
# cleanly centered inside the tilted fingertip cup (t0Pen = 0.00 mm) under Reset pitch DR.
# Under PALM_UP_ROOT_QUAT: world_offset = (local_z, -local_y, local_x).
PALM_CENTER_IN_ROOT: tuple[float, float, float] = (0.025, 0.0, 0.068)
DEFAULT_CUBE_SPAWN_IN_PALM: tuple[float, float, float] = (0.100, 0.005, 0.115)

# Conservative per-joint upper target clamp (rad) during RL action mapping.
# PIT-009 (M2 SysID): J03 index_bend_joint exhibits steep mechanical resistance above +0.15..+0.20 rad.
ACTION_JOINT_UPPER_OVERRIDES: dict[str, float] = {
    "right_hand_index_bend_joint": 0.20,
}

# Canonical MJCF body / geom / site groupings for XHand 1 Right Hand RL tasks.
PALM_BODY_NAME: str = "right_hand_link"
DISTAL_TIP_BODY_NAMES: tuple[str, ...] = (
    "right_hand_thumb_rota_link2",
    "right_hand_index_rota_link2",
    "right_hand_mid_link2",
    "right_hand_ring_link2",
    "right_hand_pinky_link2",
)
CAGE_BODY_NAMES: tuple[str, ...] = (
    "right_hand_link",
    "right_hand_thumb_bend_link",
    "right_hand_thumb_rota_link1",
    "right_hand_thumb_rota_link2",
    "right_hand_index_bend_link",
    "right_hand_index_rota_link1",
    "right_hand_index_rota_link2",
    "right_hand_mid_link1",
    "right_hand_mid_link2",
    "right_hand_ring_link1",
    "right_hand_ring_link2",
    "right_hand_pinky_link1",
    "right_hand_pinky_link2",
)
TIP_SITE_NAMES: tuple[str, ...] = (
    "right_finger1_tip",
    "right_finger2_tip",
    "right_finger3_tip",
    "right_finger4_tip",
    "right_finger5_tip",
)
TACTILE_PAD_GEOM_PATTERNS: tuple[str, ...] = (r"right_finger[1-5]_tip_pad.*_col",)
HARD_FINGER_CAPSULE_PATTERNS: tuple[str, ...] = (
    r"right_finger[1-5]_(?:bend|link[12].*)_col",
)
ALL_FINGER_CAPSULE_PATTERNS: tuple[str, ...] = (r"right_finger[1-5]_.*_col",)
ALL_COLLISION_GEOM_PATTERNS: tuple[str, ...] = (
    "right_palm_col",
    r"right_finger[1-5]_.*_col",
)

# Tactile pad site centroids in each finger's distal link2 frame (verified in MORLA
# src/robot_description/docs/xhand1-tactile-sim-params.md §5.2b).
# Tuple: (centroid_xyz_m, bounding_patch_radius_m). Site visual radius in MJCF is 5 mm.
TACTILE_PAD_SITES_LOCAL: dict[str, tuple[tuple[float, float, float], float]] = {
    "right_hand_thumb_rota_link2": ((0.0, 0.03508, 0.00347), 0.02384),
    "right_hand_index_rota_link2": ((0.00487, 0.0, 0.03077), 0.01782),
    "right_hand_mid_link2": ((0.00487, 0.0, 0.03077), 0.01782),
    "right_hand_ring_link2": ((0.00487, 0.0, 0.03077), 0.01782),
    "right_hand_pinky_link2": ((0.00487, 0.0, 0.03077), 0.01782),
}

# Placeholder wrist AprilTag site in right_hand_link local frame.
# TODO(M6): Replace with exact CAD transform measured from your 3D-printed desktop stand!
# Positioned slightly proximal to wrist on palm-normal side (+X) so overhead camera sees it cleanly.
WRIST_TAG_SITE_POS_LOCAL: tuple[float, float, float] = (0.026, 0.0, -0.045)
WRIST_TAG_SITE_QUAT_LOCAL: tuple[float, float, float, float] = (
    0.7071067811865476,
    0.0,
    0.7071067811865476,
    0.0,
)  # tag +Z aligned with palm normal (+X)
