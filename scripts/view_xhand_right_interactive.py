#!/usr/bin/env python3
"""Interactive MuJoCo viewer for XHand 1 Right Hand RL asset inspection.

Shortcuts in viewer:
  2       : toggle Visual STL meshes (group 2)
  3       : toggle Collision capsules & palm hull (group 3)
  Shift+4 : toggle Semantic sites (tips, tactile pads, palm center, wrist AprilTag)
  Space   : pause / resume physics
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import mujoco.viewer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from verify_xhand_right_asset import _set_joint_dict, build_test_scene  # noqa: E402
from xhand_reorient.assets.xhand_right_constants import (  # noqa: E402
    DEFAULT_CUBE_MASS_KG,
    HAND_JOINT_NAMES,
    REORIENT_DEFAULT_JOINT_POS,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive XHand Right RL asset viewer")
    ap.add_argument("--cube-mm", type=float, default=58.0, help="Cube edge in mm (0 = no cube)")
    ap.add_argument("--overlay", action="store_true", help="Translucent visual STL for capsule overlay check")
    ap.add_argument("--open", action="store_true", help="Start in zero open hand pose instead of Cage pose")
    args = ap.parse_args()

    edge_m = args.cube_mm / 1000.0 if args.cube_mm > 0 else None
    model = build_test_scene(edge_m=edge_m, mass_kg=DEFAULT_CUBE_MASS_KG, overlay_mode=args.overlay)
    data = mujoco.MjData(model)
    pose = {j: 0.0 for j in HAND_JOINT_NAMES} if args.open else REORIENT_DEFAULT_JOINT_POS
    _set_joint_dict(model, data, pose, prefix="robot/")
    mujoco.mj_forward(model, data)

    print("Interactive XHand Right Viewer launched.")
    print("  Press [2]=Visual STL, [3]=Collision Capsules/Hull, [Shift+4]=Sites, [Space]=Play/Pause")
    mujoco.viewer.launch(model, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
