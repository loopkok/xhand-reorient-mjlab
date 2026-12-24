"""mjlab EntityCfg builders for XHand 1 Right Hand and parameterized Cube."""
from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

from .xhand_right_constants import (
    CUBE_XML,
    DEFAULT_CUBE_EDGE_M,
    DEFAULT_CUBE_MASS_KG,
    DEFAULT_CUBE_SPAWN_POS,
    DEFAULT_CUBE_SPAWN_QUAT,
    PALM_BODY_NAME,
    PALM_UP_ROOT_POS,
    PALM_UP_ROOT_QUAT,
    REORIENT_DEFAULT_JOINT_POS,
    XHAND_RIGHT_XML,
)

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg


def _collect_mesh_assets(xml_path: Path, meshdir: str) -> dict[str, bytes]:
    """Load all STL assets into spec.assets so mjlab scene composition never loses mesh paths."""
    assets: dict[str, bytes] = {}
    mesh_root = (xml_path.parent / meshdir).resolve() if meshdir else xml_path.parent.resolve()
    if not mesh_root.is_dir():
        return assets
    for pattern in ("*.stl", "*.STL"):
        for path in mesh_root.rglob(pattern):
            if path.is_file():
                rel = path.relative_to(mesh_root).as_posix()
                key = f"{meshdir}/{rel}" if meshdir else rel
                assets[key] = path.read_bytes()
    return assets


def load_xhand_right_spec(
    *,
    mocap: bool = False,
    populate_assets: bool = True,
) -> mujoco.MjSpec:
    """Load the standalone XHand 1 Right Hand RL MjSpec.

    Args:
        mocap: Mark root body ``right_hand_link`` as a MuJoCo mocap body so mjlab
            can position each environment in a grid and randomize palm tilt at reset.
        populate_assets: Embed STL bytes into ``spec.assets`` for mjlab composition.
    """
    if not XHAND_RIGHT_XML.is_file():
        raise FileNotFoundError(
            f"Missing XHand RL model: {XHAND_RIGHT_XML}. "
            "Run scripts/build_xhand_right_rl_mjcf.py first."
        )
    spec = mujoco.MjSpec.from_file(str(XHAND_RIGHT_XML))
    if populate_assets:
        spec.assets = _collect_mesh_assets(XHAND_RIGHT_XML, spec.meshdir)
    if mocap:
        root_body = spec.body(PALM_BODY_NAME)
        if root_body is None:
            raise ValueError(f"Root body {PALM_BODY_NAME!r} not found in {XHAND_RIGHT_XML}")
        root_body.mocap = True
    return spec


def load_cube_spec(
    edge_m: float = DEFAULT_CUBE_EDGE_M,
    mass_kg: float = DEFAULT_CUBE_MASS_KG,
    *,
    add_freejoint: bool = False,
) -> mujoco.MjSpec:
    """Load a parameterized cube MjSpec with matching visual & collision sizes.

    Args:
        edge_m: Cube edge length in meters (default 58 mm per ADR-007).
        mass_kg: Cube mass in kg (default 60 g per ADR-007).
        add_freejoint: Attach a freejoint to ``reorient_cube`` (required for mjlab
            floating-base Entity; leave False for scripts that attach onto a free frame).
    """
    spec = mujoco.MjSpec.from_file(str(CUBE_XML))
    half = float(edge_m) / 2.0
    marker_half = half * 0.65
    face_off = half + 0.0002
    for g in spec.geoms:
        if g.name in ("cube_col", "cube_visual"):
            g.size = [half, half, half]
        elif g.name == "face_px":
            g.pos = [face_off, 0.0, 0.0]
            g.size = [0.0004, marker_half, marker_half]
        elif g.name == "face_nx":
            g.pos = [-face_off, 0.0, 0.0]
            g.size = [0.0004, marker_half, marker_half]
        elif g.name == "face_py":
            g.pos = [0.0, face_off, 0.0]
            g.size = [marker_half, 0.0004, marker_half]
        elif g.name == "face_ny":
            g.pos = [0.0, -face_off, 0.0]
            g.size = [marker_half, 0.0004, marker_half]
        elif g.name == "face_pz":
            g.pos = [0.0, 0.0, face_off]
            g.size = [marker_half, marker_half, 0.0004]
        elif g.name == "face_nz":
            g.pos = [0.0, 0.0, -face_off]
            g.size = [marker_half, marker_half, 0.0004]
        if g.name == "cube_col":
            g.mass = float(mass_kg)
    if add_freejoint:
        cube_body = spec.body("reorient_cube")
        if cube_body is None:
            raise ValueError(f"Body 'reorient_cube' not found in {CUBE_XML}")
        if not list(cube_body.joints):
            cube_body.add_freejoint(name="cube_freejoint")
    return spec


def get_xhand_right_cfg() -> "EntityCfg":
    """Return mjlab EntityCfg for XHand 1 Right Hand (palm-up reorient default)."""
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=PALM_UP_ROOT_POS,
            rot=PALM_UP_ROOT_QUAT,
            joint_pos=dict(REORIENT_DEFAULT_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        spec_fn=partial(load_xhand_right_spec, mocap=True, populate_assets=True),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(
                    target_names_expr=("right_hand_.*_joint.*",),
                ),
            ),
            soft_joint_pos_limit_factor=0.95,
        ),
    )


def get_cube_cfg(
    edge_m: float = DEFAULT_CUBE_EDGE_M,
    mass_kg: float = DEFAULT_CUBE_MASS_KG,
) -> "EntityCfg":
    """Return mjlab EntityCfg for the floating in-hand reorientation cube."""
    from mjlab.entity import EntityCfg

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=DEFAULT_CUBE_SPAWN_POS,
            rot=DEFAULT_CUBE_SPAWN_QUAT,
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
        ),
        spec_fn=partial(load_cube_spec, edge_m, mass_kg, add_freejoint=True),
    )
