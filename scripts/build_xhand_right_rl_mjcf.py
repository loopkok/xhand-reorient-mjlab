#!/usr/bin/env python3
"""Build standalone, GPU-RL-ready MuJoCo MJCF for RobotEra XHAND 1 Right Hand.

Single source of truth for kinematics, inertias, limits, and visual STL meshes:
  MORLA/src/robots/nero/xnero_workstation_description/urdf/nero/xhand_nero_description.urdf

What this builder does (M1 of XHAND_RIGHT_REORIENT_RL_MASTER.md):
  1. Extracts ONLY the 12-DOF right hand subtree (strips Nero arms, left hand,
     and the 600 tiny 0.5mm tactile spheres that choke GPU parallel simulation).
  2. Copies the 24 real right-hand STL meshes into a self-contained asset bundle
     (`assets/robots/xhand_right/meshes/`) with strictly relative paths.
  3. Diagonalizes every link's 3x3 CAD inertia tensor and validates positive-definiteness.
  4. Replaces slow mesh-mesh collisions with fast, smooth analytic capsules hugging
     every finger link and fingertip tactile pad (plus a clean convex hull for the palm),
     preserving exact palm-side contact geometry and inter-finger clearance.
  5. Separates visual geoms (group 2, zero mass) from collision geoms (group 3,
     split into hard shell `collision` vs silicone `tactile_pad`) and semantic sites
     (group 4: 5 fingertip tips, 5 tactile pad centers, palm center, wrist AprilTag).
  6. Adds 12 `<position>` actuators strictly ordered 0..11 matching MORLA/SDK contract.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import math
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from xhand_reorient.assets.xhand_right_constants import (  # noqa: E402
    HAND_JOINT_NAMES,
    JOINT_LIMITS_RAD,
    SYSID_ACTUATOR_PARAMS,
    SYSID_HARDWARE_PROFILE,
    TACTILE_PAD_SITES_LOCAL,
    WRIST_TAG_SITE_POS_LOCAL,
    WRIST_TAG_SITE_QUAT_LOCAL,
)

DEFAULT_MORLA_ROOT = Path("/Users/a1234/Desktop/MORLA")
URDF_REL = Path(
    "src/robots/nero/xnero_workstation_description/urdf/nero/xhand_nero_description.urdf"
)
MESH_REL = Path(
    "src/robots/nero/xnero_workstation_description/meshes/nero/right_hand"
)
ASSET_DIR = REPO_ROOT / "assets" / "robots" / "xhand_right"
OUT_MESH_DIR = ASSET_DIR / "meshes"
OUT_XML = ASSET_DIR / "model.xml"

# Fixed visual-only back-cover links merged into their movable parent body.
# Mapping: parent_link -> list[(fixed_child_link, material_name)]
VISUAL_BACK_COVERS: dict[str, list[tuple[str, str]]] = {
    "right_hand_link": [("right_hand_back_link", "xhand_white")],
    "right_hand_thumb_rota_link1": [("right_hand_thumb_rotaback_link1", "xhand_white")],
    "right_hand_thumb_rota_link2": [("right_hand_thumb_rotaback_link2", "xhand_white")],
    "right_hand_index_rota_link1": [("right_hand_index_rotaback_link1", "xhand_white")],
    "right_hand_index_rota_link2": [("right_hand_index_rotaback_link2", "xhand_white")],
    "right_hand_mid_link1": [("right_hand_midback_link1", "xhand_white")],
    "right_hand_mid_link2": [("right_hand_midback_link2", "xhand_white")],
    "right_hand_ring_link1": [("right_hand_ringback_link1", "xhand_white")],
    "right_hand_ring_link2": [("right_hand_ringback_link2", "xhand_white")],
    "right_hand_pinky_link1": [("right_hand_pinkyback_link1", "xhand_white")],
    "right_hand_pinky_link2": [("right_hand_pinkyback_link2", "xhand_white")],
}

# Distal fingertip site positions (in each link2 body frame) matching URDF fixed tip joints.
TIP_SITES_LOCAL: dict[str, tuple[str, tuple[float, float, float]]] = {
    "right_hand_thumb_rota_link2": ("right_finger1_tip", (0.0, 0.05022765, 0.0)),
    "right_hand_index_rota_link2": ("right_finger2_tip", (0.0, 0.0, 0.04224829)),
    "right_hand_mid_link2": ("right_finger3_tip", (0.0, 0.0, 0.04224829)),
    "right_hand_ring_link2": ("right_finger4_tip", (0.0, 0.0, 0.04224829)),
    "right_hand_pinky_link2": ("right_finger5_tip", (0.0, 0.0, 0.04224829)),
}

PAD_SITE_NAMES: dict[str, str] = {
    "right_hand_thumb_rota_link2": "right_finger1_pad",
    "right_hand_index_rota_link2": "right_finger2_pad",
    "right_hand_mid_link2": "right_finger3_pad",
    "right_hand_ring_link2": "right_finger4_pad",
    "right_hand_pinky_link2": "right_finger5_pad",
}

# Analytic capsule colliders per movable finger link.
# Each entry: (geom_name, default_class, fromto_6tuple, radius_m)
# Geometrically calibrated to local STL bounds (see scripts/verify_xhand_right_asset.py):
#   - 4 fingers link1 width Y ∈ [-8.2, +8.2] mm, X ∈ [-17.0, +11.1] mm -> dual X-offset capsules
#     preserve exact +11.1 mm palm face & -17.0 mm dorsal face while keeping Y width <= 16.0 mm
#     so neighboring fingers at 20 mm pitch keep >= 4 mm clean clearance.
#   - 4 fingers link2 tactile pad: palm-side capsule reaches exact +10.6 mm & tip 42.4 mm.
#   - Thumb link2 (wide 35.6 mm T30 pad): 3-capsule smooth pillow forms a flat-crowned
#     rounded contact surface at z = +11.2 mm without a central valley.
CAPSULE_COLLIDERS: dict[str, list[tuple[str, str, tuple[float, ...], float]]] = {
    "right_hand_thumb_bend_link": [
        ("right_finger1_bend_col", "collision", (0.0, 0.001, 0.0005, 0.0, 0.0275, 0.0005), 0.0095),
    ],
    "right_hand_thumb_rota_link1": [
        ("right_finger1_link1_l_col", "collision", (-0.0062, 0.004, -0.0025, -0.0062, 0.0535, -0.0025), 0.0130),
        ("right_finger1_link1_r_col", "collision", (0.0062, 0.004, -0.0025, 0.0062, 0.0535, -0.0025), 0.0130),
    ],
    "right_hand_thumb_rota_link2": [
        # 3-capsule palm-facing T30 silicone tactile pillow (top surface at z = +11.2 mm)
        ("right_finger1_tip_pad_l_col", "tactile_pad", (-0.0068, 0.006, 0.0010, -0.0068, 0.0418, 0.0010), 0.0102),
        ("right_finger1_tip_pad_c_col", "tactile_pad", (0.0000, 0.006, 0.0010, 0.0000, 0.0418, 0.0010), 0.0102),
        ("right_finger1_tip_pad_r_col", "tactile_pad", (0.0068, 0.006, 0.0010, 0.0068, 0.0418, 0.0010), 0.0102),
        # Dorsal back cover
        ("right_finger1_link2_back_l_col", "collision", (-0.0074, 0.009, -0.0055, -0.0074, 0.0425, -0.0055), 0.0092),
        ("right_finger1_link2_back_r_col", "collision", (0.0074, 0.009, -0.0055, 0.0074, 0.0425, -0.0055), 0.0092),
    ],
    "right_hand_index_bend_link": [
        ("right_finger2_bend_col", "collision", (-0.0020, 0.0, 0.0050, -0.0020, 0.0, 0.0190), 0.0078),
    ],
    "right_hand_index_rota_link1": [
        ("right_finger2_link1_front_col", "collision", (0.0031, 0.0, 0.0185, 0.0031, 0.0, 0.0585), 0.0080),
        ("right_finger2_link1_back_col", "collision", (-0.0092, 0.0, 0.0160, -0.0092, 0.0, 0.0505), 0.0076),
    ],
    "right_hand_index_rota_link2": [
        ("right_finger2_tip_pad_col", "tactile_pad", (0.0024, 0.0, 0.0080, 0.0024, 0.0, 0.0342), 0.0082),
        ("right_finger2_link2_back_col", "collision", (-0.0043, 0.0, 0.0165, -0.0043, 0.0, 0.0352), 0.0072),
    ],
    "right_hand_mid_link1": [
        ("right_finger3_link1_front_col", "collision", (0.0031, 0.0, 0.0080, 0.0031, 0.0, 0.0585), 0.0080),
        ("right_finger3_link1_back_col", "collision", (-0.0092, 0.0, 0.0140, -0.0092, 0.0, 0.0505), 0.0076),
    ],
    "right_hand_mid_link2": [
        ("right_finger3_tip_pad_col", "tactile_pad", (0.0024, 0.0, 0.0080, 0.0024, 0.0, 0.0342), 0.0082),
        ("right_finger3_link2_back_col", "collision", (-0.0043, 0.0, 0.0165, -0.0043, 0.0, 0.0352), 0.0072),
    ],
    "right_hand_ring_link1": [
        ("right_finger4_link1_front_col", "collision", (0.0031, 0.0, 0.0080, 0.0031, 0.0, 0.0585), 0.0080),
        ("right_finger4_link1_back_col", "collision", (-0.0092, 0.0, 0.0140, -0.0092, 0.0, 0.0505), 0.0076),
    ],
    "right_hand_ring_link2": [
        ("right_finger4_tip_pad_col", "tactile_pad", (0.0024, 0.0, 0.0080, 0.0024, 0.0, 0.0342), 0.0082),
        ("right_finger4_link2_back_col", "collision", (-0.0043, 0.0, 0.0165, -0.0043, 0.0, 0.0352), 0.0072),
    ],
    "right_hand_pinky_link1": [
        ("right_finger5_link1_front_col", "collision", (0.0031, 0.0, 0.0080, 0.0031, 0.0, 0.0585), 0.0080),
        ("right_finger5_link1_back_col", "collision", (-0.0092, 0.0, 0.0140, -0.0092, 0.0, 0.0505), 0.0076),
    ],
    "right_hand_pinky_link2": [
        ("right_finger5_tip_pad_col", "tactile_pad", (0.0024, 0.0, 0.0080, 0.0024, 0.0, 0.0342), 0.0082),
        ("right_finger5_link2_back_col", "collision", (-0.0043, 0.0, 0.0165, -0.0043, 0.0, 0.0352), 0.0072),
    ],
}

# Contact exclusions for the static root palm body (`weldid == 0`).
# NOTE (MuJoCo physics rule): Automatic parent-child collision filtering only applies
# between two dynamic bodies (`weldid > 0`). Because `right_hand_link` is welded to
# `worldbody` (fixed desktop stand, `weldid == 0`), MuJoCo tests it against its direct
# child knuckle/clevis bodies unless explicitly excluded. Distal `link2` fingertips are
# intentionally NOT excluded so curling a fingertip into the palm still collides cleanly.
EXCLUDED_CONTACT_PAIRS: list[tuple[str, str]] = [
    # Direct child knuckle / base links seated inside palm sockets
    ("right_hand_link", "right_hand_thumb_bend_link"),
    ("right_hand_link", "right_hand_index_bend_link"),
    ("right_hand_link", "right_hand_mid_link1"),
    ("right_hand_link", "right_hand_ring_link1"),
    ("right_hand_link", "right_hand_pinky_link1"),
    # Second-order universal-joint clevis links sharing a knuckle housing with palm
    ("right_hand_link", "right_hand_thumb_rota_link1"),
    ("right_hand_link", "right_hand_index_rota_link1"),
]


def _fmt_vec(vals) -> str:
    return " ".join(f"{float(v):.6g}" if abs(float(v)) > 1e-12 else "0" for v in vals)


def _parse_vec(text: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    if not text:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(x) for x in text.split()], dtype=np.float64)


def _rpy_to_mj_quat(rpy: np.ndarray) -> np.ndarray:
    """URDF fixed-axis XYZ rpy -> MuJoCo wxyz quaternion."""
    if np.allclose(rpy, 0.0):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_xyzw = Rotation.from_euler("xyz", rpy).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _diagonalize_inertia(link_el: ET.Element) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Return (com_pos, principal_quat_wxyz, mass, diaginertia) with positive-definiteness check."""
    ine = link_el.find("inertial")
    if ine is None:
        raise ValueError(f"Link {link_el.get('name')} missing <inertial>")
    orig = ine.find("origin")
    com = _parse_vec(orig.get("xyz") if orig is not None else None)
    rpy = _parse_vec(orig.get("rpy") if orig is not None else None)
    R_orig = Rotation.from_euler("xyz", rpy).as_matrix()

    mass = float(ine.find("mass").get("value"))
    I_el = ine.find("inertia")
    ixx = float(I_el.get("ixx"))
    iyy = float(I_el.get("iyy"))
    izz = float(I_el.get("izz"))
    ixy = float(I_el.get("ixy", 0.0))
    ixz = float(I_el.get("ixz", 0.0))
    iyz = float(I_el.get("iyz", 0.0))
    I_mat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
    I_body = R_orig @ I_mat @ R_orig.T
    I_body = 0.5 * (I_body + I_body.T)

    evals, evecs = np.linalg.eigh(I_body)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] = -evecs[:, 0]
    if evals[0] <= 1e-12:
        raise ValueError(
            f"Link {link_el.get('name')} has non-positive inertia eigenvalues: {evals}"
        )
    # Sort descending (MuJoCo convention) while preserving right-handedness
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    if np.linalg.det(evecs) < 0:
        evecs[:, 2] = -evecs[:, 2]
    q_xyzw = Rotation.from_matrix(evecs).as_quat()
    quat_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    return com, quat_wxyz, mass, evals


def _read_binary_stl_verts(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n_tri = struct.unpack("<I", data[80:84])[0]
    assert 84 + n_tri * 50 == len(data), f"Unexpected STL format: {path}"
    dt_stl = np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("a", "<u2")])
    arr = np.frombuffer(data[84:], dtype=dt_stl, count=n_tri)
    return arr["v"].reshape(-1, 3).astype(np.float64)


def _write_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write a clean binary STL from (V, 3) vertices and (F, 3) outward-oriented triangle indices."""
    header = b"XHand Right Palm Convex Hull (generated by build_xhand_right_rl_mjcf.py)".ljust(80, b"\x00")[:80]
    n_tri = len(faces)
    chunks = [header, struct.pack("<I", n_tri)]
    for f in faces:
        v0, v1, v2 = vertices[f[0]], vertices[f[1]], vertices[f[2]]
        n = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(n)
        if norm > 1e-12:
            n = n / norm
        chunks.append(
            struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(v0[0]), float(v0[1]), float(v0[2]),
                float(v1[0]), float(v1[1]), float(v1[2]),
                float(v2[0]), float(v2[1]), float(v2[2]),
                0,
            )
        )
    path.write_bytes(b"".join(chunks))


def _build_palm_hull_stl(palm_stl: Path, back_stl: Path, back_offset: np.ndarray, out_stl: Path) -> tuple[int, int]:
    """Create a merged convex hull STL of palm + back shell with outward-facing normals."""
    v_palm = _read_binary_stl_verts(palm_stl)
    v_back = _read_binary_stl_verts(back_stl) + back_offset
    pts = np.vstack([v_palm, v_back])
    hull = ConvexHull(pts)
    # Re-index hull vertices densely and orient faces outward from centroid
    used_idx = np.unique(hull.simplices.ravel())
    remap = np.full(len(pts), -1, dtype=np.int32)
    remap[used_idx] = np.arange(len(used_idx), dtype=np.int32)
    verts = pts[used_idx]
    centroid = verts.mean(axis=0)
    faces = []
    for tri in hull.simplices:
        i0, i1, i2 = int(remap[tri[0]]), int(remap[tri[1]]), int(remap[tri[2]])
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        n = np.cross(v1 - v0, v2 - v0)
        if np.dot(n, (v0 + v1 + v2) / 3.0 - centroid) < 0:
            i1, i2 = i2, i1
        faces.append((i0, i1, i2))
    faces_arr = np.asarray(faces, dtype=np.int32)
    _write_binary_stl(out_stl, verts, faces_arr)
    return len(verts), len(faces_arr)


def build_xhand_right_rl_mjcf(morla_root: Path) -> Path:
    urdf_path = morla_root / URDF_REL
    src_mesh_dir = morla_root / MESH_REL
    if not urdf_path.is_file():
        raise FileNotFoundError(f"Source URDF not found: {urdf_path}")
    if not src_mesh_dir.is_dir():
        raise FileNotFoundError(f"Source right-hand meshes not found: {src_mesh_dir}")

    urdf_sha = hashlib.sha256(urdf_path.read_bytes()).hexdigest()[:12]
    urdf_root = ET.parse(urdf_path).getroot()
    links = {el.get("name"): el for el in urdf_root.findall("link")}
    joints_by_parent: dict[str, list[ET.Element]] = {}
    joint_by_child: dict[str, ET.Element] = {}
    for j in urdf_root.findall("joint"):
        p = j.find("parent").get("link")
        c = j.find("child").get("link")
        joints_by_parent.setdefault(p, []).append(j)
        joint_by_child[c] = j

    # Copy all needed visual STLs into self-contained meshes/ directory
    OUT_MESH_DIR.mkdir(parents=True, exist_ok=True)
    needed_stls: list[str] = []

    def _collect_visual_stl(link_name: str) -> str:
        vis = links[link_name].find("visual/geometry/mesh")
        if vis is None:
            raise ValueError(f"Link {link_name} has no visual mesh in URDF")
        fname = Path(vis.get("filename")).name
        if fname not in needed_stls:
            needed_stls.append(fname)
        return fname

    # Build palm merged convex hull STL
    back_joint = joint_by_child["right_hand_back_link"]
    back_offset = _parse_vec(back_joint.find("origin").get("xyz"))
    palm_hull_name = "right_palm_hull.stl"
    n_hull_v, n_hull_f = _build_palm_hull_stl(
        src_mesh_dir / "right_hand_link.stl",
        src_mesh_dir / "right_hand_back_link.stl",
        back_offset,
        OUT_MESH_DIR / palm_hull_name,
    )
    print(f"Palm convex hull generated: {n_hull_v} verts, {n_hull_f} faces -> {palm_hull_name}")

    # Assemble clean MJCF XML
    mj = ET.Element("mujoco", {"model": "xhand_right"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "meshdir": "meshes", "autolimits": "true"})

    # Defaults (following mujoco_asset_standards.md)
    default_root = ET.SubElement(mj, "default")
    d_hand = ET.SubElement(default_root, "default", {"class": "xhand_right"})
    ET.SubElement(
        d_hand,
        "joint",
        {
            "type": "hinge",
            "armature": "0.002",
            "damping": "0.05",
            "frictionloss": "0.005",
            "solreflimit": "0.02 1.2",
        },
    )
    d_vis = ET.SubElement(d_hand, "default", {"class": "visual"})
    ET.SubElement(
        d_vis,
        "geom",
        {
            "group": "2",
            "type": "mesh",
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
            "mass": "0",
        },
    )
    d_col = ET.SubElement(d_hand, "default", {"class": "collision"})
    ET.SubElement(
        d_col,
        "geom",
        {
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "density": "0",
            "mass": "0",
            "friction": "0.7 0.01 0.0005",
            "solref": "0.02 1.5",
            "solimp": "0.90 0.95 0.001",
            "priority": "1",
            "rgba": "0.20 0.75 0.35 0.45",
        },
    )
    d_pad = ET.SubElement(d_hand, "default", {"class": "tactile_pad"})
    ET.SubElement(
        d_pad,
        "geom",
        {
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "density": "0",
            "mass": "0",
            "friction": "0.9 0.015 0.001",
            "solref": "0.02 1.5",
            "solimp": "0.88 0.95 0.002",
            "priority": "1",
            "rgba": "0.95 0.65 0.12 0.55",
        },
    )

    asset_el = ET.SubElement(mj, "asset")
    ET.SubElement(asset_el, "material", {"name": "xhand_dark", "rgba": "0.10 0.11 0.13 1", "roughness": "0.55"})
    ET.SubElement(asset_el, "material", {"name": "xhand_white", "rgba": "0.90 0.91 0.92 1", "roughness": "0.40"})
    ET.SubElement(asset_el, "material", {"name": "xhand_pad", "rgba": "0.18 0.20 0.24 1", "roughness": "0.75"})

    worldbody = ET.SubElement(mj, "worldbody")

    def _add_body_recursive(link_name: str, parent_el: ET.Element, joint_from_parent: ET.Element | None) -> None:
        attrs = {"name": link_name}
        if joint_from_parent is None:
            # Top-level root body: zero transform, childclass="xhand_right"
            attrs["childclass"] = "xhand_right"
        else:
            orig = joint_from_parent.find("origin")
            xyz = _parse_vec(orig.get("xyz") if orig is not None else None)
            rpy = _parse_vec(orig.get("rpy") if orig is not None else None)
            if not np.allclose(xyz, 0.0):
                attrs["pos"] = _fmt_vec(xyz)
            quat = _rpy_to_mj_quat(rpy)
            if not np.allclose(quat, [1.0, 0.0, 0.0, 0.0]):
                attrs["quat"] = _fmt_vec(quat)

        body_el = ET.SubElement(parent_el, "body", attrs)

        # Positive-definite CAD inertial
        com, i_quat, mass, diag_i = _diagonalize_inertia(links[link_name])
        ET.SubElement(
            body_el,
            "inertial",
            {
                "pos": _fmt_vec(com),
                "quat": _fmt_vec(i_quat),
                "mass": f"{mass:.8g}",
                "diaginertia": _fmt_vec(diag_i),
            },
        )

        # Revolute joint (if non-root) — inject M2 System-ID identified armature/damping/frictionloss/forcerange
        if joint_from_parent is not None:
            jname = joint_from_parent.get("name")
            axis = _parse_vec(joint_from_parent.find("axis").get("xyz"))
            lo, hi = JOINT_LIMITS_RAD[jname]
            jp = SYSID_ACTUATOR_PARAMS[jname]
            eff = jp["forcerange"]
            ET.SubElement(
                body_el,
                "joint",
                {
                    "name": jname,
                    "axis": _fmt_vec(axis),
                    "range": f"{lo:.17g} {hi:.17g}",
                    "armature": f"{jp['armature']:g}",
                    "damping": f"{jp['damping']:g}",
                    "frictionloss": f"{jp['frictionloss']:g}",
                    "actuatorfrcrange": f"{-eff:g} {eff:g}",
                    "actuatorfrclimited": "true",
                },
            )

        # Primary visual mesh
        vis_stl = _collect_visual_stl(link_name)
        mat = "xhand_pad" if link_name in TIP_SITES_LOCAL else "xhand_dark"
        ET.SubElement(
            body_el,
            "geom",
            {
                "name": f"{link_name}_vis",
                "class": "visual",
                "mesh": Path(vis_stl).stem,
                "material": mat,
            },
        )

        # Fixed back-cover visual meshes
        for cover_link, cover_mat in VISUAL_BACK_COVERS.get(link_name, []):
            cover_stl = _collect_visual_stl(cover_link)
            cj = joint_by_child[cover_link]
            c_xyz = _parse_vec(cj.find("origin").get("xyz"))
            c_rpy = _parse_vec(cj.find("origin").get("rpy"))
            g_attrs = {
                "name": f"{cover_link}_vis",
                "class": "visual",
                "mesh": Path(cover_stl).stem,
                "material": cover_mat,
            }
            if not np.allclose(c_xyz, 0.0):
                g_attrs["pos"] = _fmt_vec(c_xyz)
            c_quat = _rpy_to_mj_quat(c_rpy)
            if not np.allclose(c_quat, [1.0, 0.0, 0.0, 0.0]):
                g_attrs["quat"] = _fmt_vec(c_quat)
            ET.SubElement(body_el, "geom", g_attrs)

        # Collision geometry
        if link_name == "right_hand_link":
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": "right_palm_col",
                    "class": "collision",
                    "type": "mesh",
                    "mesh": "right_palm_hull",
                    "rgba": "0.25 0.55 0.90 0.45",
                },
            )
            # Semantic sites on palm: palm surface center + wrist AprilTag frame
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": "right_palm_center",
                    "group": "4",
                    "type": "sphere",
                    "pos": "0.025 0 0.068",
                    "size": "0.005",
                    "rgba": "0.15 0.80 0.85 0.45",
                },
            )
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": "right_wrist_tag",
                    "group": "4",
                    "type": "box",
                    "pos": _fmt_vec(WRIST_TAG_SITE_POS_LOCAL),
                    "quat": _fmt_vec(WRIST_TAG_SITE_QUAT_LOCAL),
                    "size": "0.025 0.025 0.0006",
                    "rgba": "0.95 0.85 0.10 0.50",
                },
            )
        else:
            for gname, cls, fromto, radius in CAPSULE_COLLIDERS[link_name]:
                ET.SubElement(
                    body_el,
                    "geom",
                    {
                        "name": gname,
                        "class": cls,
                        "type": "capsule",
                        "fromto": _fmt_vec(fromto),
                        "size": f"{radius:.6g}",
                    },
                )

        # Fingertip & tactile pad semantic sites (group 4)
        if link_name in TIP_SITES_LOCAL:
            tip_name, tip_pos = TIP_SITES_LOCAL[link_name]
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": tip_name,
                    "group": "4",
                    "type": "sphere",
                    "pos": _fmt_vec(tip_pos),
                    "size": "0.004",
                    "rgba": "0.95 0.25 0.25 0.50",
                },
            )
            pad_pos, _pad_patch_rad = TACTILE_PAD_SITES_LOCAL[link_name]
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": PAD_SITE_NAMES[link_name],
                    "group": "4",
                    "type": "sphere",
                    "pos": _fmt_vec(pad_pos),
                    "size": "0.0055",
                    "rgba": "0.15 0.85 0.90 0.65",
                },
            )

        # Recurse ONLY into movable (revolute) child links
        for cj in joints_by_parent.get(link_name, []):
            if cj.get("type") != "revolute":
                continue
            _add_body_recursive(cj.find("child").get("link"), body_el, cj)

    _add_body_recursive("right_hand_link", worldbody, None)

    # Copy all visual STLs and register <mesh> entries
    for fname in sorted(needed_stls):
        shutil.copy2(src_mesh_dir / fname, OUT_MESH_DIR / fname)
        ET.SubElement(asset_el, "mesh", {"name": Path(fname).stem, "file": fname})
    ET.SubElement(
        asset_el,
        "mesh",
        {"name": "right_palm_hull", "file": palm_hull_name, "maxhullvert": "64"},
    )

    # Contact exclusions for shared universal joint clevises
    contact_el = ET.SubElement(mj, "contact")
    for b1, b2 in EXCLUDED_CONTACT_PAIRS:
        ET.SubElement(contact_el, "exclude", {"name": f"excl_{b1}_{b2}", "body1": b1, "body2": b2})

    # Actuators strictly in 0..11 SDK order (M2 System-ID identified gains & force limits)
    act_el = ET.SubElement(mj, "actuator")
    for jname in HAND_JOINT_NAMES:
        lo, hi = JOINT_LIMITS_RAD[jname]
        jp = SYSID_ACTUATOR_PARAMS[jname]
        kp, kv, eff = jp["kp"], jp["kv"], jp["forcerange"]
        ET.SubElement(
            act_el,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": f"{kp:g}",
                "kv": f"{kv:g}",
                "ctrllimited": "true",
                "ctrlrange": f"{lo:.17g} {hi:.17g}",
                "forcelimited": "true",
                "forcerange": f"{-eff:g} {eff:g}",
            },
        )

    # Pretty-print XML with provenance header
    raw_str = ET.tostring(mj, encoding="utf-8")
    pretty = minidom.parseString(raw_str).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    # Remove xml decl line and replace with clean header
    lines = [ln for ln in pretty.splitlines() if ln.strip()]
    assert lines[0].startswith("<?xml")
    prof = SYSID_HARDWARE_PROFILE
    header = (
        f"<!-- Generated by scripts/build_xhand_right_rl_mjcf.py on {dt.datetime.now().isoformat(timespec='seconds')}\n"
        f"     Source URDF: xhand_nero_description.urdf (sha256 {urdf_sha})\n"
        f"     Actuator Dynamics: M2 System ID Profile 3 (mode={prof['mode']} kp={prof['kp']} ki={prof['ki']} kd={prof['kd']} ma={prof['effort_limit_ma']}, delay=20ms)\n"
        f"     Do not hand-edit; modify the generator script and re-run. -->\n"
    )
    OUT_XML.write_text(lines[0] + "\n" + header + "\n".join(lines[1:]) + "\n", encoding="utf-8")

    # Compile immediately with MuJoCo to guarantee zero compilation warnings/errors
    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    print(
        f"Compiled {OUT_XML.relative_to(REPO_ROOT)} OK: "
        f"nbody={model.nbody} njnt={model.njnt} nu={model.nu} "
        f"ngeom={model.ngeom} nsite={model.nsite} total_mass={model.body_mass.sum():.4f} kg"
    )
    return OUT_XML


def main() -> int:
    ap = argparse.ArgumentParser(description="Build XHand 1 Right Hand RL MJCF")
    ap.add_argument("--morla-root", type=Path, default=DEFAULT_MORLA_ROOT)
    args = ap.parse_args()
    build_xhand_right_rl_mjcf(args.morla_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
