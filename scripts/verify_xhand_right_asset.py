#!/usr/bin/env python3
"""M1 Comprehensive Verification Suite for XHand 1 Right Hand RL Asset.

Runs:
  1. Static schema, naming, joint/actuator order, inertia & mass hygiene audit
  2. Resting & joint-sweep self-collision audit (palm/proximal clearance)
  3. Capsule-to-STL geometric fit error audit (mm)
  4. 50/54/56/58/60/64 mm cube gravity-settle & workspace audit (CPU 500Hz & GPU 200Hz implicitfast)
  5. Multi-view offscreen inspection renders (visual, collision overlay, cube sizes)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from xhand_reorient.assets.xhand_right_cfg import (  # noqa: E402
    load_cube_spec,
    load_xhand_right_spec,
)
from xhand_reorient.assets.xhand_right_constants import (  # noqa: E402
    DEFAULT_CUBE_EDGE_M,
    DEFAULT_CUBE_MASS_KG,
    DEFAULT_CUBE_SPAWN_POS,
    DEFAULT_CUBE_SPAWN_QUAT,
    HAND_JOINT_NAMES,
    JOINT_LIMITS_RAD,
    PALM_UP_ROOT_POS,
    PALM_UP_ROOT_QUAT,
    REORIENT_DEFAULT_JOINT_POS,
    XHAND_RIGHT_XML,
)

RENDER_DIR = REPO_ROOT / "assets" / "robots" / "xhand_right" / "verify_renders"


def audit_static(model: mujoco.MjModel) -> None:
    print("\n=== 1. STATIC & STRUCTURAL HYGIENE AUDIT ===")
    # Root body check (body 0 is world, body 1 is right_hand_link)
    root_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1)
    assert root_name == "right_hand_link", f"Unexpected root body: {root_name}"
    assert np.allclose(model.body_pos[1], 0.0), f"Non-zero root pos: {model.body_pos[1]}"
    assert np.allclose(model.body_quat[1], [1, 0, 0, 0]), f"Non-identity root quat: {model.body_quat[1]}"

    # Joint order & exact limit match
    assert model.njnt == 12, f"Expected 12 joints, got {model.njnt}"
    assert model.nu == 12, f"Expected 12 actuators, got {model.nu}"
    for idx, jname in enumerate(HAND_JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        assert jid >= 0, f"Missing joint {jname}"
        aname = f"act_{jname}"
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        assert aid == idx, f"Actuator {aname} at index {aid}, expected SDK index {idx}"
        lo, hi = JOINT_LIMITS_RAD[jname]
        assert np.allclose(model.jnt_range[jid], [lo, hi], atol=1e-6), f"Range mismatch on {jname}"
        assert np.allclose(model.actuator_ctrlrange[aid], [lo, hi], atol=1e-6), f"Ctrlrange mismatch on {aname}"

    # Group separation & visibility hygiene
    n_vis = n_col = n_pad = 0
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        grp = int(model.geom_group[gid])
        ct, ca = int(model.geom_contype[gid]), int(model.geom_conaffinity[gid])
        alpha = float(model.geom_rgba[gid, 3])
        if grp == 2:
            assert ct == 0 and ca == 0, f"Visual geom {gname} has collision enabled!"
            n_vis += 1
        elif grp == 3:
            assert ct == 1 and ca == 1, f"Collision geom {gname} missing contype/conaffinity!"
            assert alpha >= 0.3, f"Collision geom {gname} is invisible (alpha={alpha})!"
            if "tip_pad" in gname:
                n_pad += 1
            else:
                n_col += 1
        else:
            raise AssertionError(f"Geom {gname} in unexpected group {grp}")

    # Sites hygiene
    assert model.nsite == 12, f"Expected 12 sites (5 tip + 5 pad + palm + wrist_tag), got {model.nsite}"
    for sid in range(model.nsite):
        sname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid)
        assert int(model.site_group[sid]) == 4, f"Site {sname} not in group 4"
        assert float(model.site_rgba[sid, 3]) > 0.1, f"Site {sname} invisible"

    # Positive-definite inertias & mass check
    total_mass = float(model.body_mass[1:].sum())
    min_inertia = float(model.body_inertia[1:].min())
    assert min_inertia > 1e-10, f"Near-zero body inertia detected: {min_inertia}"
    assert 1.0 <= total_mass <= 1.25, f"Unexpected hand mass: {total_mass:.4f} kg"

    print(
        f"  PASS: 12 joints & 12 actuators strictly match SDK order 0..11\n"
        f"  PASS: visual geoms={n_vis} (group 2), hard colliders={n_col} + tactile pads={n_pad} (group 3), sites={model.nsite} (group 4)\n"
        f"  PASS: total_mass={total_mass:.4f} kg (spec ~1.10 kg), min_diaginertia={min_inertia:.3e} kg·m²"
    )


def _set_joint_dict(model: mujoco.MjModel, data: mujoco.MjData, qdict: dict[str, float], prefix: str = "") -> None:
    for jname, val in qdict.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jname}")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}act_{jname}")
        data.qpos[model.jnt_qposadr[jid]] = val
        if aid >= 0:
            data.ctrl[aid] = val


def audit_self_collisions(model: mujoco.MjModel) -> None:
    print("\n=== 2. SELF-COLLISION AUDIT ===")
    data = mujoco.MjData(model)

    def check_pose(label: str, qdict: dict[str, float]) -> int:
        mujoco.mj_resetData(model, data)
        _set_joint_dict(model, data, qdict)
        mujoco.mj_forward(model, data)
        contacts = []
        for i in range(data.ncon):
            c = data.contact[i]
            if c.dist < -1e-4:  # genuine penetration > 0.1 mm
                g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1))
                g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2))
                contacts.append((g1, g2, float(c.dist) * 1000.0))
        print(f"  Pose [{label:12s}]: ncon={data.ncon}, penetrations(>0.1mm)={len(contacts)}")
        for g1, g2, d_mm in contacts:
            print(f"    ! {g1} <-> {g2} (dist={d_mm:.2f} mm)")
        return len(contacts)

    pen_zero = check_pose("zero_open", {j: 0.0 for j in HAND_JOINT_NAMES})
    pen_cage = check_pose("default_cage", REORIENT_DEFAULT_JOINT_POS)

    # Index abduction checks:
    # Real CAD STL check shows straight index+middle touch at ~-3.3 deg (and -3.02 mm at -5 deg).
    # Therefore:
    #   -3.0 deg straight MUST be collision-free;
    #   -5.0 deg with middle finger flexed (0.5 rad) MUST be collision-free;
    #   +17.0 deg max abduction MUST be collision-free;
    #   -5.0 deg straight SHOULD actively detect finger2<->finger3 contact (proving self-collision works!).
    q_abd_neg3 = {j: 0.0 for j in HAND_JOINT_NAMES}
    q_abd_neg3["right_hand_index_bend_joint"] = math.radians(-3.0)
    pen_abd_neg3 = check_pose("idx_abd_-3d", q_abd_neg3)

    q_abd_neg5_flex = {j: 0.0 for j in HAND_JOINT_NAMES}
    q_abd_neg5_flex["right_hand_index_bend_joint"] = JOINT_LIMITS_RAD["right_hand_index_bend_joint"][0]
    q_abd_neg5_flex["right_hand_mid_joint1"] = 0.5
    pen_abd_neg5_flex = check_pose("idx_-5d_mflx", q_abd_neg5_flex)

    q_abd_max = {j: 0.0 for j in HAND_JOINT_NAMES}
    q_abd_max["right_hand_index_bend_joint"] = JOINT_LIMITS_RAD["right_hand_index_bend_joint"][1]
    pen_abd_max = check_pose("idx_abd_+17d", q_abd_max)

    q_abd_neg5_straight = {j: 0.0 for j in HAND_JOINT_NAMES}
    q_abd_neg5_straight["right_hand_index_bend_joint"] = JOINT_LIMITS_RAD["right_hand_index_bend_joint"][0]
    pen_abd_touch = check_pose("idx_-5d_str*", q_abd_neg5_straight)

    assert (
        pen_zero == 0
        and pen_cage == 0
        and pen_abd_neg3 == 0
        and pen_abd_neg5_flex == 0
        and pen_abd_max == 0
    ), "Unexpected resting/cage/abduction self-collision detected! Tune capsule radii/offsets."
    assert pen_abd_touch > 0, "Expected real physical touch between straight index (-5 deg) and middle!"
    print("  PASS: Zero resting/cage/valid-abduction self-collisions (and finger-finger contact is active)!")


def audit_capsule_fit(model: mujoco.MjModel) -> None:
    print("\n=== 3. CAPSULE-TO-STL GEOMETRIC FIT AUDIT (mm) ===")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def pt_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-12:
            return np.linalg.norm(pts - a, axis=-1)
        t = np.clip(((pts - a) @ ab) / ab2, 0.0, 1.0)
        proj = a + t[:, None] * ab[None, :]
        return np.linalg.norm(pts - proj, axis=-1)

    for bid in range(2, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        # Collect all visual STL vertices in body local frame
        vis_pts = []
        col_capsules = []
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) != bid:
                continue
            if int(model.geom_group[gid]) == 2 and int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(model.geom_dataid[gid])
                v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
                # Convert mesh vertices to body local frame via world transform
                v_w = v @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
                v_b = (v_w - data.xpos[bid]) @ data.xmat[bid].reshape(3, 3)
                vis_pts.append(v_b)
            elif int(model.geom_group[gid]) == 3 and int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                # Capsule endpoints in body local frame
                pos_b = model.geom_pos[gid]
                q = model.geom_quat[gid]
                mat = np.zeros(9)
                mujoco.mju_quat2Mat(mat, q)
                z_axis = mat.reshape(3, 3)[:, 2]
                r, hl = float(model.geom_size[gid, 0]), float(model.geom_size[gid, 1])
                col_capsules.append((pos_b - hl * z_axis, pos_b + hl * z_axis, r))
        if not vis_pts or not col_capsules:
            continue
        pts = np.vstack(vis_pts)
        # Minimum signed distance to union of capsules (negative = inside capsule, positive = outside)
        sdist = np.full(len(pts), np.inf)
        for a, b, r in col_capsules:
            sdist = np.minimum(sdist, pt_to_segment_dist(pts, a, b) - r)
        # Focus on outer surface vertices:
        #   - all vertices (includes proximal hinge clevis ears tucked inside joints)
        #   - working contact surface (distal of joint axle: y>0.004 for thumb, z>0.004 for 4 fingers)
        out_mm = np.maximum(sdist, 0.0) * 1000.0
        p50 = float(np.median(np.abs(sdist))) * 1000.0
        work_mask = pts[:, 1] > 0.004 if "thumb" in bname else pts[:, 2] > 0.004
        work_sd = sdist[work_mask] if work_mask.any() else sdist
        work_out_mm = np.maximum(work_sd, 0.0) * 1000.0
        work_p50 = float(np.median(np.abs(work_sd))) * 1000.0
        work_p95 = float(np.percentile(work_out_mm, 95))
        work_max = float(work_out_mm.max())
        print(
            f"  {bname:30s} | caps={len(col_capsules)} | "
            f"work_med_|sd|={work_p50:4.2f}mm | work_p95_out={work_p95:4.2f}mm | "
            f"work_max_out={work_max:4.2f}mm | all_med={p50:4.2f}mm"
        )


def build_test_scene(
    edge_m: float | None = None,
    mass_kg: float = DEFAULT_CUBE_MASS_KG,
    timestep: float = 0.002,
    integrator: str = "implicitfast",
    overlay_mode: bool = False,
) -> mujoco.MjModel:
    scene = mujoco.MjSpec()
    scene.option.timestep = timestep
    scene.option.integrator = (
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        if integrator == "implicitfast"
        else mujoco.mjtIntegrator.mjINT_EULER
    )
    if integrator == "euler":
        scene.option.iterations = 10
        scene.option.ls_iterations = 20
        scene.option.disableflags = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    else:
        scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        scene.option.impratio = 10.0

    scene.visual.headlight.diffuse = [0.75, 0.75, 0.75]
    scene.visual.headlight.ambient = [0.35, 0.35, 0.35]
    scene.visual.global_.offwidth = 1280
    scene.visual.global_.offheight = 960

    # Checkerboard ground plane & lights
    tex = scene.add_texture(
        name="grid_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.22, 0.24, 0.28],
        rgb2=[0.16, 0.18, 0.22],
        width=512,
        height=512,
    )
    mat = scene.add_material(name="grid_mat", texrepeat=[8, 8], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    scene.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.05],
        material="grid_mat",
        group=0,
    )
    scene.worldbody.add_light(pos=[0.6, 0.4, 1.4], dir=[-0.3, -0.2, -1.0], diffuse=[0.8, 0.8, 0.8])
    scene.worldbody.add_light(pos=[-0.6, -0.5, 1.0], dir=[0.4, 0.3, -0.8], diffuse=[0.4, 0.4, 0.45])

    # Attach XHand Right palm-up
    hand_spec = load_xhand_right_spec()
    if overlay_mode:
        # Make visual meshes translucent grey so collision capsules shine right through
        for m in hand_spec.materials:
            m.rgba = [0.70, 0.72, 0.76, 0.24]
    hand_frame = scene.worldbody.add_frame(pos=list(PALM_UP_ROOT_POS), quat=list(PALM_UP_ROOT_QUAT))
    scene.attach(hand_spec, frame=hand_frame, prefix="robot/")

    # Attach parameterized cube with freejoint
    if edge_m is not None:
        cube_spec = load_cube_spec(edge_m=edge_m, mass_kg=mass_kg)
        cube_spec.worldbody.first_body().add_freejoint(name="cube_freejoint")
        # Keep bottom face clearance consistent with DEFAULT_CUBE_SPAWN_POS (cup_2 fingertip cup)
        spawn_z = DEFAULT_CUBE_SPAWN_POS[2] + (edge_m - DEFAULT_CUBE_EDGE_M) / 2.0
        spawn_pos = [DEFAULT_CUBE_SPAWN_POS[0], DEFAULT_CUBE_SPAWN_POS[1], spawn_z]
        cube_frame = scene.worldbody.add_frame(pos=spawn_pos, quat=list(DEFAULT_CUBE_SPAWN_QUAT))
        scene.attach(cube_spec, frame=cube_frame, prefix="object/")

    return scene.compile()


def audit_cube_workspace() -> dict[int, tuple[mujoco.MjModel, mujoco.MjData]]:
    print("\n=== 4. CUBE SIZE WORKSPACE & GRAVITY-SETTLE AUDIT (50–64 mm) ===")
    saved_states: dict[int, tuple[mujoco.MjModel, mujoco.MjData]] = {}
    sizes_mm = (50, 54, 56, 58, 60, 64)

    for mode_name, dt, integ in (
        ("CPU_implicitfast_500Hz", 0.002, "implicitfast"),
        ("GPU_implicitfast_200Hz", 0.005, "implicitfast"),
    ):
        print(f"\n  --- Solver: {mode_name} ---")
        print(
            f"  {'Edge':>6s} | {'Settled':>7s} | {'t0Pen(mm)':>9s} | {'Δpos(mm)':>8s} | {'Height(mm)':>10s} | "
            f"{'FingCon':>7s} | {'MaxPen(mm)':>10s} | {'TorqueSat%':>10s}"
        )
        for mm in sizes_mm:
            edge = mm / 1000.0
            model = build_test_scene(edge_m=edge, mass_kg=DEFAULT_CUBE_MASS_KG, timestep=dt, integrator=integ)
            data = mujoco.MjData(model)
            _set_joint_dict(model, data, REORIENT_DEFAULT_JOINT_POS, prefix="robot/")
            mujoco.mj_forward(model, data)

            cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object/reorient_cube")
            palm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot/right_palm_center")
            cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "object/cube_col")

            t0_pen_mm = 0.0
            for i in range(data.ncon):
                c = data.contact[i]
                if cube_gid in (int(c.geom1), int(c.geom2)):
                    t0_pen_mm = max(t0_pen_mm, max(0.0, -float(c.dist)) * 1000.0)

            init_pos = data.xpos[cube_bid].copy()
            n_steps = int(round(3.0 / dt))
            max_pen_mm = t0_pen_mm
            max_sat = 0.0
            for _ in range(n_steps):
                mujoco.mj_step(model, data)
                for i in range(data.ncon):
                    c = data.contact[i]
                    if cube_gid in (int(c.geom1), int(c.geom2)):
                        max_pen_mm = max(max_pen_mm, max(0.0, -float(c.dist)) * 1000.0)
                sat = float(np.max(np.abs(data.actuator_force) / np.maximum(np.abs(model.actuator_forcerange[:, 1]), 1e-6)))
                max_sat = max(max_sat, sat)

            final_pos = data.xpos[cube_bid]
            palm_pos = data.site_xpos[palm_sid]
            drift_mm = float(np.linalg.norm(final_pos[:2] - init_pos[:2])) * 1000.0
            height_above_palm_mm = float(final_pos[2] - palm_pos[2]) * 1000.0

            # Count distinct fingers touching cube at steady state
            fingers_touching = set()
            for i in range(data.ncon):
                c = data.contact[i]
                if cube_gid in (int(c.geom1), int(c.geom2)):
                    other = int(c.geom2) if int(c.geom1) == cube_gid else int(c.geom1)
                    gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                    for f in range(1, 6):
                        if f"finger{f}" in gname:
                            fingers_touching.add(f)

            palm_xy_mm = float(np.linalg.norm(final_pos[:2] - palm_pos[:2])) * 1000.0
            settled = (
                (final_pos[2] > palm_pos[2] + 0.01)
                and (palm_xy_mm < 75.0)
                and (drift_mm < 55.0)
                and np.isfinite(final_pos).all()
            )
            print(
                f"  {mm:4d}mm | {'OK' if settled else 'DROP':>7s} | {t0_pen_mm:9.2f} | {drift_mm:8.1f} | "
                f"{height_above_palm_mm:10.1f} | {len(fingers_touching):7d} | {max_pen_mm:10.2f} | {max_sat*100:9.1f}%"
            )
            if mm in (54, 56, 58, 60):
                assert settled, f"Cube {mm}mm failed to settle under {mode_name}!"
                assert t0_pen_mm < 0.2, f"Cube {mm}mm spawned intersecting hand ({t0_pen_mm:.2f} mm)!"
            if mode_name == "CPU_implicitfast_500Hz" and mm in (54, 56, 58, 60):
                saved_states[mm] = (model, data)

    return saved_states


def _render_view(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    lookat: tuple[float, float, float],
    distance: float,
    azimuth: float,
    elevation: float,
    show_groups: tuple[int, ...] = (0, 1, 2),
    show_sites: bool = False,
    width: int = 640,
    height: int = 480,
) -> Image.Image:
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1 if g in show_groups else 0
    for s in range(6):
        opt.sitegroup[s] = 1 if (show_sites and s == 4) else 0
    renderer.update_scene(data, camera=cam, scene_option=opt)
    rgb = renderer.render()
    renderer.close()
    return Image.fromarray(rgb)


def _make_2x2_grid(panels: list[tuple[str, Image.Image]], out_path: Path) -> None:
    w, h = panels[0][1].size
    canvas = Image.new("RGB", (w * 2, h * 2), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    positions = [(0, 0), (w, 0), (0, h), (w, h)]
    for (title, img), (x, y) in zip(panels, positions):
        canvas.paste(img, (x, y))
        draw.rectangle([x + 8, y + 8, x + 360, y + 34], fill=(15, 15, 20))
        draw.text((x + 16, y + 14), title, fill=(240, 245, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"  Saved render: {out_path}")


def render_inspection_sheets(saved_cubes: dict[int, tuple[mujoco.MjModel, mujoco.MjData]]) -> list[Path]:
    print("\n=== 5. RENDERING MULTI-VIEW INSPECTION SHEETS ===")
    outputs: list[Path] = []
    lookat = (0.095, -0.005, 0.285)

    # Sheet 1: Visual overview (open pose + cage pose + sites)
    m_vis = build_test_scene(edge_m=None, overlay_mode=False)
    d_vis = mujoco.MjData(m_vis)
    _set_joint_dict(m_vis, d_vis, {j: 0.0 for j in HAND_JOINT_NAMES}, prefix="robot/")
    mujoco.mj_forward(m_vis, d_vis)
    p1 = _render_view(m_vis, d_vis, lookat=lookat, distance=0.34, azimuth=135, elevation=-32, show_groups=(0, 2), show_sites=True)
    p2 = _render_view(m_vis, d_vis, lookat=lookat, distance=0.32, azimuth=90, elevation=-85, show_groups=(0, 2), show_sites=True)

    _set_joint_dict(m_vis, d_vis, REORIENT_DEFAULT_JOINT_POS, prefix="robot/")
    mujoco.mj_forward(m_vis, d_vis)
    p3 = _render_view(m_vis, d_vis, lookat=lookat, distance=0.32, azimuth=135, elevation=-28, show_groups=(0, 2), show_sites=True)
    p4 = _render_view(m_vis, d_vis, lookat=lookat, distance=0.32, azimuth=225, elevation=-22, show_groups=(0, 2), show_sites=True)

    f1 = RENDER_DIR / "01_visual_overview.png"
    _make_2x2_grid(
        [
            ("Open Pose + Sites (Oblique)", p1),
            ("Open Pose + Sites (Top-Down Palm)", p2),
            ("Default Cage Pose (Thumb Side)", p3),
            ("Default Cage Pose (Pinky Side)", p4),
        ],
        f1,
    )
    outputs.append(f1)

    # Sheet 2: Collision overlay (translucent grey STL + colored capsules/tactile pads/palm hull)
    m_ov = build_test_scene(edge_m=None, overlay_mode=True)
    d_ov = mujoco.MjData(m_ov)
    _set_joint_dict(m_ov, d_ov, {j: 0.0 for j in HAND_JOINT_NAMES}, prefix="robot/")
    mujoco.mj_forward(m_ov, d_ov)
    o1 = _render_view(m_ov, d_ov, lookat=lookat, distance=0.30, azimuth=90, elevation=-85, show_groups=(0, 2, 3))
    o2 = _render_view(m_ov, d_ov, lookat=lookat, distance=0.30, azimuth=180, elevation=-8, show_groups=(0, 2, 3))
    o3 = _render_view(m_ov, d_ov, lookat=lookat, distance=0.30, azimuth=0, elevation=-8, show_groups=(0, 2, 3))
    _set_joint_dict(m_ov, d_ov, REORIENT_DEFAULT_JOINT_POS, prefix="robot/")
    mujoco.mj_forward(m_ov, d_ov)
    o4 = _render_view(m_ov, d_ov, lookat=lookat, distance=0.30, azimuth=135, elevation=-28, show_groups=(0, 2, 3))

    f2 = RENDER_DIR / "02_collision_overlay.png"
    _make_2x2_grid(
        [
            ("Collision Overlay: Top-Down (Orange=Pads)", o1),
            ("Collision Overlay: Front Fingertips", o2),
            ("Collision Overlay: Wrist-End Cross-Section", o3),
            ("Collision Overlay: Cage Pose", o4),
        ],
        f2,
    )
    outputs.append(f2)

    # Sheet 3: Cube workspace comparison (54 / 56 / 58 / 60 mm settled at t=3.0s)
    cube_panels = []
    for mm in (54, 56, 58, 60):
        m_c, d_c = saved_cubes[mm]
        img = _render_view(m_c, d_c, lookat=(0.09, -0.005, 0.30), distance=0.30, azimuth=135, elevation=-32, show_groups=(0, 2))
        cube_panels.append((f"Cube {mm}mm Settled (t=3.0s, 60g)", img))
    f3 = RENDER_DIR / "03_cube_workspace_grid.png"
    _make_2x2_grid(cube_panels, f3)
    outputs.append(f3)
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify XHand 1 Right Hand RL MJCF")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(XHAND_RIGHT_XML))
    audit_static(model)
    audit_self_collisions(model)
    audit_capsule_fit(model)
    saved_cubes = audit_cube_workspace()
    if not args.no_render:
        render_inspection_sheets(saved_cubes)
    print("\nALL M1 AUTOMATED CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
