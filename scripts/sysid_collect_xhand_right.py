#!/usr/bin/env python3
"""M2 XHand 1 Right Hand 50 Hz Actuator System Identification Collector.

Modes:
  1. Dry-run (default) : Prints stage plan, margins, per-stage excitation richness (no hardware).
  2. --sim-verify      : Plays full 5-stage 50 Hz trajectory in offline MuJoCo, asserts ZERO
                         self-collisions across all ticks, and renders a 2x2 extreme-pose preview.
  3. --execute         : Runs live 50 Hz RS485 SysID on physical XHand Right with per-tick safety
                         checks, smooth C2 homing/parking (<=0.45 rad/s), and PASSIVE_MODE=0 teardown.

Usage:
  # Local Mac offline verification + visual preview:
  /opt/anaconda3/bin/python3 scripts/sysid_collect_xhand_right.py --sim-verify

  # Robot host live recording (matching MORLA xhand_adapter_right.yaml profile):
  python3 scripts/sysid_collect_xhand_right.py --execute --kp 80 --kd 0 --tor-max 400 --output-dir ~/xhand_sysid_runs/kp80_kd0_ma400
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir():
    sys.path.insert(0, str(SRC_DIR))

from xhand_reorient.sysid.excitation import (  # noqa: E402
    HW_LOWER,
    HW_UPPER,
    JOINT_NAMES_12,
    SYSID_HOME_Q,
    SYSID_LO,
    SYSID_HI,
    SYSID_PARK_Q,
    _blend_segment,
    build_xhand_sysid_plan,
)


def print_plan_summary(summary: dict) -> None:
    print(f"\n=== XHAND RIGHT 50Hz SYSID PLAN ({summary['total_steps']} steps / {summary['total_duration_s']} s) ===")
    print(
        f"  Hardware margins: lower >= {summary['min_hw_lower_margin_rad']:.3f} rad | "
        f"upper >= {summary['min_hw_upper_margin_rad']:.3f} rad"
    )
    print(f"  {'Stage':18s} | {'Dur(s)':>6s} | {'MinPTP':>7s} | {'MedPTP':>7s} | {'MaxPTP':>7s} | {'MaxVel':>8s}")
    for name, st in summary["stage_stats"].items():
        print(
            f"  {name:18s} | {st['duration_s']:6.2f} | {st['min_ptp_rad']:7.3f} | "
            f"{st['median_ptp_rad']:7.3f} | {st['max_ptp_rad']:7.3f} | {st['max_peak_vel_rads']:7.2f}"
        )


def run_sim_verify(q_traj: np.ndarray, segments, summary: dict, preview_path: Path) -> int:
    import mujoco
    from PIL import Image, ImageDraw
    from xhand_reorient.assets.xhand_right_cfg import load_xhand_right_spec
    from xhand_reorient.assets.xhand_right_constants import (
        HAND_JOINT_NAMES,
        PALM_UP_ROOT_POS,
        PALM_UP_ROOT_QUAT,
    )

    print("\n=== OFFLINE MUJOCO SELF-COLLISION & EXTREME-POSE VERIFICATION ===")
    scene = mujoco.MjSpec()
    scene.option.timestep = 0.002
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    scene.visual.headlight.diffuse = [0.75, 0.75, 0.75]
    scene.visual.headlight.ambient = [0.35, 0.35, 0.35]
    scene.visual.global_.offwidth = 1280
    scene.visual.global_.offheight = 960
    scene.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], rgba=[0.18, 0.20, 0.24, 1.0], group=0
    )
    scene.worldbody.add_light(pos=[0.6, 0.4, 1.4], dir=[-0.3, -0.2, -1.0], diffuse=[0.8, 0.8, 0.8])
    hand_frame = scene.worldbody.add_frame(pos=list(PALM_UP_ROOT_POS), quat=list(PALM_UP_ROOT_QUAT))
    scene.attach(load_xhand_right_spec(), frame=hand_frame, prefix="robot/")
    model = scene.compile()
    data = mujoco.MjData(model)

    j_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{jn}")] for jn in HAND_JOINT_NAMES]
    a_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/act_{jn}") for jn in HAND_JOINT_NAMES]

    # 1. Kinematic sweep check across every planned command + worst-case corners
    max_pen_mm = 0.0
    worst_pair = ""
    worst_step = -1
    corners = np.vstack([q_traj, SYSID_LO[None, :], SYSID_HI[None, :], SYSID_PARK_Q[None, :]])
    for k in range(len(corners)):
        for j in range(12):
            data.qpos[j_qpos[j]] = corners[k, j]
        mujoco.mj_forward(model, data)
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.dist < -1e-4:
                pen = -float(c.dist) * 1000.0
                if pen > max_pen_mm:
                    max_pen_mm = pen
                    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1))
                    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2))
                    worst_pair = f"{g1} <-> {g2}"
                    worst_step = k

    print(f"  Kinematic sweep ({len(corners)} poses incl. box corners): max_penetration = {max_pen_mm:.3f} mm")
    if max_pen_mm > 0.1:
        print(f"  FAIL: Self-collision detected at idx={worst_step}: {worst_pair} ({max_pen_mm:.2f} mm)")
        return 1

    # 2. Closed-loop dynamic rollout check (10 substeps @ 500 Hz per 50 Hz tick)
    mujoco.mj_resetData(model, data)
    for j in range(12):
        data.qpos[j_qpos[j]] = SYSID_HOME_Q[j]
        data.ctrl[a_ids[j]] = SYSID_HOME_Q[j]
    mujoco.mj_forward(model, data)
    dyn_max_pen = 0.0
    for k in range(len(q_traj)):
        for j in range(12):
            data.ctrl[a_ids[j]] = q_traj[k, j]
        for _ in range(10):
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                c = data.contact[ci]
                if c.dist < -1e-4:
                    dyn_max_pen = max(dyn_max_pen, -float(c.dist) * 1000.0)
    print(f"  Closed-loop 50Hz dynamic rollout ({len(q_traj)} ticks): max_penetration = {dyn_max_pen:.3f} mm")
    assert dyn_max_pen < 0.1, f"Dynamic self-collision detected: {dyn_max_pen:.2f} mm"
    print("  PASS: ZERO self-collisions across entire kinematic & dynamic SysID sweep!")

    # 3. Render 2x2 extreme-pose preview sheet
    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.09, -0.005, 0.29)
    cam.distance = 0.34
    cam.azimuth = 135
    cam.elevation = -28
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1 if g in (0, 2) else 0

    poses = [
        ("1. Park Pose (Safe Open)", SYSID_PARK_Q),
        ("2. SysID Home Pose", SYSID_HOME_Q),
        ("3. Min Box Corner (SYSID_LO)", SYSID_LO),
        ("4. Max Box Corner (SYSID_HI)", SYSID_HI),
    ]
    canvas = Image.new("RGB", (1280, 960), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    locs = [(0, 0), (640, 0), (0, 480), (640, 480)]
    for (title, q), (x, y) in zip(poses, locs):
        mujoco.mj_resetData(model, data)
        for j in range(12):
            data.qpos[j_qpos[j]] = q[j]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam, scene_option=opt)
        img = Image.fromarray(renderer.render())
        canvas.paste(img, (x, y))
        draw.rectangle([x + 8, y + 8, x + 360, y + 34], fill=(15, 15, 20))
        draw.text((x + 16, y + 14), title, fill=(240, 245, 255))
    renderer.close()
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(preview_path)
    print(f"  Saved SysID extreme-pose preview: {preview_path}")
    return 0


def run_live_hardware(
    q_traj: np.ndarray,
    segments,
    summary: dict,
    *,
    port: str,
    baud: int,
    kp: int,
    ki: int,
    kd: int,
    tor_max: int,
    hz: float,
    output_dir: Path,
) -> int:
    from xhand_controller import xhand_control

    # Ensure single process owns serial port
    chk = subprocess.run(["fuser", port], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if chk.returncode == 0:
        print(f"ABORT: {port} is already held by another process! Stop other drivers first.", file=sys.stderr)
        return 2

    stop_requested = False

    def _sig_handler(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[SIGNAL {signum}] Smooth stop & park requested...", flush=True)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    ctrl = xhand_control.XHandControl()
    opened = False
    hid = 0

    def make_cmd(q_vec: np.ndarray, mode: int, kp_v: int, ki_v: int, kd_v: int, tor_v: int):
        cmd = xhand_control.HandCommand_t()
        q_safe = np.clip(q_vec, HW_LOWER + 0.015, HW_UPPER - 0.015)
        for i in range(12):
            fc = cmd.finger_command[i]
            fc.id = i
            fc.mode = int(mode)
            fc.kp = int(kp_v)
            fc.ki = int(ki_v)
            fc.kd = int(kd_v)
            fc.position = float(q_safe[i])
            fc.tor_max = int(tor_v)
        return cmd, q_safe

    def send_and_read(cmd):
        t0 = time.perf_counter()
        ew = ctrl.send_command(hid, cmd)
        er, st = ctrl.read_state(hid, False)
        t1 = time.perf_counter()
        return ew, er, st, t0, t1

    def extract_state(st):
        q = np.array([float(st.finger_state[i].position) for i in range(12)], dtype=np.float64)
        dq = np.array([float(st.finger_state[i].default5) / 1000.0 for i in range(12)], dtype=np.float64)
        cur = np.array([float(st.finger_state[i].torque) for i in range(12)], dtype=np.float64)
        tmp = np.array([int(st.finger_state[i].temperature) for i in range(12)], dtype=np.int32)
        err_sum = sum(
            int(st.finger_state[i].commboard_err)
            + int(st.finger_state[i].jonitboard_err)
            + int(st.finger_state[i].tipboard_err)
            for i in range(12)
        )
        return q, dq, cur, tmp, err_sum

    def smooth_move_to(q_target: np.ndarray, max_speed: float = 0.40, soft_ramp_tor: bool = False):
        """Read current pose safely (zero step jump!) and C2-blend to q_target at <= max_speed rad/s."""
        er_now, st_now = ctrl.read_state(hid, False)
        if er_now.error_code != 0:
            return
        q_cur = np.array([float(st_now.finger_state[i].position) for i in range(12)], dtype=np.float64)
        if not np.isfinite(q_cur).all():
            return
        dist = float(np.max(np.abs(q_target - q_cur)))
        dur = max(1.2, dist / max_speed)
        traj = _blend_segment(q_cur, q_target, dur, hz)
        period = 1.0 / hz
        next_t = time.perf_counter()
        for idx, q_step in enumerate(traj):
            tor_use = int(min(tor_max, 150 + (tor_max - 150) * min(1.0, idx / max(1, int(0.35 * hz))))) if soft_ramp_tor else tor_max
            cmd, _ = make_cmd(q_step, 3, kp, ki, kd, tor_use)
            send_and_read(cmd)
            next_t += period
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()

    def safe_teardown():
        if not opened:
            return
        print("\n=== SAFE TEARDOWN: SMOOTH PARK + PASSIVE_MODE=0 ===", flush=True)
        try:
            er_now, st_now = ctrl.read_state(hid, False)
            if er_now.error_code == 0:
                q_cur = np.array([float(st_now.finger_state[i].position) for i in range(12)], dtype=np.float64)
                if np.isfinite(q_cur).all():
                    dist = float(np.max(np.abs(SYSID_PARK_Q - q_cur)))
                    dur = max(1.2, dist / 0.40)
                    traj = _blend_segment(q_cur, SYSID_PARK_Q, dur, hz)
                    period = 1.0 / hz
                    next_t = time.perf_counter()
                    for q_step in traj:
                        cmd, _ = make_cmd(q_step, 3, kp, ki, kd, min(tor_max, 300))
                        send_and_read(cmd)
                        next_t += period
                        rem = next_t - time.perf_counter()
                        if rem > 0:
                            time.sleep(rem)
                        else:
                            next_t = time.perf_counter()
            # Switch all 12 joints to PASSIVE_MODE=0 (zero torque)
            passive_cmd, _ = make_cmd(SYSID_PARK_Q, 0, 0, 0, 0, 0)
            for _ in range(8):
                send_and_read(passive_cmd)
                time.sleep(0.02)
            print("  Parked smoothly and switched to PASSIVE_MODE=0.", flush=True)
        except Exception as exc:
            print(f"  WARN during teardown: {exc}", file=sys.stderr)
        finally:
            ctrl.close_device()
            print("  RS485 port closed.", flush=True)

    aborted = False
    abort_reason = ""
    try:
        print(f"\n=== 1. OPENING XHAND RIGHT RS485 ({port} @ {baud}) ===", flush=True)
        err = ctrl.open_serial(port, baud)
        if err.error_code != 0:
            print(f"FAIL open_serial: {err.error_code} {err.error_message}", file=sys.stderr)
            return 1
        opened = True
        ids = ctrl.list_hands_id()
        if not ids:
            print("FAIL: No hand responded on RS485", file=sys.stderr)
            return 1
        hid = ids[0]
        _, htype = ctrl.get_hand_type(hid)
        _, hsn = ctrl.get_serial_number(hid)
        _, hfw = ctrl.read_version(hid, 0x80 | hid)
        sdk_ver = ctrl.get_sdk_version()
        print(f"  Connected: id={hid} type={htype!r} sn={hsn!r} palm_fw={hfw!r} sdk={sdk_ver!r}", flush=True)
        if str(htype).upper() != "R":
            print(f"ABORT: Expected Right hand ('R'), got {htype!r}!", file=sys.stderr)
            return 1

        # Warmup 6 passive ticks to flush first-frame CRC (PIT-005)
        passive_cmd, _ = make_cmd(np.zeros(12), 0, 0, 0, 0, 0)
        st_init = None
        for _ in range(6):
            ew, er, st, _, _ = send_and_read(passive_cmd)
            if ew.error_code == 0 and er.error_code == 0:
                st_init = st
            time.sleep(0.02)
        if st_init is None:
            print("FAIL: Could not read valid initial state after warmup", file=sys.stderr)
            return 1
        q_init, _, _, tmp_init, err_init = extract_state(st_init)
        print(f"  q_init (rad): {np.round(q_init, 3).tolist()}", flush=True)
        print(f"  hw_err_sum={err_init} | temp_raw_range=[{tmp_init.min()}, {tmp_init.max()}]", flush=True)
        if err_init != 0 or not np.isfinite(q_init).all():
            print("ABORT: Initial hardware error or non-finite q_init!", file=sys.stderr)
            return 1

        # Smooth C2 homing to SYSID_HOME_Q
        print(
            f"\n=== 2. SMOOTH HOMING -> SYSID_HOME_Q (mode=3 kp={kp} ki={ki} kd={kd} tor_max={tor_max} mA) ===",
            flush=True,
        )
        smooth_move_to(SYSID_HOME_Q, max_speed=0.42, soft_ramp_tor=True)
        # Hold 0.8s at home to settle
        home_cmd, _ = make_cmd(SYSID_HOME_Q, 3, kp, ki, kd, tor_max)
        for _ in range(int(0.8 * hz)):
            if stop_requested:
                break
            send_and_read(home_cmd)
            time.sleep(1.0 / hz)

        # Main 50 Hz synchronized excitation & telemetry loop
        n_total = len(q_traj)
        t_cmd_arr = np.zeros(n_total, dtype=np.float64)
        t_obs_arr = np.zeros(n_total, dtype=np.float64)
        io_ms_arr = np.zeros(n_total, dtype=np.float64)
        q_cmd_arr = np.zeros((n_total, 12), dtype=np.float64)
        q_meas_arr = np.zeros((n_total, 12), dtype=np.float64)
        dq_meas_arr = np.zeros((n_total, 12), dtype=np.float64)
        cur_ma_arr = np.zeros((n_total, 12), dtype=np.float64)
        temp_arr = np.zeros((n_total, 12), dtype=np.int32)
        comm_err_arr = np.zeros(n_total, dtype=np.int32)

        seg_by_idx = {}
        for s in segments:
            seg_by_idx[s.idx0] = s.name

        print(f"\n=== 3. EXECUTING 5-STAGE 50Hz SYSID ({n_total} ticks = {n_total/hz:.1f}s) ===", flush=True)
        period = 1.0 / hz
        t_base = time.perf_counter()
        next_t = t_base
        consec_errs = 0
        recorded = 0

        for k in range(n_total):
            if stop_requested:
                aborted = True
                abort_reason = "operator_signal"
                break
            if k in seg_by_idx:
                print(f"  -> Stage [{seg_by_idx[k]}] @ t={k/hz:5.2f}s (tick {k}/{n_total})", flush=True)

            cmd, q_safe = make_cmd(q_traj[k], 3, kp, ki, kd, tor_max)
            ew, er, st, t0, t1 = send_and_read(cmd)
            io_ms = (t1 - t0) * 1000.0

            q_m, dq_m, cur_m, tmp_m, hw_err = extract_state(st)
            t_cmd_arr[k] = t0 - t_base
            t_obs_arr[k] = t1 - t_base
            io_ms_arr[k] = io_ms
            q_cmd_arr[k] = q_safe
            q_meas_arr[k] = q_m
            dq_meas_arr[k] = dq_m
            cur_ma_arr[k] = cur_m
            temp_arr[k] = tmp_m
            c_err = int(ew.error_code != 0) + int(er.error_code != 0) + int(hw_err != 0)
            comm_err_arr[k] = c_err
            recorded = k + 1

            if c_err > 0 or not np.isfinite(q_m).all():
                consec_errs += 1
                if consec_errs >= 3:
                    aborted = True
                    abort_reason = f"hw_or_comm_error_at_tick_{k} (ew={ew.error_code}, er={er.error_code}, hw={hw_err})"
                    print(f"  ABORT: {abort_reason}", file=sys.stderr)
                    break
            else:
                consec_errs = 0

            next_t += period
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()

        # Trim if aborted early
        t_cmd_arr = t_cmd_arr[:recorded]
        t_obs_arr = t_obs_arr[:recorded]
        io_ms_arr = io_ms_arr[:recorded]
        q_cmd_arr = q_cmd_arr[:recorded]
        q_meas_arr = q_meas_arr[:recorded]
        dq_meas_arr = dq_meas_arr[:recorded]
        cur_ma_arr = cur_ma_arr[:recorded]
        temp_arr = temp_arr[:recorded]
        comm_err_arr = comm_err_arr[:recorded]

        # Save outputs BEFORE teardown finishes? No, save right after loop (fast ~5ms) then park cleanly!
        output_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "port": port,
            "baud": baud,
            "hand_id": int(hid),
            "hand_type": str(htype),
            "serial_number": str(hsn),
            "palm_firmware": str(hfw),
            "sdk_version": str(sdk_ver),
            "profile": {"mode": 3, "kp": kp, "ki": ki, "kd": kd, "tor_max_ma": tor_max},
            "hz": hz,
            "recorded_ticks": int(recorded),
            "planned_ticks": int(n_total),
            "aborted": bool(aborted),
            "abort_reason": abort_reason,
            "joint_names": list(JOINT_NAMES_12),
            "io_ms_mean": round(float(io_ms_arr.mean()), 3) if recorded else 0.0,
            "io_ms_p95": round(float(np.percentile(io_ms_arr, 95)), 3) if recorded else 0.0,
            "io_ms_max": round(float(io_ms_arr.max()), 3) if recorded else 0.0,
            "overruns_gt_20ms": int(np.sum(io_ms_arr > 20.0)),
            "comm_err_ticks": int(np.sum(comm_err_arr > 0)),
        }
        npz_path = output_dir / "right_telemetry.npz"
        np.savez(
            npz_path,
            t_cmd=t_cmd_arr,
            t_obs=t_obs_arr,
            io_ms=io_ms_arr,
            q_cmd=q_cmd_arr,
            q_meas=q_meas_arr,
            dq_meas=dq_meas_arr,
            current_ma=cur_ma_arr,
            temp_raw=temp_arr,
            comm_err=comm_err_arr,
            metadata_json=np.array(json.dumps(meta)),
            aborted=np.array(aborted),
        )
        (output_dir / "segments.json").write_text(json.dumps(summary["segments"], indent=2), encoding="utf-8")
        (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Quick live diagnostics
        dt_actual = np.diff(t_cmd_arr) * 1000.0
        track_err = np.sqrt(np.mean((q_meas_arr - q_cmd_arr) ** 2, axis=0))
        print(f"\n=== 4. RECORDING SUMMARY ({npz_path}) ===")
        print(
            f"  Ticks: {recorded}/{n_total} | aborted={aborted} | comm_errs={meta['comm_err_ticks']}\n"
            f"  IO ms: mean={meta['io_ms_mean']:.2f} p95={meta['io_ms_p95']:.2f} max={meta['io_ms_max']:.2f} | "
            f"overruns(>20ms)={meta['overruns_gt_20ms']}\n"
            f"  Loop dt ms: mean={dt_actual.mean():.2f} p95={np.percentile(dt_actual,95):.2f} max={dt_actual.max():.2f}\n"
            f"  Max |current_ma| per joint: {np.round(np.max(np.abs(cur_ma_arr), axis=0), 0).astype(int).tolist()}\n"
            f"  Raw tracking RMSE (q_meas vs q_cmd, rad): {np.round(track_err, 3).tolist()}"
        )
        # Repeatability floor right away if complete
        if not aborted:
            s_val = next(s for s in segments if s.kind == "validation")
            s_rep = next(s for s in segments if s.kind == "repeat")
            rep_diff = q_meas_arr[s_val.idx0 : s_val.idx1] - q_meas_arr[s_rep.idx0 : s_rep.idx1]
            rep_floor = np.sqrt(np.mean(rep_diff**2, axis=0)) / np.sqrt(2.0)
            print(f"  Hardware repeatability floor (mrad): {np.round(rep_floor * 1000.0, 2).tolist()} (mean={rep_floor.mean()*1000:.2f} mrad)")
        return 1 if aborted else 0
    finally:
        safe_teardown()


def main() -> int:
    ap = argparse.ArgumentParser(description="XHand Right 50Hz SysID Excitation & Collector")
    ap.add_argument("--sim-verify", action="store_true", help="Verify zero self-collision in offline MuJoCo + render preview")
    ap.add_argument("--execute", action="store_true", help="Execute live on physical XHand Right over RS485")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=3000000)
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--kp", type=int, default=80, help="Firmware kp (default 80 matching MORLA xhand_adapter_right.yaml)")
    ap.add_argument("--ki", type=int, default=0)
    ap.add_argument("--kd", type=int, default=0)
    ap.add_argument("--tor-max", type=int, default=400, help="Firmware current cap in mA (default 400)")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "sysid" / "kp80_kd0_ma400",
    )
    ap.add_argument(
        "--preview-path",
        type=Path,
        default=REPO_ROOT / "assets" / "robots" / "xhand_right" / "verify_renders" / "04_sysid_extreme_poses.png",
    )
    args = ap.parse_args()

    q_traj, segments, summary = build_xhand_sysid_plan(hz=args.hz)
    print_plan_summary(summary)

    if args.sim_verify:
        return run_sim_verify(q_traj, segments, summary, args.preview_path)
    if args.execute:
        return run_live_hardware(
            q_traj,
            segments,
            summary,
            port=args.port,
            baud=args.baud,
            kp=args.kp,
            ki=args.ki,
            kd=args.kd,
            tor_max=args.tor_max,
            hz=args.hz,
            output_dir=args.output_dir,
        )
    print("\n[DRY-RUN COMPLETE] Pass --sim-verify (offline MuJoCo check) or --execute (live robot host).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
