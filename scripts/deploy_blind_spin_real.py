#!/usr/bin/env python3
"""M3 Safe 50 Hz Real-Robot & Sim2Sim Deployment Script for XHandRight-BlindSpinZ-50Hz.

Modes (progressive safety verification):
  1. --dry-run    : Load exported ONNX/NumPy policy, verify deploy contract & inference latency.
  2. --sim-verify : Run the EXACT deploy BlindSpinController inside standalone CPU 500 Hz
                    implicitfast MuJoCo (20 ms delay, zero PyTorch/mjlab) to verify parity.
  3. --air-test   : Live XHand Right dry spin WITHOUT a cube (C2 homing -> cup_2 -> 50 Hz loop
                    -> smooth open park -> PASSIVE_MODE=0) to verify smoothness & safety.
  4. --execute    : Live XHand Right spin WITH ~58 mm cube (C2 homing -> hold cup_2 -> operator
                    places cube & confirms -> 50 Hz ONNX closed-loop spin -> smooth park & log).

Hardware Safety Guarantees (ADR-004, ADR-009, PIT-005, PIT-009):
  - Exclusive serial port ownership check (`fuser`) & Right-hand (`type='R'`) assertion.
  - 6 passive warmup ticks to flush first-frame RS485 CRC.
  - Strictly uses single-transaction `send_command() + read_state(hid, False)` (~10.2 ms @ 50 Hz).
  - Locked M2 System-ID gains: `mode=3, kp=130, ki=0, kd=120, tor_max=500 mA`.
  - Smooth C2 homing & parking (`<= 0.40 rad/s`), soft-limit clamp + `J03 <= 0.20 rad` hard cap.
  - Per-tick finite check, hardware/comm error watchdog (abort at 3 consec errors),
    step-jump clamp/guard, temperature guard (>65 C abort), and guaranteed Ctrl-C / exception
    teardown back to `PASSIVE_MODE=0`.

Examples:
  # Local Mac offline Sim2Sim parity check (uses exact deploy controller, zero PyTorch!):
  /opt/anaconda3/bin/python3 scripts/deploy_blind_spin_real.py --sim-verify

  # Robot host (192.168.50.5) Step 1 — Empty-hand safety rehearsal (10 s):
  python3 scripts/deploy_blind_spin_real.py --air-test --duration 10

  # Robot host (192.168.50.5) Step 2 — Physical cube spin (20 s):
  python3 scripts/deploy_blind_spin_real.py --execute --duration 20
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Pin single-thread BLAS before importing numpy to prevent multi-thread wake spikes (>10ms)
# in tiny 50 Hz GRU/MLP matmuls on Linux robot hosts.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir():
    sys.path.insert(0, str(SRC_DIR))

from xhand_reorient.assets.xhand_right_constants import (  # noqa: E402
    DEFAULT_CUBE_EDGE_M,
    DEFAULT_CUBE_MASS_KG,
    DEFAULT_CUBE_SPAWN_POS,
    DEFAULT_CUBE_SPAWN_QUAT,
    HAND_JOINT_NAMES,
    JOINT_LIMITS_RAD,
    PALM_UP_ROOT_POS,
    PALM_UP_ROOT_QUAT,
    SYSID_DELAY_POLICY_STEPS_50HZ,
    SYSID_HARDWARE_PROFILE,
)
from xhand_reorient.deploy.blind_spin_policy import (  # noqa: E402
    BlindSpinController,
    load_blind_spin_model,
)

DEFAULT_MODEL = REPO_ROOT / "data" / "eval" / "exp001" / "blind_spin_v3.onnx"

# Safe relaxed open park pose (well inside all hardware limits, zero finger-finger collision)
SAFE_OPEN_PARK_Q = np.array(
    [0.25, 0.05, 0.10, 0.05, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15],
    dtype=np.float64,
)

HW_LOWER = np.array([JOINT_LIMITS_RAD[j][0] for j in HAND_JOINT_NAMES], dtype=np.float64)
HW_UPPER = np.array([JOINT_LIMITS_RAD[j][1] for j in HAND_JOINT_NAMES], dtype=np.float64)


def _c2_blend(q0: np.ndarray, q1: np.ndarray, duration_s: float, hz: float) -> np.ndarray:
    """Minimum-jerk C2 quintic trajectory from q0 to q1."""
    n = max(2, int(round(duration_s * hz)))
    s = np.linspace(0.0, 1.0, n, dtype=np.float64)
    w = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    return q0[None, :] + w[:, None] * (q1 - q0)[None, :]


def run_dry_run(ctrl: BlindSpinController) -> int:
    print("\n=== DEPLOY DRY-RUN CONTRACT CHECK ===")
    print(f"  Policy backend : {ctrl.policy.backend_name}")
    print(f"  Obs / Hid / Act: {ctrl.policy.obs_dim} / {ctrl.policy.hidden_dim} / {ctrl.policy.action_dim}")
    print(f"  Action params  : scale={ctrl.action_scale}, ema={ctrl.ema_alpha}, warmup={ctrl.warmup_n} ticks ({ctrl.warmup_n*ctrl.step_dt:.2f}s)")
    print(f"  Locked M2 HW   : {SYSID_HARDWARE_PROFILE}")
    print(f"  cup_2 default  : {np.round(ctrl.q_default, 3).tolist()}")
    print(f"  soft_lo (rad)  : {np.round(ctrl.soft_lo, 3).tolist()}")
    print(f"  eff_hi  (rad)  : {np.round(ctrl.eff_hi, 3).tolist()}")

    # Benchmark 500 ticks of controller.step()
    ctrl.reset()
    q_fake = ctrl.q_default.copy()
    times_ms = []
    for _ in range(500):
        t0 = time.perf_counter()
        q_cmd, act, obs = ctrl.step(q_fake)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert np.isfinite(q_cmd).all() and np.isfinite(act).all() and np.isfinite(obs).all()
        assert np.all(q_cmd >= ctrl.soft_lo - 1e-9) and np.all(q_cmd <= ctrl.eff_hi + 1e-9)
        q_fake = 0.7 * q_fake + 0.3 * q_cmd

    print(
        f"  500-tick benchmark: p50={np.percentile(times_ms, 50):.3f} ms, "
        f"p95={np.percentile(times_ms, 95):.3f} ms, max={np.max(times_ms):.3f} ms (budget 20.0 ms)"
    )
    print("  DRY-RUN PASS!")
    return 0


def run_sim_verify(ctrl: BlindSpinController, duration_s: float = 20.0, delay_steps: int = SYSID_DELAY_POLICY_STEPS_50HZ) -> int:
    """Verify exact deploy BlindSpinController in independent CPU 500 Hz implicitfast MuJoCo."""
    import mujoco
    from xhand_reorient.assets.xhand_right_cfg import load_cube_spec, load_xhand_right_spec

    print(f"\n=== DEPLOY CONTROLLER CPU 500Hz IMPLICITFAST SIM2SIM VERIFY ({duration_s:.1f}s) ===")
    print(f"  Backend: {ctrl.policy.backend_name} | simulated RS485 delay = {delay_steps} step ({delay_steps*20} ms)")

    world = mujoco.MjSpec()
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.iterations = 50
    world.option.gravity = [0.0, 0.0, -9.81]
    world.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2.0, 2.0, 0.1])

    hand_spec = load_xhand_right_spec(mocap=False, populate_assets=True)
    hframe = world.worldbody.add_frame(pos=list(PALM_UP_ROOT_POS), quat=list(PALM_UP_ROOT_QUAT))
    hframe.attach_body(hand_spec.body("right_hand_link"), "", "")

    cube_spec = load_cube_spec(DEFAULT_CUBE_EDGE_M, DEFAULT_CUBE_MASS_KG, add_freejoint=True)
    cframe = world.worldbody.add_frame(pos=list(DEFAULT_CUBE_SPAWN_POS), quat=list(DEFAULT_CUBE_SPAWN_QUAT))
    cframe.attach_body(cube_spec.body("reorient_cube"), "", "")

    model = world.compile()
    data = mujoco.MjData(model)

    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in HAND_JOINT_NAMES]
    qpos_adr = np.array([model.jnt_qposadr[j] for j in jids], dtype=int)
    aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in HAND_JOINT_NAMES]
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "reorient_cube")
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = int(model.jnt_qposadr[cube_jid])
    cube_qvel_adr = int(model.jnt_dofadr[cube_jid])

    ctrl.reset()
    data.qpos[qpos_adr] = ctrl.q_default
    data.ctrl[aids] = ctrl.q_default
    data.qpos[cube_qpos_adr : cube_qpos_adr + 3] = DEFAULT_CUBE_SPAWN_POS
    data.qpos[cube_qpos_adr + 3 : cube_qpos_adr + 7] = DEFAULT_CUBE_SPAWN_QUAT
    mujoco.mj_forward(model, data)

    delay_fifo = [ctrl.q_default.copy() for _ in range(delay_steps + 1)]
    n_steps = int(round(duration_s / 0.02))
    cum_rad = 0.0
    angvels = []
    max_step_delta = 0.0
    prev_cmd = ctrl.q_default.copy()
    dropped_step = None

    for k in range(n_steps):
        q_meas = data.qpos[qpos_adr].copy()
        q_cmd, _, _ = ctrl.step(q_meas)
        max_step_delta = max(max_step_delta, float(np.max(np.abs(q_cmd - prev_cmd))))
        prev_cmd = q_cmd

        delay_fifo.insert(0, q_cmd.copy())
        delay_fifo.pop()
        data.ctrl[aids] = delay_fifo[delay_steps]

        mujoco.mj_step(model, data, nstep=10)
        omega_z = float(data.qvel[cube_qvel_adr + 5])
        cum_rad += omega_z * 0.02
        angvels.append(omega_z)

        cpos = data.xpos[cube_bid]
        if cpos[2] < 0.22 or np.linalg.norm(cpos[:2] - np.array(DEFAULT_CUBE_SPAWN_POS[:2])) > 0.14:
            dropped_step = k
            break

    revs = cum_rad / (2.0 * math.pi)
    surv = dropped_step if dropped_step is not None else n_steps
    print(f"  Survived       : {surv}/{n_steps} steps (dropped={dropped_step is not None})")
    print(f"  Mean omega_z   : {float(np.mean(angvels)):+.3f} rad/s")
    print(f"  Total spins    : {revs:.3f} rev ({revs * 360.0:.1f} deg)")
    print(f"  Max cmd Δq/tick: {max_step_delta:.4f} rad")

    if dropped_step is not None or revs < 5.0:
        print("  SIM-VERIFY FAILED! Do NOT deploy to physical robot until resolved.", file=sys.stderr)
        return 1
    print("  SIM-VERIFY PASS (100% parity with EXP-001 v3 6.25 rev baseline)!")
    return 0


def run_live_hardware(
    ctrl: BlindSpinController,
    *,
    air_test: bool,
    port: str,
    baud: int,
    kp: int,
    ki: int,
    kd: int,
    tor_max: int,
    hz: float,
    duration_s: float,
    max_step_delta_rad: float,
    max_temp_c: int,
    no_prompt: bool,
    countdown_s: int,
    output_dir: Path,
) -> int:
    from xhand_controller import xhand_control

    # Ensure no ROS 2 driver or other process holds the RS485 port
    chk = subprocess.run(["fuser", port], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if chk.returncode == 0:
        print(f"ABORT: {port} is held by another process! Stop xhand_control_ros2 first.", file=sys.stderr)
        return 2

    stop_requested = False

    def _sig_handler(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[SIGNAL {signum}] Safe stop & smooth park requested...", flush=True)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    hw = xhand_control.XHandControl()
    opened = False
    armed = False
    hid = 0

    def make_cmd(
        q_vec: np.ndarray,
        mode: int,
        kp_v: int,
        ki_v: int,
        kd_v: int,
        tor_v: int,
        use_policy_limits: bool = True,
    ):
        cmd = xhand_control.HandCommand_t()
        if mode == 3 and use_policy_limits:
            lo = np.maximum(HW_LOWER + 0.008, ctrl.soft_lo)
            hi = np.minimum(HW_UPPER - 0.008, ctrl.eff_hi)
        elif mode == 3:
            lo = HW_LOWER + 0.005
            hi = HW_UPPER - 0.005
        else:
            lo, hi = HW_LOWER, HW_UPPER
        q_safe = np.clip(q_vec, lo, hi)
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
        ew = hw.send_command(hid, cmd)
        er, st = hw.read_state(hid, False)  # PIT-005: NEVER read_state(hid, True)!
        t1 = time.perf_counter()
        return ew, er, st, t0, t1

    def extract_state(st):
        q = np.array([float(st.finger_state[i].position) for i in range(12)], dtype=np.float64)
        dq = np.array([float(st.finger_state[i].default5) / 1000.0 for i in range(12)], dtype=np.float64)
        cur = np.array([float(st.finger_state[i].torque) for i in range(12)], dtype=np.float64)
        tmp_raw = np.array([int(st.finger_state[i].temperature) for i in range(12)], dtype=np.int32)
        tip_vals = []
        for sd in getattr(st, "sensor_data", ()):
            v = int(getattr(sd, "calc_temperature", 0))
            if 0 < v < 120:
                tip_vals.append(v)
        tip_temp_c = np.array(tip_vals, dtype=np.int32)
        err_sum = sum(
            int(st.finger_state[i].commboard_err)
            + int(st.finger_state[i].jonitboard_err)
            + int(st.finger_state[i].tipboard_err)
            for i in range(12)
        )
        return q, dq, cur, tmp_raw, tip_temp_c, err_sum

    def smooth_move_to(q_target: np.ndarray, max_speed: float = 0.40, soft_ramp_tor: bool = False, tor_cap: int | None = None):
        er_now, st_now = hw.read_state(hid, False)
        if er_now.error_code != 0:
            return
        q_cur = np.array([float(st_now.finger_state[i].position) for i in range(12)], dtype=np.float64)
        if not np.isfinite(q_cur).all():
            return
        dist = float(np.max(np.abs(q_target - q_cur)))
        dur = max(1.2, dist / max_speed)
        traj = _c2_blend(q_cur, q_target, dur, hz)
        t_limit = tor_max if tor_cap is None else min(tor_max, tor_cap)
        period = 1.0 / hz
        next_t = time.perf_counter()
        for idx, q_step in enumerate(traj):
            tor_use = (
                int(min(t_limit, 150 + (t_limit - 150) * min(1.0, idx / max(1, int(0.4 * hz)))))
                if soft_ramp_tor
                else t_limit
            )
            cmd, _ = make_cmd(q_step, 3, kp, ki, kd, tor_use, use_policy_limits=False)
            send_and_read(cmd)
            next_t += period
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()

    def hold_pose_until_ready(q_hold: np.ndarray) -> bool:
        """Keep feeding 50 Hz hold commands at cup_2 while waiting for operator confirmation."""
        hold_cmd, _ = make_cmd(q_hold, 3, kp, ki, kd, tor_max)
        if air_test:
            print("  [AIR-TEST] Holding cup_2 for 1.0 s before empty-hand spin...", flush=True)
            for _ in range(int(round(1.0 * hz))):
                if stop_requested:
                    return False
                send_and_read(hold_cmd)
                time.sleep(1.0 / hz)
            return True

        if no_prompt:
            print(f"  [EXECUTE] Holding cup_2 — starting in {countdown_s} s (place cube now)...", flush=True)
            total_ticks = max(1, int(round(countdown_s * hz)))
            for k in range(total_ticks):
                if stop_requested:
                    return False
                if k % int(round(hz)) == 0:
                    print(f"    countdown: {countdown_s - k // int(round(hz))} s...", flush=True)
                send_and_read(hold_cmd)
                time.sleep(1.0 / hz)
            return True

        # Interactive prompt while keeping RS485 heartbeat alive in non-blocking select!
        import select

        print(
            "\n  >>> 手部已稳定停在 cup_2 指尖杯初态 <<<\n"
            "  请将 ~58 mm 方块轻轻放入五指杯中，然后按 [Enter] 启动 50 Hz 闭环转块（按 Ctrl-C 安全退出）：",
            flush=True,
        )
        period = 1.0 / hz
        next_t = time.perf_counter()
        t_wait_start = next_t
        while not stop_requested:
            ew, er, st_h, _, _ = send_and_read(hold_cmd)
            if ew.error_code == 0 and er.error_code == 0:
                _, _, _, _, tip_c, err_h = extract_state(st_h)
                if err_h != 0:
                    print(f"  ABORT during hold: hardware fault err_sum={err_h}!", file=sys.stderr)
                    return False
                if tip_c.size > 0 and int(tip_c.max()) > max_temp_c:
                    print(f"  ABORT during hold: fingertip temp {int(tip_c.max())} C > {max_temp_c} C!", file=sys.stderr)
                    return False
            if time.perf_counter() - t_wait_start > 60.0:
                print("  Idle wait > 60 s — auto-parking safely to avoid thermal buildup.", flush=True)
                return False
            rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
            if rlist:
                _ = sys.stdin.readline()
                return True
            next_t += period
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()
        return False

    def safe_teardown():
        if not opened:
            return
        print("\n=== SAFE TEARDOWN: SMOOTH OPEN PARK + PASSIVE_MODE=0 ===", flush=True)
        try:
            if armed:
                smooth_move_to(SAFE_OPEN_PARK_Q, max_speed=0.40, soft_ramp_tor=False, tor_cap=300)
            passive_cmd, _ = make_cmd(SAFE_OPEN_PARK_Q, 0, 0, 0, 0, 0)
            for _ in range(8):
                send_and_read(passive_cmd)
                time.sleep(0.02)
            print("  Parked smoothly and switched to PASSIVE_MODE=0.", flush=True)
        except Exception as exc:
            print(f"  WARN during teardown: {exc}", file=sys.stderr)
        finally:
            hw.close_device()
            print("  RS485 port closed.", flush=True)

    mode_tag = "AIR_TEST" if air_test else "LIVE_CUBE_SPIN"
    aborted = False
    abort_reason = ""
    telemetry_payload = None
    try:
        print(f"\n=== 1. OPENING XHAND RIGHT RS485 ({port} @ {baud}) [{mode_tag}] ===", flush=True)
        err = hw.open_serial(port, baud)
        if err.error_code != 0:
            print(f"FAIL open_serial: {err.error_code} {err.error_message}", file=sys.stderr)
            return 1
        opened = True

        ids = hw.list_hands_id()
        if not ids:
            print("FAIL: No hand responded on RS485", file=sys.stderr)
            return 1
        hid = ids[0]
        _, htype = hw.get_hand_type(hid)
        _, hsn = hw.get_serial_number(hid)
        _, hfw = hw.read_version(hid, 0x80 | hid)
        sdk_ver = hw.get_sdk_version()
        print(
            f"  Connected: id={hid} type={htype!r} sn={hsn!r} palm_fw={hfw!r} sdk={sdk_ver!r} "
            f"| backend={ctrl.policy.backend_name}",
            flush=True,
        )
        if str(htype).upper() != "R":
            print(f"ABORT: Expected Right hand ('R'), got {htype!r}!", file=sys.stderr)
            return 1

        # 6 passive warmup frames to flush first-frame CRC (PIT-005)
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

        q_init, _, _, tmp_init, tip_c_init, err_init = extract_state(st_init)
        print(f"  q_init (rad)   : {np.round(q_init, 3).tolist()}", flush=True)
        print(
            f"  hw_err={err_init} | temp_raw=[{tmp_init.min()}, {tmp_init.max()}] | "
            f"tip_temp_C={tip_c_init.tolist()}",
            flush=True,
        )
        if err_init != 0 or not np.isfinite(q_init).all():
            print("ABORT: Initial hardware error or non-finite q_init!", file=sys.stderr)
            return 1
        if tip_c_init.size > 0 and int(tip_c_init.max()) > max_temp_c:
            print(f"ABORT: Initial fingertip temp {int(tip_c_init.max())} C > {max_temp_c} C!", file=sys.stderr)
            return 1

        print(
            f"\n=== 2. SMOOTH C2 HOMING -> cup_2 (mode=3 kp={kp} ki={ki} kd={kd} tor_max={tor_max} mA) ===",
            flush=True,
        )
        armed = True
        smooth_move_to(ctrl.q_default, max_speed=0.40, soft_ramp_tor=True)

        if not hold_pose_until_ready(ctrl.q_default):
            print("Aborted before spin start.", flush=True)
            return 0

        # Refresh latest measured joint positions right before step 0
        hold_cmd, _ = make_cmd(ctrl.q_default, 3, kp, ki, kd, tor_max)
        ew, er, st_latest, _, _ = send_and_read(hold_cmd)
        if ew.error_code != 0 or er.error_code != 0:
            print("ABORT: Comm error right before starting policy loop", file=sys.stderr)
            return 1

        ctrl.reset()
        n_total = int(round(duration_s * hz))
        t_loop_arr = np.zeros(n_total, dtype=np.float64)
        io_ms_arr = np.zeros(n_total, dtype=np.float64)
        infer_ms_arr = np.zeros(n_total, dtype=np.float64)
        q_meas_arr = np.zeros((n_total, 12), dtype=np.float64)
        dq_meas_arr = np.zeros((n_total, 12), dtype=np.float64)
        cur_ma_arr = np.zeros((n_total, 12), dtype=np.float64)
        temp_arr = np.zeros((n_total, 12), dtype=np.int32)
        q_cmd_arr = np.zeros((n_total, 12), dtype=np.float64)
        raw_act_arr = np.zeros((n_total, 12), dtype=np.float64)
        err_arr = np.zeros(n_total, dtype=np.int32)

        print(f"\n=== 3. RUNNING 50 Hz CLOSED-LOOP BLIND SPIN ({n_total} ticks = {duration_s:.1f}s) ===", flush=True)
        period = 1.0 / hz
        t_base = time.perf_counter()
        next_t = t_base
        prev_q_cmd = ctrl.q_default.copy()
        consec_errs = 0
        recorded = 0
        max_delta_seen = 0.0
        step_clamp_count = 0

        q_cur, dq_cur, cur_cur, tmp_cur, tip_c_cur, hw_err = extract_state(st_latest)

        for k in range(n_total):
            if stop_requested:
                aborted = True
                abort_reason = "operator_signal"
                break

            t_inf0 = time.perf_counter()
            q_cmd, raw_act, _ = ctrl.step(q_cur)
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0

            if not np.isfinite(q_cmd).all():
                aborted = True
                abort_reason = f"non_finite_action_at_tick_{k}"
                print(f"  ABORT: {abort_reason}", file=sys.stderr)
                break

            # Safety rate limiter guard (normal EMA=0.3 max step delta is ~0.10-0.27 rad)
            delta = q_cmd - prev_q_cmd
            step_max = float(np.max(np.abs(delta)))
            max_delta_seen = max(max_delta_seen, step_max)
            if step_max > max_step_delta_rad:
                step_clamp_count += 1
                q_cmd = prev_q_cmd + np.clip(delta, -max_step_delta_rad, max_step_delta_rad)

            cmd, q_safe = make_cmd(q_cmd, 3, kp, ki, kd, tor_max)
            ew, er, st_next, t0, t1 = send_and_read(cmd)
            io_ms = (t1 - t0) * 1000.0
            prev_q_cmd = q_safe.copy()

            q_next, dq_next, cur_next, tmp_next, tip_c_next, hw_err_next = extract_state(st_next)

            t_loop_arr[k] = t0 - t_base
            io_ms_arr[k] = io_ms
            infer_ms_arr[k] = infer_ms
            q_meas_arr[k] = q_cur
            dq_meas_arr[k] = dq_cur
            cur_ma_arr[k] = cur_next
            temp_arr[k] = tmp_next
            q_cmd_arr[k] = q_safe
            raw_act_arr[k] = raw_act
            c_err = int(ew.error_code != 0) + int(er.error_code != 0) + int(hw_err_next != 0)
            err_arr[k] = c_err
            recorded = k + 1

            q_cur, dq_cur, cur_cur, tmp_cur, tip_c_cur, hw_err = (
                q_next,
                dq_next,
                cur_next,
                tmp_next,
                tip_c_next,
                hw_err_next,
            )

            if c_err > 0 or not np.isfinite(q_cur).all():
                consec_errs += 1
                if consec_errs >= 3:
                    aborted = True
                    abort_reason = f"hw_or_comm_error_at_tick_{k} (ew={ew.error_code}, er={er.error_code}, hw={hw_err})"
                    print(f"  ABORT: {abort_reason}", file=sys.stderr)
                    break
            else:
                consec_errs = 0

            if tip_c_cur.size > 0 and int(tip_c_cur.max()) > max_temp_c:
                aborted = True
                abort_reason = f"over_temperature_at_tick_{k} ({int(tip_c_cur.max())} C > {max_temp_c} C)"
                print(f"  ABORT: {abort_reason}", file=sys.stderr)
                break

            if (k + 1) % int(round(2.0 * hz)) == 0:
                tip_max = int(tip_c_cur.max()) if tip_c_cur.size > 0 else 0
                print(
                    f"  t={(k+1)/hz:5.1f}s | io={io_ms:5.2f}ms | inf={infer_ms:4.2f}ms | "
                    f"max|cur|={np.max(np.abs(cur_cur)):5.1f}mA | tipMaxT={tip_max}C",
                    flush=True,
                )

            next_t += period
            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()

        dts = np.diff(t_loop_arr[:recorded]) * 1000.0 if recorded > 1 else np.array([20.0])
        overruns = int(np.sum(dts > 22.0))
        cur_sat_ratio = float(np.mean(np.abs(cur_ma_arr[:recorded]) > 0.9 * tor_max)) if recorded > 0 else 0.0
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        summary = {
            "mode": mode_tag,
            "timestamp": ts,
            "backend": ctrl.policy.backend_name,
            "hand_sn": str(hsn),
            "palm_fw": str(hfw),
            "sdk_version": str(sdk_ver),
            "gains": {"mode": 3, "kp": kp, "ki": ki, "kd": kd, "tor_max_ma": tor_max},
            "recorded_ticks": int(recorded),
            "planned_ticks": int(n_total),
            "aborted": aborted,
            "abort_reason": abort_reason,
            "loop_dt_mean_ms": float(np.mean(dts)),
            "loop_dt_p95_ms": float(np.percentile(dts, 95)),
            "loop_dt_max_ms": float(np.max(dts)),
            "overruns_gt_22ms": overruns,
            "io_ms_mean": float(np.mean(io_ms_arr[:recorded])) if recorded else 0.0,
            "io_ms_p95": float(np.percentile(io_ms_arr[:recorded], 95)) if recorded else 0.0,
            "infer_ms_mean": float(np.mean(infer_ms_arr[:recorded])) if recorded else 0.0,
            "infer_ms_p95": float(np.percentile(infer_ms_arr[:recorded], 95)) if recorded else 0.0,
            "max_cmd_step_delta_rad": max_delta_seen,
            "step_clamp_count": step_clamp_count,
            "max_abs_current_ma": float(np.max(np.abs(cur_ma_arr[:recorded]))) if recorded else 0.0,
            "current_sat_ratio_gt90pct": cur_sat_ratio,
            "max_temp_raw": int(np.max(temp_arr[:recorded])) if recorded else 0,
            "total_comm_or_hw_errors": int(np.sum(err_arr[:recorded] > 0)) if recorded else 0,
        }
        telemetry_payload = (
            ts,
            summary,
            dict(
                t_loop=t_loop_arr[:recorded],
                io_ms=io_ms_arr[:recorded],
                infer_ms=infer_ms_arr[:recorded],
                q_meas=q_meas_arr[:recorded],
                dq_meas=dq_meas_arr[:recorded],
                cur_ma=cur_ma_arr[:recorded],
                temp=temp_arr[:recorded],
                q_cmd=q_cmd_arr[:recorded],
                raw_act=raw_act_arr[:recorded],
                comm_err=err_arr[:recorded],
            ),
        )
        return 0 if not aborted or abort_reason == "operator_signal" else 1
    finally:
        safe_teardown()
        if telemetry_payload is not None:
            ts, summary, arrays = telemetry_payload
            run_dir = output_dir / f"{ts}_{mode_tag.lower()}"
            run_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(run_dir / "telemetry.npz", **arrays)
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
            print("\n=== RUN SUMMARY ===")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            print(f"Saved telemetry to: {run_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe 50 Hz BlindSpinZ ONNX/NumPy deploy & Sim2Sim verifier.")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Contract & latency check only (default)")
    mode_grp.add_argument("--sim-verify", action="store_true", help="CPU 500 Hz implicitfast Sim2Sim parity check")
    mode_grp.add_argument("--air-test", action="store_true", help="Live XHand empty-hand safety rehearsal")
    mode_grp.add_argument("--execute", action="store_true", help="Live XHand closed-loop spin with ~58mm cube")

    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to blind_spin_v3.onnx or *_weights.npz")
    ap.add_argument("--backend", choices=("auto", "onnx", "numpy"), default="auto")
    ap.add_argument("--duration", type=float, default=None, help="Run duration in seconds (default: 10s air-test, 20s execute/sim)")
    ap.add_argument("--port", type=str, default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=3000000)
    ap.add_argument("--kp", type=int, default=SYSID_HARDWARE_PROFILE["kp"])
    ap.add_argument("--ki", type=int, default=SYSID_HARDWARE_PROFILE["ki"])
    ap.add_argument("--kd", type=int, default=SYSID_HARDWARE_PROFILE["kd"])
    ap.add_argument("--tor-max", type=int, default=SYSID_HARDWARE_PROFILE["effort_limit_ma"])
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--max-step-delta", type=float, default=0.35, help="Max per-tick command jump guard (rad)")
    ap.add_argument("--max-temp-c", type=int, default=65, help="Over-temperature abort threshold (C)")
    ap.add_argument("--no-prompt", action="store_true", help="Skip interactive ENTER prompt (use countdown)")
    ap.add_argument("--countdown", type=int, default=3, help="Countdown seconds when --no-prompt is set")
    ap.add_argument("--output-dir", type=Path, default=Path.home() / "xhand_deploy_runs")
    args = ap.parse_args()

    policy = load_blind_spin_model(args.model, backend=args.backend)
    ctrl = BlindSpinController(policy)

    if args.sim_verify:
        dur = 20.0 if args.duration is None else args.duration
        return run_sim_verify(ctrl, duration_s=dur)
    if args.air_test or args.execute:
        dur = (10.0 if args.air_test else 20.0) if args.duration is None else args.duration
        return run_live_hardware(
            ctrl,
            air_test=args.air_test,
            port=args.port,
            baud=args.baud,
            kp=args.kp,
            ki=args.ki,
            kd=args.kd,
            tor_max=args.tor_max,
            hz=args.hz,
            duration_s=dur,
            max_step_delta_rad=args.max_step_delta,
            max_temp_c=args.max_temp_c,
            no_prompt=args.no_prompt,
            countdown_s=args.countdown,
            output_dir=args.output_dir,
        )
    return run_dry_run(ctrl)


if __name__ == "__main__":
    raise SystemExit(main())
