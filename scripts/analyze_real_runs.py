#!/usr/bin/env python3
"""Deep Sim-vs-Real diagnostic analysis for XHandRight-BlindSpinZ-50Hz real-robot runs.

Compares:
  - Physical Air-Test (no cube)
  - Physical Live Cube Spin runs (telemetry.npz + summary.json)
  - Independent CPU 500 Hz implicitfast Sim2Sim baseline (exact deploy BlindSpinController)

Outputs detailed console metrics + 2 diagnostic PNG figures into the runs directory.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from xhand_reorient.assets.xhand_right_cfg import load_cube_spec, load_xhand_right_spec
from xhand_reorient.assets.xhand_right_constants import (
    DEFAULT_CUBE_EDGE_M,
    DEFAULT_CUBE_MASS_KG,
    DEFAULT_CUBE_SPAWN_POS,
    DEFAULT_CUBE_SPAWN_QUAT,
    HAND_JOINT_NAMES,
    HAND_JOINT_NAMES_SHORT,
    PALM_UP_ROOT_POS,
    PALM_UP_ROOT_QUAT,
    SYSID_ACTUATOR_PARAMS,
    SYSID_DELAY_POLICY_STEPS_50HZ,
)
from xhand_reorient.deploy.blind_spin_policy import (
    BlindSpinController,
    load_blind_spin_model,
)

REAL_RUNS_DIR = REPO_ROOT / "data" / "eval" / "exp001" / "real_runs"
MODEL_PATH = REPO_ROOT / "data" / "eval" / "exp001" / "blind_spin_v3.onnx"


def run_sim_reference(steps: int = 1000) -> dict[str, np.ndarray]:
    """Run exact deploy controller in CPU 500 Hz MuJoCo to get matched 1000-tick Sim telemetry."""
    policy = load_blind_spin_model(MODEL_PATH, backend="auto")
    ctrl = BlindSpinController(policy)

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
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = int(model.jnt_qposadr[cube_jid])
    cube_qvel_adr = int(model.jnt_dofadr[cube_jid])
    force_lim = np.array([SYSID_ACTUATOR_PARAMS[j]["forcerange"] for j in HAND_JOINT_NAMES], dtype=np.float64)

    ctrl.reset()
    data.qpos[qpos_adr] = ctrl.q_default
    data.ctrl[aids] = ctrl.q_default
    data.qpos[cube_qpos_adr : cube_qpos_adr + 3] = DEFAULT_CUBE_SPAWN_POS
    data.qpos[cube_qpos_adr + 3 : cube_qpos_adr + 7] = DEFAULT_CUBE_SPAWN_QUAT
    mujoco.mj_forward(model, data)

    delay_steps = SYSID_DELAY_POLICY_STEPS_50HZ
    delay_fifo = [ctrl.q_default.copy() for _ in range(delay_steps + 1)]

    q_meas = np.zeros((steps, 12))
    q_cmd = np.zeros((steps, 12))
    tau_ratio = np.zeros((steps, 12))
    omega_z = np.zeros(steps)

    for k in range(steps):
        q = data.qpos[qpos_adr].copy()
        qc, _, _ = ctrl.step(q)
        q_meas[k] = q
        q_cmd[k] = qc
        delay_fifo.insert(0, qc.copy())
        delay_fifo.pop()
        data.ctrl[aids] = delay_fifo[delay_steps]
        mujoco.mj_step(model, data, nstep=10)
        tau_ratio[k] = np.abs(data.actuator_force[aids]) / force_lim
        omega_z[k] = float(data.qvel[cube_qvel_adr + 5])

    return {
        "t_loop": np.arange(steps) * 0.02,
        "q_meas": q_meas,
        "q_cmd": q_cmd,
        "tau_ratio": tau_ratio,
        "omega_z": omega_z,
    }


def dominant_freq_hz(sig: np.ndarray, fs: float = 50.0) -> tuple[float, float]:
    """Return dominant frequency in [0.15, 4.0] Hz and its relative spectral power."""
    x = sig - np.mean(sig)
    if np.std(x) < 1e-4:
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    mask = (freqs >= 0.15) & (freqs <= 4.0)
    if not np.any(mask):
        return 0.0, 0.0
    sub_spec = spec[mask]
    sub_freqs = freqs[mask]
    idx = int(np.argmax(sub_spec))
    total = float(np.sum(spec[freqs >= 0.1])) + 1e-12
    return float(sub_freqs[idx]), float(sub_spec[idx] / total)


def analyze_run(name: str, data: dict, sim: dict) -> dict:
    q_m = data["q_meas"]
    q_c = data["q_cmd"]
    cur = data["cur_ma"]
    err = data["comm_err"]
    t = data["t_loop"]
    n = len(q_m)

    # 1-tick shifted tracking residual: q_cmd[k] takes effect in q_meas[k+2]
    track_err_rad = q_m[22:] - q_c[20:-2]
    per_joint_rmse = np.sqrt(np.mean(track_err_rad**2, axis=0)) * 1000.0  # mrad
    per_joint_bias = np.mean(track_err_rad, axis=0) * 1000.0  # signed mean residual (mrad)
    per_joint_span = q_m[20:].max(axis=0) - q_m[20:].min(axis=0)
    per_joint_cur_mean = np.mean(np.abs(cur[20:]), axis=0)
    per_joint_cur_p95 = np.percentile(np.abs(cur[20:]), 95, axis=0)
    per_joint_cur_max = np.max(np.abs(cur[20:]), axis=0)
    per_joint_gt500 = np.mean(np.abs(cur[20:]) > 500.0, axis=0) * 100.0

    # Windowed 2-second segmentation to see temporal phases (engaged vs stalled vs dropped!)
    print(f"\n==================== {name} (N={n}, T={t[-1]:.2f}s) ====================")
    if np.any(err > 0):
        err_ticks = np.where(err > 0)[0]
        print(f"  Comm/HW error ticks ({len(err_ticks)}): {err_ticks.tolist()} -> t={np.round(t[err_ticks], 2).tolist()} s")
    else:
        print("  Comm/HW error ticks: 0")

    print(
        f"  {'Joint':18s} | {'Span(rad)':9s} | {'SimSpan':7s} | {'RMSE(mrad)':10s} | "
        f"{'Bias(mrad)':10s} | {'|I|mean':7s} | {'|I|p95':6s} | {'|I|max':6s} | {'>500mA%':7s} | {'DomHz':5s}"
    )
    sim_span = sim["q_meas"][20:].max(axis=0) - sim["q_meas"][20:].min(axis=0)
    dom_freqs = []
    for j in range(12):
        f_dom, pwr = dominant_freq_hz(q_m[20:, j])
        dom_freqs.append((HAND_JOINT_NAMES_SHORT[j], f_dom, pwr))
        print(
            f"  J{j:02d}_{HAND_JOINT_NAMES_SHORT[j]:14s} | {per_joint_span[j]:9.3f} | {sim_span[j]:7.3f} | "
            f"{per_joint_rmse[j]:10.1f} | {per_joint_bias[j]:+10.1f} | "
            f"{per_joint_cur_mean[j]:7.1f} | {per_joint_cur_p95[j]:6.0f} | {per_joint_cur_max[j]:6.0f} | "
            f"{per_joint_gt500[j]:6.1f}% | {f_dom:5.2f}"
        )

    # 2-second temporal window profile
    print("\n  2-Second Temporal Profile (detects contact engagement, jams, or cube drop):")
    print(f"  {'Window(s)':11s} | {'mean|err|(mrad)':15s} | {'meanSum|I|(mA)':14s} | {'max|I|(mA)':10s} | {'|I|>500%':8s} | {'mean|dq|(rad/s)':15s} | {'maxJointCur':16s}")
    win = 100  # 2.0 s @ 50 Hz
    for w0 in range(0, n, win):
        w1 = min(n, w0 + win)
        if w1 - w0 < 10:
            continue
        seg_cur = np.abs(cur[w0:w1])
        seg_q = q_m[w0:w1]
        seg_qc = q_c[w0:w1]
        # align 1-tick
        if len(seg_q) > 2:
            seg_err = np.mean(np.abs(seg_q[2:] - seg_qc[:-2])) * 1000.0
            seg_dq = np.mean(np.abs(np.diff(seg_q, axis=0)) / 0.02)
        else:
            seg_err = 0.0
            seg_dq = 0.0
        top_j = int(np.argmax(seg_cur.mean(axis=0)))
        print(
            f"  [{w0*0.02:4.1f},{w1*0.02:4.1f}] | {seg_err:15.1f} | {seg_cur.sum(axis=1).mean():14.1f} | "
            f"{seg_cur.max():10.0f} | {np.mean(seg_cur > 500.0)*100:7.1f}% | {seg_dq:15.3f} | "
            f"J{top_j:02d}({seg_cur[:, top_j].mean():.0f}mA)"
        )

    return {
        "per_joint_rmse": per_joint_rmse,
        "per_joint_bias": per_joint_bias,
        "per_joint_span": per_joint_span,
        "per_joint_cur_mean": per_joint_cur_mean,
        "per_joint_cur_max": per_joint_cur_max,
        "dom_freqs": dom_freqs,
    }


def main() -> None:
    sim = run_sim_reference(steps=1000)
    print(f"Sim2Sim CPU 500Hz ref: mean omega_z={sim['omega_z'].mean():+.3f} rad/s, rev={sim['omega_z'].sum()*0.02/(2*math.pi):.3f}")
    sim_track_err = np.abs(sim["q_meas"][22:] - sim["q_cmd"][20:-2]).mean(axis=1) * 1000.0
    print(f"Sim2Sim mean |q_meas - q_cmd| = {sim_track_err.mean():.1f} mrad (p95={np.percentile(sim_track_err, 95):.1f} mrad)")
    sim_dom = [dominant_freq_hz(sim["q_meas"][20:, j])[0] for j in range(12)]
    print(f"Sim2Sim dominant joint freqs (Hz): {[round(x, 2) for x in sim_dom]}")

    runs = {}
    for sub in sorted(REAL_RUNS_DIR.iterdir()):
        if sub.is_dir() and (sub / "telemetry.npz").is_file():
            d = dict(np.load(sub / "telemetry.npz"))
            meta = json.loads((sub / "summary.json").read_text())
            runs[sub.name] = (d, meta)
            analyze_run(sub.name, d, sim)

    # Generate visual comparison figure
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
    colors = {
        "20261223_211553_air_test": "#7f8c8d",
        "20261224_073023_live_cube_spin": "#1f77b4",
        "20261224_073128_live_cube_spin": "#d62728",
    }
    labels = {
        "20261223_211553_air_test": "Air-Test (No Cube, 10s)",
        "20261224_073023_live_cube_spin": "Live Run 1 (07:30:23, Cube)",
        "20261224_073128_live_cube_spin": "Live Run 2 (07:31:28, Cube)",
    }

    # Panel 1: Sum of absolute currents across 12 joints
    ax = axes[0]
    for rname, (d, _) in runs.items():
        t = d["t_loop"]
        s_cur = np.abs(d["cur_ma"]).sum(axis=1)
        ax.plot(t, s_cur, label=labels.get(rname, rname), color=colors.get(rname), lw=1.2, alpha=0.9)
    ax.set_ylabel("Sum |Current| (mA)")
    ax.set_title("XHand Right EXP-001 v3: Real Cube-Spin Telemetry vs Air-Test vs CPU 500Hz Sim2Sim")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    # Panel 2: Mean |q_meas - q_cmd| tracking / contact residual (mrad)
    ax = axes[1]
    t_sim = sim["t_loop"][22:]
    ax.plot(t_sim, sim_track_err, label="CPU 500Hz Sim2Sim (6.30 rev)", color="#2ca02c", lw=1.5, ls="--")
    for rname, (d, _) in runs.items():
        t = d["t_loop"][22:]
        err_mrad = np.abs(d["q_meas"][22:] - d["q_cmd"][20:-2]).mean(axis=1) * 1000.0
        ax.plot(t, err_mrad, label=labels.get(rname, rname), color=colors.get(rname), lw=1.1, alpha=0.85)
    ax.set_ylabel("Mean |q - q_cmd| (mrad)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    # Panel 3: Key driving finger MCP angles (Thumb J00, Index J04, Ring J08) - Run 1 vs Sim
    ax = axes[2]
    r1_name = "20261224_073023_live_cube_spin"
    if r1_name in runs:
        d1 = runs[r1_name][0]
        ax.plot(sim["t_loop"], sim["q_meas"][:, 0], color="#2ca02c", ls="--", lw=1.0, label="Sim J00 thumb_bend")
        ax.plot(d1["t_loop"], d1["q_meas"][:, 0], color="#2ca02c", lw=1.3, label="Run1 J00 thumb_bend")
        ax.plot(sim["t_loop"], sim["q_meas"][:, 4], color="#1f77b4", ls="--", lw=1.0, label="Sim J04 index_1")
        ax.plot(d1["t_loop"], d1["q_meas"][:, 4], color="#1f77b4", lw=1.3, label="Run1 J04 index_1")
        ax.plot(sim["t_loop"], sim["q_meas"][:, 8], color="#ff7f0e", ls="--", lw=1.0, label="Sim J08 ring_1")
        ax.plot(d1["t_loop"], d1["q_meas"][:, 8], color="#ff7f0e", lw=1.3, label="Run1 J08 ring_1")
    ax.set_ylabel("Joint Pos (rad)")
    ax.set_title("Run 1 Driving Fingers vs Sim2Sim (Dashed = Sim, Solid = Real)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 4: Same 3 driving fingers for Run 2 vs Sim
    ax = axes[3]
    r2_name = "20261224_073128_live_cube_spin"
    if r2_name in runs:
        d2 = runs[r2_name][0]
        ax.plot(sim["t_loop"], sim["q_meas"][:, 0], color="#2ca02c", ls="--", lw=1.0, label="Sim J00 thumb_bend")
        ax.plot(d2["t_loop"], d2["q_meas"][:, 0], color="#2ca02c", lw=1.3, label="Run2 J00 thumb_bend")
        ax.plot(sim["t_loop"], sim["q_meas"][:, 4], color="#1f77b4", ls="--", lw=1.0, label="Sim J04 index_1")
        ax.plot(d2["t_loop"], d2["q_meas"][:, 4], color="#1f77b4", lw=1.3, label="Run2 J04 index_1")
        ax.plot(sim["t_loop"], sim["q_meas"][:, 8], color="#ff7f0e", ls="--", lw=1.0, label="Sim J08 ring_1")
        ax.plot(d2["t_loop"], d2["q_meas"][:, 8], color="#ff7f0e", lw=1.3, label="Run2 J08 ring_1")
    ax.set_ylabel("Joint Pos (rad)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Run 2 Driving Fingers vs Sim2Sim (Dashed = Sim, Solid = Real)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    plt.tight_layout()
    out_png = REAL_RUNS_DIR / "real_vs_sim_analysis.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"\nSaved comparison plot: {out_png}")


if __name__ == "__main__":
    main()
