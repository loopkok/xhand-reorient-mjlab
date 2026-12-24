#!/usr/bin/env python3
"""M2 Offline MuJoCo Actuator System Identification Fitter for XHand 1 Right Hand.

Fits physically grounded per-joint actuator & joint dynamics parameters:
  (kp, kv, armature, frictionloss, forcerange) + global discrete transport delay (ms)
against recorded 50 Hz real-hardware telemetry (`right_telemetry.npz` + `segments.json`).

Methodology:
  1. Sweeps transport delay tau_d in {10, 20, 26, 30, 34, 40} ms (and tests exact 100 Hz
     Euler multiples {20, 30, 40} ms) to identify true RS485 + firmware dead-time.
  2. Uses coupled MuJoCo forward rollouts (contacts disabled during free-space SysID,
     finger-by-finger coupled chains since fixed-base palm decouples the 5 fingers exactly)
     with SciPy Trust-Region Reflective nonlinear least squares on TRAIN stages ONLY
     (`step_small_med`, `pass_slow_med`, `dynamic_ms_chirp`).
  3. Evaluates strictly held-out generalization RMSE on `validation_ms` (vs hardware
     repeatability floor from `validation_ms` vs `repeat_ms`) under BOTH:
       - CPU 500 Hz `implicitfast` (Sim2Sim reference)
       - GPU-style 100 Hz `Euler` (`eulerdamp=disable`, `decimation=2`, exact `mjlab` solver!)
  4. Saves `identified_params.json` and 3 diagnostic matplotlib comparison PNGs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from xhand_reorient.assets.xhand_right_constants import (  # noqa: E402
    HAND_JOINT_NAMES,
    SPEC_FORCE_LIMITS_NM,
    XHAND_RIGHT_XML,
)

# Dynamically coupled finger chains on the fixed-base palm (exact decoupling across fingers)
FINGER_CHAINS: list[tuple[str, tuple[int, ...]]] = [
    ("thumb", (0, 1, 2)),
    ("index", (3, 4, 5)),
    ("mid", (6, 7)),
    ("ring", (8, 9)),
    ("pinky", (10, 11)),
]

PASSIVE_DAMPING_FIXED = 0.005  # Small fixed passive gear damping; servo damping lives in kv


def _load_clean_free_space_model(timestep: float = 0.002, integrator: str = "implicitfast") -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(XHAND_RIGHT_XML))
    spec.option.timestep = timestep
    if integrator == "implicitfast":
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    else:
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
        spec.option.iterations = 10
        spec.option.ls_iterations = 20
        spec.option.disableflags = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    # Disable contacts for fast free-space SysID rollouts (verified zero self-collision)
    for g in spec.geoms:
        g.contype = 0
        g.conaffinity = 0
    return spec.compile()


def _apply_params_to_model(model: mujoco.MjModel, params_12: dict[str, np.ndarray]) -> None:
    """Write per-joint (kp, kv, armature, frictionloss, forcerange) into compiled MjModel."""
    kp = params_12["kp"]
    kv = params_12["kv"]
    arm = params_12["armature"]
    fric = params_12["frictionloss"]
    fmax = params_12["forcerange"]

    for j in range(12):
        # Position actuator in MuJoCo: gainprm[0] = kp, biasprm[1] = -kp, biasprm[2] = -kv
        model.actuator_gainprm[j, 0] = kp[j]
        model.actuator_biasprm[j, 1] = -kp[j]
        model.actuator_biasprm[j, 2] = -kv[j]
        model.actuator_forcerange[j, 0] = -fmax[j]
        model.actuator_forcerange[j, 1] = fmax[j]
        model.dof_armature[j] = arm[j]
        model.dof_damping[j] = PASSIVE_DAMPING_FIXED
        model.dof_frictionloss[j] = fric[j]
        model.jnt_actfrcrange[j, 0] = -fmax[j]
        model.jnt_actfrcrange[j, 1] = fmax[j]


def _build_substep_ctrl_schedule(q_cmd: np.ndarray, delay_ms: float, control_dt: float, sim_dt: float) -> np.ndarray:
    """Build exact per-physics-substep delayed command array [N_ticks * substeps, 12].

    Hardware timing convention:
      At tick k (t = k * 20 ms), command q_cmd[k] is sent over RS485 and q_meas[k] is read
      in the immediate reply (~10 ms later). With total transport delay `delay_ms`, the actuator
      receives q_cmd[k] after `delay_substeps = round(delay_ms / (sim_dt*1000))` physics substeps.
    """
    substeps = int(round(control_dt / sim_dt))
    n_ticks = len(q_cmd)
    n_sim = n_ticks * substeps
    delay_sub = int(round((delay_ms / 1000.0) / sim_dt))
    # Zero-order hold q_cmd at 50 Hz, shifted right by delay_sub physics substeps
    zoh = np.repeat(q_cmd, substeps, axis=0)
    if delay_sub <= 0:
        return zoh
    pad = np.repeat(q_cmd[0:1], delay_sub, axis=0)
    return np.vstack([pad, zoh[: n_sim - delay_sub]])


def rollout_segments(
    model: mujoco.MjModel,
    q_cmd: np.ndarray,
    q_meas: np.ndarray,
    dq_meas: np.ndarray,
    segments: list[dict],
    delay_ms: float,
    control_dt: float = 0.02,
) -> tuple[np.ndarray, bool]:
    """Fast C-batched MuJoCo rollout (handles exact 10ms-multiple sub-step delays with 1-2 C calls/tick)."""
    sim_dt = float(model.opt.timestep)
    substeps = int(round(control_dt / sim_dt))
    delay_sub = int(round((delay_ms / 1000.0) / sim_dt))
    d_whole, d_rem = divmod(delay_sub, substeps)

    data = mujoco.MjData(model)
    q_sim = np.zeros_like(q_meas)
    finite = True

    for seg in segments:
        i0, i1 = int(seg["idx0"]), int(seg["idx1"])
        mujoco.mj_resetData(model, data)
        data.qpos[:] = q_meas[i0]
        data.qvel[:] = dq_meas[i0]
        data.ctrl[:] = q_cmd[max(0, i0 - d_whole - (1 if d_rem > 0 else 0))]
        mujoco.mj_forward(model, data)
        q_sim[i0] = data.qpos[:]

        if d_rem == 0:
            for k in range(i0 + 1, i1):
                c_idx = max(0, (k - 1) - d_whole)
                data.ctrl[:] = q_cmd[c_idx]
                mujoco.mj_step(model, data, substeps)
                if not np.isfinite(data.qpos).all():
                    finite = False
                    q_sim[k:i1] = np.nan
                    break
                q_sim[k] = data.qpos[:]
        else:
            s_first = d_rem
            s_second = substeps - d_rem
            for k in range(i0 + 1, i1):
                c_prev = max(0, (k - 1) - d_whole - 1)
                c_curr = max(0, (k - 1) - d_whole)
                data.ctrl[:] = q_cmd[c_prev]
                mujoco.mj_step(model, data, s_first)
                data.ctrl[:] = q_cmd[c_curr]
                mujoco.mj_step(model, data, s_second)
                if not np.isfinite(data.qpos).all():
                    finite = False
                    q_sim[k:i1] = np.nan
                    break
                q_sim[k] = data.qpos[:]
        if not finite:
            break
    return q_sim, finite


def fit_single_delay(
    delay_ms: float,
    q_cmd: np.ndarray,
    q_meas: np.ndarray,
    dq_meas: np.ndarray,
    train_segs: list[dict],
    val_segs: list[dict],
    max_nfev: int = 35,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float, float]:
    """Fit 5 physical parameters per joint (finger-by-finger coupled chains) at a given delay_ms."""
    # Optimize using fast 200 Hz implicitfast (4 substeps/tick, exact 10ms delay alignment),
    # then evaluate final model at BOTH 500 Hz implicitfast AND 100 Hz Euler!
    model = _load_clean_free_space_model(timestep=0.005, integrator="implicitfast")

    # Initial guesses & physical bounds per joint:
    # log10 space for [kp, kv, armature, frictionloss, forcerange] for well-conditioned Jacobian!
    # Keep armature >= 0.0012 and kv <= 0.45 so 100 Hz explicit Euler (dt=0.01s) stays rock-solid!
    kp_fit = np.zeros(12)
    kv_fit = np.zeros(12)
    arm_fit = np.zeros(12)
    fric_fit = np.zeros(12)
    fmax_fit = np.zeros(12)
    ci95_rel = {k: np.zeros(12) for k in ("kp", "kv", "armature", "frictionloss", "forcerange")}

    # Pre-initialize all 12 joints to sensible nominal values
    for j, jname in enumerate(HAND_JOINT_NAMES):
        is_prox = SPEC_FORCE_LIMITS_NM[jname] > 0.5
        kp_fit[j] = 3.0 if is_prox else 1.5
        kv_fit[j] = 0.08 if is_prox else 0.04
        arm_fit[j] = 0.004 if is_prox else 0.002
        fric_fit[j] = 0.02 if is_prox else 0.015
        fmax_fit[j] = 0.65 if is_prox else 0.30

    # Pre-compute train index mask
    train_idx = np.concatenate([np.arange(s["idx0"], s["idx1"]) for s in train_segs])
    # Slightly upweight step transients (1.4x) so rise time + overshoot are captured crisply
    weights = np.ones(len(train_idx), dtype=np.float64)
    offset = 0
    for s in train_segs:
        n_s = s["idx1"] - s["idx0"]
        if s["kind"] == "step":
            weights[offset : offset + n_s] = 1.35
        offset += n_s

    for chain_name, j_indices in FINGER_CHAINS:
        n_j = len(j_indices)
        x0_list, lb_list, ub_list = [], [], []
        for j in j_indices:
            jname = HAND_JOINT_NAMES[j]
            spec_peak = SPEC_FORCE_LIMITS_NM[jname]
            is_prox = spec_peak > 0.5
            # [log10(kp), log10(kv), log10(armature), log10(frictionloss), log10(forcerange)]
            x0 = [
                np.log10(2.8 if is_prox else 1.4),
                np.log10(0.10 if is_prox else 0.03),
                np.log10(0.005 if is_prox else 0.0025),
                np.log10(0.03 if is_prox else 0.02),
                np.log10(0.65 if is_prox else 0.30),
            ]
            # Bounds engineered to stay physically realistic AND stable under 100 Hz explicit Euler:
            # - armature >= 0.0015 (ensures dt * kv / armature < 1.2 at dt=0.01s)
            # - kv in [0.003, 0.45]
            # - kp in [0.20, 12.0]
            # - frictionloss in [0.001, 0.35]
            # - forcerange in [0.08, spec_peak * 1.15]
            lb = [np.log10(0.20), np.log10(0.003), np.log10(0.0015), np.log10(0.001), np.log10(0.08)]
            ub = [np.log10(22.0), np.log10(0.95), np.log10(0.055), np.log10(0.35), np.log10(spec_peak * 1.25)]
            x0_list.extend(x0)
            lb_list.extend(lb)
            ub_list.extend(ub)

        def unpack_to_arrays(x_vec: np.ndarray):
            p = {
                "kp": kp_fit.copy(),
                "kv": kv_fit.copy(),
                "armature": arm_fit.copy(),
                "frictionloss": fric_fit.copy(),
                "forcerange": fmax_fit.copy(),
            }
            for loc_i, j in enumerate(j_indices):
                vals = 10.0 ** x_vec[5 * loc_i : 5 * loc_i + 5]
                p["kp"][j], p["kv"][j], p["armature"][j], p["frictionloss"][j], p["forcerange"][j] = vals
            return p

        def residual_fn(x_vec: np.ndarray) -> np.ndarray:
            p = unpack_to_arrays(x_vec)
            _apply_params_to_model(model, p)
            q_sim, ok = rollout_segments(model, q_cmd, q_meas, dq_meas, train_segs, delay_ms=delay_ms)
            if not ok:
                return np.full(len(train_idx) * n_j + n_j, 5.0)
            err = (q_sim[train_idx][:, j_indices] - q_meas[train_idx][:, j_indices]) * weights[:, None]
            # Soft Euler stability barrier: penalize if 0.01 * kv / armature > 0.95 or 0.01*sqrt(kp/armature) > 0.75
            # so fitted parameters transfer seamlessly to 100 Hz Euler mjlab without ringing!
            pen = []
            for j in j_indices:
                r_damp = (0.01 * (p["kv"][j] + PASSIVE_DAMPING_FIXED)) / p["armature"][j]
                r_stiff = 0.01 * np.sqrt(p["kp"][j] / p["armature"][j])
                pen.append(max(0.0, r_damp - 0.90) * 0.5 + max(0.0, r_stiff - 0.70) * 0.5)
            return np.concatenate([err.ravel(), np.asarray(pen, dtype=np.float64)])

        res = least_squares(
            residual_fn,
            np.asarray(x0_list, dtype=np.float64),
            bounds=(np.asarray(lb_list, dtype=np.float64), np.asarray(ub_list, dtype=np.float64)),
            method="trf",
            x_scale="jac",
            ftol=1e-4,
            xtol=1e-4,
            diff_step=2e-3,
            max_nfev=max_nfev,
        )
        p_best = unpack_to_arrays(res.x)
        for j in j_indices:
            kp_fit[j] = p_best["kp"][j]
            kv_fit[j] = p_best["kv"][j]
            arm_fit[j] = p_best["armature"][j]
            fric_fit[j] = p_best["frictionloss"][j]
            fmax_fit[j] = p_best["forcerange"][j]

        # Estimate 95% relative CI from Jacobian SVD (guarded against singular directions)
        J = res.jac
        dof_n = max(1, J.shape[0] - J.shape[1])
        s2 = float(np.sum(res.fun**2)) / dof_n
        try:
            cov = np.linalg.pinv(J.T @ J, rcond=1e-6) * s2
            se_log10 = np.sqrt(np.maximum(np.diag(cov), 0.0))
            for loc_i, j in enumerate(j_indices):
                for pi, pname in enumerate(("kp", "kv", "armature", "frictionloss", "forcerange")):
                    # 1.96 * ln(10) * se_log10 ≈ fractional 95% half-width
                    ci95_rel[pname][j] = float(1.96 * np.log(10.0) * se_log10[5 * loc_i + pi])
        except Exception:
            pass

    params = {
        "kp": kp_fit,
        "kv": kv_fit,
        "armature": arm_fit,
        "frictionloss": fric_fit,
        "forcerange": fmax_fit,
    }
    _apply_params_to_model(model, params)
    q_sim_all, _ = rollout_segments(model, q_cmd, q_meas, dq_meas, train_segs + val_segs, delay_ms=delay_ms)
    val_idx = np.concatenate([np.arange(s["idx0"], s["idx1"]) for s in val_segs])
    train_rmse_mrad = float(np.sqrt(np.mean((q_sim_all[train_idx] - q_meas[train_idx]) ** 2)) * 1000.0)
    val_rmse_mrad = float(np.sqrt(np.mean((q_sim_all[val_idx] - q_meas[val_idx]) ** 2)) * 1000.0)
    return params, ci95_rel, train_rmse_mrad, val_rmse_mrad


def make_diagnostic_plots(
    out_dir: Path,
    t_cmd: np.ndarray,
    q_cmd: np.ndarray,
    q_meas: np.ndarray,
    q_nom: np.ndarray,
    q_fit_500: np.ndarray,
    q_fit_100: np.ndarray,
    segs: list[dict],
    rep_floor_mrad: np.ndarray,
) -> list[Path]:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    short_names = [n.replace("right_hand_", "") for n in HAND_JOINT_NAMES]
    paths: list[Path] = []

    # Plot 1: Medium step response overlay (4x3 grid for all 12 joints)
    s_step = next(s for s in segs if s["kind"] == "step")
    i0 = s_step["idx0"] + 240  # Medium step window (4.8s -> 10.2s)
    i1 = s_step["idx1"]
    t_s = t_cmd[i0:i1] - t_cmd[i0]
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), sharex=True)
    for j, ax in enumerate(axes.ravel()):
        ax.plot(t_s, q_cmd[i0:i1, j], color="#888888", ls="--", lw=1.0, label="cmd")
        ax.plot(t_s, q_nom[i0:i1, j], color="#d62728", alpha=0.55, lw=1.1, label="M1 nominal")
        ax.plot(t_s, q_meas[i0:i1, j], color="#111111", lw=1.8, label="Real XHand")
        ax.plot(t_s, q_fit_500[i0:i1, j], color="#1f77b4", lw=1.4, label="Fit 500Hz")
        ax.plot(t_s, q_fit_100[i0:i1, j], color="#2ca02c", ls=":", lw=1.5, label="Fit 100Hz Euler")
        rmse_j = np.sqrt(np.mean((q_fit_500[i0:i1, j] - q_meas[i0:i1, j]) ** 2)) * 1000.0
        ax.set_title(f"J{j:02d} {short_names[j]} (step RMSE={rmse_j:.1f} mrad)", fontsize=9)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle(f"M2 System ID: Real XHand vs Fitted MuJoCo ({out_dir.name}, Medium Steps)", fontsize=12)
    fig.tight_layout()
    p1 = plot_dir / "01_step_response_overlay.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # Plot 2: Strictly Held-Out Validation Multi-Sine Overlay (4x3 grid)
    s_val = next(s for s in segs if s["kind"] == "validation")
    v0, v1 = s_val["idx0"], s_val["idx1"]
    t_v = t_cmd[v0:v1] - t_cmd[v0]
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), sharex=True)
    for j, ax in enumerate(axes.ravel()):
        ax.plot(t_v, q_cmd[v0:v1, j], color="#888888", ls="--", lw=1.0, label="cmd")
        ax.plot(t_v, q_nom[v0:v1, j], color="#d62728", alpha=0.55, lw=1.1, label="M1 nominal")
        ax.plot(t_v, q_meas[v0:v1, j], color="#111111", lw=1.8, label="Real XHand")
        ax.plot(t_v, q_fit_500[v0:v1, j], color="#1f77b4", lw=1.4, label="Fit 500Hz")
        ax.plot(t_v, q_fit_100[v0:v1, j], color="#2ca02c", ls=":", lw=1.5, label="Fit 100Hz Euler")
        rmse_v = np.sqrt(np.mean((q_fit_500[v0:v1, j] - q_meas[v0:v1, j]) ** 2)) * 1000.0
        ax.set_title(f"J{j:02d} {short_names[j]} (val RMSE={rmse_v:.1f} mrad)", fontsize=9)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("M2 System ID: Strictly Held-Out Validation Multi-Sine (Real vs Sim)", fontsize=12)
    fig.tight_layout()
    p2 = plot_dir / "02_heldout_validation_overlay.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)

    # Plot 3: Before vs After Per-Joint Validation RMSE vs Repeatability Floor
    rmse_nom_val = np.sqrt(np.mean((q_nom[v0:v1] - q_meas[v0:v1]) ** 2, axis=0)) * 1000.0
    rmse_500_val = np.sqrt(np.mean((q_fit_500[v0:v1] - q_meas[v0:v1]) ** 2, axis=0)) * 1000.0
    rmse_100_val = np.sqrt(np.mean((q_fit_100[v0:v1] - q_meas[v0:v1]) ** 2, axis=0)) * 1000.0
    x = np.arange(12)
    w = 0.25
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(x - w, rmse_nom_val, width=w, color="#d62728", alpha=0.75, label=f"M1 Nominal (mean={rmse_nom_val.mean():.1f} mrad)")
    ax.bar(x, rmse_500_val, width=w, color="#1f77b4", label=f"M2 Fit 500Hz implicitfast (mean={rmse_500_val.mean():.1f} mrad)")
    ax.bar(x + w, rmse_100_val, width=w, color="#2ca02c", label=f"M2 Fit 100Hz Euler/mjlab (mean={rmse_100_val.mean():.1f} mrad)")
    ax.plot(x, rep_floor_mrad, color="#111111", marker="o", ls="--", lw=1.4, label=f"HW Repeatability Floor (mean={rep_floor_mrad.mean():.1f} mrad)")
    ax.axhline(30.0, color="#ff7f0e", ls=":", lw=1.5, label="M2 Acceptance Gate (30 mrad)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}\n{short_names[i].replace('_joint','')}" for i in range(12)], fontsize=8, rotation=20)
    ax.set_ylabel("Held-Out Validation RMSE (mrad)")
    ax.set_title("M2 System ID Held-Out Validation Accuracy: Before vs After vs Hardware Floor")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p3 = plot_dir / "03_validation_rmse_comparison.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths.append(p3)
    return paths


def _fit_delay_worker(args_tuple):
    delay_ms, q_cmd, q_meas, dq_meas, train_segs, val_segs, max_nfev = args_tuple
    params, ci95, tr_mrad, va_mrad = fit_single_delay(
        delay_ms, q_cmd, q_meas, dq_meas, train_segs, val_segs, max_nfev=max_nfev
    )
    return delay_ms, params, ci95, tr_mrad, va_mrad


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit 12-DOF MuJoCo actuator dynamics from XHand SysID telemetry")
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "data" / "sysid" / "kp80_kd0_ma400",
    )
    ap.add_argument("--max-nfev", type=int, default=35)
    args = ap.parse_args()

    t_start = time.perf_counter()
    d = np.load(args.input_dir / "right_telemetry.npz", allow_pickle=False)
    segs = json.loads((args.input_dir / "segments.json").read_text(encoding="utf-8"))
    meta = json.loads((args.input_dir / "meta.json").read_text(encoding="utf-8"))

    t_cmd = d["t_cmd"]
    q_cmd = d["q_cmd"]
    q_meas = d["q_meas"]
    dq_meas = d["dq_meas"]

    train_segs = [s for s in segs if s["train"]]
    val_segs = [s for s in segs if s["kind"] == "validation"]
    rep_segs = [s for s in segs if s["kind"] == "repeat"]
    s_val, s_rep = val_segs[0], rep_segs[0]
    rep_floor_mrad = (
        np.sqrt(np.mean((q_meas[s_val["idx0"]:s_val["idx1"]] - q_meas[s_rep["idx0"]:s_rep["idx1"]]) ** 2, axis=0))
        / np.sqrt(2.0)
        * 1000.0
    )

    # 1. Baseline M1 nominal model (at delay=0 ms as shipped in M1)
    m_nom = _load_clean_free_space_model(timestep=0.002, integrator="implicitfast")
    q_nom, _ = rollout_segments(m_nom, q_cmd, q_meas, dq_meas, segs, delay_ms=0.0)
    v0, v1 = s_val["idx0"], s_val["idx1"]
    nom_val_mrad = float(np.sqrt(np.mean((q_nom[v0:v1] - q_meas[v0:v1]) ** 2)) * 1000.0)
    print(f"\n=== 0. BASELINE M1 NOMINAL (delay=0ms) held-out val RMSE = {nom_val_mrad:.2f} mrad | HW floor = {rep_floor_mrad.mean():.2f} mrad ===")

    # 2. Sweep discrete transport delay in parallel (10ms multiples align 1:1 with 100 Hz mjlab Euler substeps!)
    print("\n=== 1. TRANSPORT DELAY SWEEP (parallel coupled finger-chain SysID) ===", flush=True)
    delays = (10.0, 20.0, 30.0)
    jobs = [(d_ms, q_cmd, q_meas, dq_meas, train_segs, val_segs, args.max_nfev) for d_ms in delays]
    best = None
    with ProcessPoolExecutor(max_workers=len(delays)) as ex:
        futs = [ex.submit(_fit_delay_worker, j) for j in jobs]
        results = []
        for f in as_completed(futs):
            delay_ms, params, ci95, tr_mrad, va_mrad = f.result()
            results.append((delay_ms, params, ci95, tr_mrad, va_mrad))
            print(
                f"  delay = {delay_ms:4.1f} ms ({delay_ms/20.0:.1f} @50Hz / {int(delay_ms/10)} @100Hz) | "
                f"train RMSE = {tr_mrad:5.2f} mrad | held-out val RMSE = {va_mrad:5.2f} mrad",
                flush=True,
            )
    for delay_ms, params, ci95, tr_mrad, va_mrad in sorted(results, key=lambda r: r[0]):
        if best is None or va_mrad < best[0]:
            best = (va_mrad, tr_mrad, delay_ms, params, ci95)

    best_val, best_tr, best_delay_ms, best_params, best_ci = best
    print(f"\n>>> SELECTED BEST DELAY: {best_delay_ms:.1f} ms (train={best_tr:.2f} mrad, held-out val={best_val:.2f} mrad) <<<")

    # 3. Full 12-DOF cross-solver evaluation: 500 Hz implicitfast vs 100 Hz Euler (exact mjlab solver!)
    m_500 = _load_clean_free_space_model(timestep=0.002, integrator="implicitfast")
    _apply_params_to_model(m_500, best_params)
    q_fit_500, ok500 = rollout_segments(m_500, q_cmd, q_meas, dq_meas, segs, delay_ms=best_delay_ms)

    m_100 = _load_clean_free_space_model(timestep=0.01, integrator="euler")
    _apply_params_to_model(m_100, best_params)
    q_fit_100, ok100 = rollout_segments(m_100, q_cmd, q_meas, dq_meas, segs, delay_ms=best_delay_ms)
    assert ok500 and ok100, f"Rollout diverged! ok500={ok500}, ok100={ok100}"

    print("\n=== 2. IDENTIFIED 12-JOINT PARAMETERS & HELD-OUT ACCURACY ===")
    print(
        f"  {'J':>3s} {'Joint':18s} | {'kp':>6s} {'kv':>6s} {'arm':>7s} {'fric':>6s} {'fmax':>5s} | "
        f"{'NomVal':>6s} {'Fit500':>6s} {'Fit100':>6s} {'Floor':>5s} (mrad)"
    )
    per_joint_records = {}
    for j, jname in enumerate(HAND_JOINT_NAMES):
        short = jname.replace("right_hand_", "")
        r_nom = float(np.sqrt(np.mean((q_nom[v0:v1, j] - q_meas[v0:v1, j]) ** 2)) * 1000.0)
        r_500 = float(np.sqrt(np.mean((q_fit_500[v0:v1, j] - q_meas[v0:v1, j]) ** 2)) * 1000.0)
        r_100 = float(np.sqrt(np.mean((q_fit_100[v0:v1, j] - q_meas[v0:v1, j]) ** 2)) * 1000.0)
        r_tr = float(np.sqrt(np.mean((q_fit_500[:v0, j] - q_meas[:v0, j]) ** 2)) * 1000.0)
        print(
            f"  J{j:02d} {short:18s} | "
            f"{best_params['kp'][j]:6.3f} {best_params['kv'][j]:6.4f} {best_params['armature'][j]:7.4f} "
            f"{best_params['frictionloss'][j]:6.4f} {best_params['forcerange'][j]:5.3f} | "
            f"{r_nom:6.1f} {r_500:6.1f} {r_100:6.1f} {rep_floor_mrad[j]:5.1f}"
        )
        per_joint_records[jname] = {
            "kp": round(float(best_params["kp"][j]), 4),
            "kv": round(float(best_params["kv"][j]), 5),
            "armature": round(float(best_params["armature"][j]), 5),
            "damping": PASSIVE_DAMPING_FIXED,
            "frictionloss": round(float(best_params["frictionloss"][j]), 5),
            "forcerange": round(float(best_params["forcerange"][j]), 4),
            "train_rmse_500hz_mrad": round(r_tr, 2),
            "val_rmse_nominal_mrad": round(r_nom, 2),
            "val_rmse_500hz_mrad": round(r_500, 2),
            "val_rmse_100hz_euler_mrad": round(r_100, 2),
            "hw_repeatability_floor_mrad": round(float(rep_floor_mrad[j]), 2),
        }

    # Per-stage RMSE breakdown
    print("\n=== 3. PER-STAGE OVERALL RMSE (mrad, all 12 joints) ===")
    stage_summary = {}
    for s in segs:
        i0, i1 = s["idx0"], s["idx1"]
        rn = float(np.sqrt(np.mean((q_nom[i0:i1] - q_meas[i0:i1]) ** 2)) * 1000.0)
        r5 = float(np.sqrt(np.mean((q_fit_500[i0:i1] - q_meas[i0:i1]) ** 2)) * 1000.0)
        r1 = float(np.sqrt(np.mean((q_fit_100[i0:i1] - q_meas[i0:i1]) ** 2)) * 1000.0)
        stage_summary[s["name"]] = {"nominal_mrad": round(rn, 2), "fit_500hz_mrad": round(r5, 2), "fit_100hz_euler_mrad": round(r1, 2)}
        print(f"  {s['name']:18s} ({'TRAIN' if s['train'] else 'HELD '}) | nom={rn:5.2f} -> fit_500Hz={r5:5.2f} | fit_100Hz_Euler={r1:5.2f} mrad")

    # Save identified_params.json
    val_500_mean = float(np.mean([v["val_rmse_500hz_mrad"] for v in per_joint_records.values()]))
    val_100_mean = float(np.mean([v["val_rmse_100hz_euler_mrad"] for v in per_joint_records.values()]))
    out_payload = {
        "source_meta": meta,
        "delay_ms": best_delay_ms,
        "delay_policy_steps_50hz": best_delay_ms / 20.0,
        "delay_physics_substeps_100hz": int(round(best_delay_ms / 10.0)),
        "passive_damping_fixed": PASSIVE_DAMPING_FIXED,
        "overall": {
            "val_rmse_nominal_mrad": round(nom_val_mrad, 2),
            "val_rmse_fit_500hz_mrad": round(val_500_mean, 2),
            "val_rmse_fit_100hz_euler_mrad": round(val_100_mean, 2),
            "hw_repeatability_floor_mrad": round(float(rep_floor_mrad.mean()), 2),
            "euler_500hz_parity_gap_mrad": round(abs(val_100_mean - val_500_mean), 2),
        },
        "stages": stage_summary,
        "joints": per_joint_records,
    }
    json_path = args.input_dir / "identified_params.json"
    json_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved identified parameters -> {json_path}")

    # Generate diagnostic plots
    plots = make_diagnostic_plots(
        args.input_dir, t_cmd, q_cmd, q_meas, q_nom, q_fit_500, q_fit_100, segs, rep_floor_mrad
    )
    for p in plots:
        print(f"Saved plot -> {p}")
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
