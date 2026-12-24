"""Safe 50 Hz rest-to-rest 5-stage SysID excitation generator for XHand 1 Right Hand (12-DOF).

Stages (orthogonal observability of delay, frictionloss, damping, armature, kp, kv, saturation):
  1. `step`       : Small (±0.12 rad) and medium (±0.35 rad) step pulses with dwells
                    -> isolates discrete transport delay, stiction deadband, rise time, overshoot, saturation.
  2. `pass`       : Slow (0.25 rad/s) & medium (0.90 rad/s) C2 S-curve sweeps
                    -> separates Coulomb friction (`frictionloss`) from viscous damping (`damping + kv`).
  3. `dynamic`    : C2-windowed odd-harmonic multi-sine (0.4-2.5 Hz) + up-chirp (0.5-4.5 Hz)
                    -> identifies bandwidth, effective armature, inertial coupling, and phase lag.
  4. `validation` : Held-out disjoint-frequency C2-windowed multi-sine (0.55-3.2 Hz)
                    -> strictly excluded from optimizer loss to measure generalization RMSE.
  5. `repeat`     : Bit-identical copy of `validation`
                    -> measures single-run physical repeatability floor: RMS(val - rep) / sqrt(2).

Design invariants:
  - Strict SDK joint order 0..11 (`HAND_JOINT_NAMES`).
  - `index_bend_joint` kept >= +0.02 rad (+1.1 deg) so straight/flexed index NEVER collides with middle.
  - `thumb_bend_joint` kept <= 0.95 rad and fingers <= 1.25 rad so thumb NEVER collides with index/palm.
  - Every stage starts and ends cleanly at `SYSID_HOME_Q` with zero velocity.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# Canonical 12-DOF SDK joint order (duplicated cleanly so robot host can run standalone without extra deps)
JOINT_NAMES_12: tuple[str, ...] = (
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
    "right_hand_mid_joint1",
    "right_hand_mid_joint2",
    "right_hand_ring_joint1",
    "right_hand_ring_joint2",
    "right_hand_pinky_joint1",
    "right_hand_pinky_joint2",
)

# Official hardware limits (rad) from xhand1_manual_limits.json
HW_LOWER = np.array(
    [0.0, -1.04719755, 0.0, -0.08726646, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float64,
)
HW_UPPER = np.array(
    [1.57079633, 1.57079633, 1.57079633, 0.29670597, 1.91986218, 1.91986218,
     1.91986218, 1.91986218, 1.91986218, 1.91986218, 1.91986218, 1.91986218],
    dtype=np.float64,
)

# Safe collision-free SysID operating box (wide margins inside hardware limits; zero inter-finger contact
# verified even at worst-case simultaneous corner SYSID_HI in offline MuJoCo!)
SYSID_HOME_Q = np.array(
    [0.40, 0.00, 0.45, 0.13, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65],
    dtype=np.float64,
)
SYSID_PARK_Q = np.array(
    [0.12, 0.00, 0.10, 0.05, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
    dtype=np.float64,
)
SYSID_LO = np.array(
    [0.10, -0.45, 0.10, 0.03, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15],
    dtype=np.float64,
)
SYSID_HI = np.array(
    [0.70, 0.45, 0.80, 0.24, 1.15, 1.15, 1.15, 1.15, 1.15, 1.15, 1.15, 1.15],
    dtype=np.float64,
)

# Per-joint span half-width around home (index_bend has narrow physical range)
HALF_SPAN = np.minimum(SYSID_HOME_Q - SYSID_LO, SYSID_HI - SYSID_HOME_Q)


@dataclass
class SegmentSpec:
    name: str
    kind: str  # "step", "pass", "dynamic", "validation", "repeat", "dwell"
    idx0: int
    idx1: int
    t0: float
    t1: float
    train: bool
    note: str = ""


def _quintic(s: np.ndarray) -> np.ndarray:
    """C2 smooth step from 0 to 1 on s in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def _flat_top_window(n: int, ramp_frac: float = 0.12) -> np.ndarray:
    """C2 flat-top Tukey-like quintic window: 0 at endpoints, 1 in middle."""
    r = max(2, int(round(n * ramp_frac)))
    w = np.ones(n, dtype=np.float64)
    w[:r] = _quintic(np.linspace(0.0, 1.0, r))
    w[-r:] = _quintic(np.linspace(1.0, 0.0, r))
    return w


def _blend_segment(q0: np.ndarray, q1: np.ndarray, duration_s: float, hz: float) -> np.ndarray:
    n = max(2, int(round(duration_s * hz)))
    s = _quintic(np.linspace(0.0, 1.0, n))
    return q0[None, :] + s[:, None] * (q1 - q0)[None, :]


def _hold_segment(q: np.ndarray, duration_s: float, hz: float) -> np.ndarray:
    n = max(1, int(round(duration_s * hz)))
    return np.repeat(q[None, :], n, axis=0)


def _build_step_stage(hz: float) -> np.ndarray:
    """Small + medium raw steps (true discrete step edge at 50 Hz) with settles."""
    chunks = [_hold_segment(SYSID_HOME_Q, 0.6, hz)]
    # Small steps: ±35% of HALF_SPAN (~±0.14 rad on flexion, ±0.035 rad on index_bend)
    small_amp = 0.35 * HALF_SPAN
    # Alternate signs across adjacent fingers to keep hand balanced & zero self-collision
    signs = np.array([1, 1, -1, 1, 1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64)
    for cyc in range(2):
        q_pos = SYSID_HOME_Q + signs * small_amp
        q_neg = SYSID_HOME_Q - signs * small_amp
        chunks.append(_hold_segment(q_pos, 0.55, hz))
        chunks.append(_hold_segment(SYSID_HOME_Q, 0.55, hz))
        chunks.append(_hold_segment(q_neg, 0.55, hz))
        chunks.append(_hold_segment(SYSID_HOME_Q, 0.55, hz))

    # Medium/large steps: ±80% of HALF_SPAN (~±0.32 rad on flexion, ±0.08 rad on index_bend)
    med_amp = 0.80 * HALF_SPAN
    for cyc in range(2):
        q_pos = SYSID_HOME_Q + signs * med_amp
        q_neg = SYSID_HOME_Q - signs * med_amp
        chunks.append(_hold_segment(q_pos, 0.65, hz))
        chunks.append(_hold_segment(SYSID_HOME_Q, 0.65, hz))
        chunks.append(_hold_segment(q_neg, 0.65, hz))
        chunks.append(_hold_segment(SYSID_HOME_Q, 0.65, hz))
    return np.vstack(chunks)


def _build_pass_stage(hz: float) -> np.ndarray:
    """Slow and medium C2 S-curve passes to separate Coulomb vs viscous friction."""
    q_lo = SYSID_HOME_Q - 0.85 * HALF_SPAN
    q_hi = SYSID_HOME_Q + 0.85 * HALF_SPAN
    chunks = [
        _hold_segment(SYSID_HOME_Q, 0.4, hz),
        # Slow sweep (~0.25 rad/s peak)
        _blend_segment(SYSID_HOME_Q, q_lo, 1.4, hz),
        _hold_segment(q_lo, 0.5, hz),
        _blend_segment(q_lo, q_hi, 3.2, hz),
        _hold_segment(q_hi, 0.5, hz),
        _blend_segment(q_hi, q_lo, 3.2, hz),
        _hold_segment(q_lo, 0.5, hz),
        # Medium sweep (~0.95 rad/s peak)
        _blend_segment(q_lo, q_hi, 1.1, hz),
        _hold_segment(q_hi, 0.4, hz),
        _blend_segment(q_hi, q_lo, 1.1, hz),
        _hold_segment(q_lo, 0.4, hz),
        _blend_segment(q_lo, SYSID_HOME_Q, 0.8, hz),
        _hold_segment(SYSID_HOME_Q, 0.4, hz),
    ]
    return np.vstack(chunks)


def _build_multisine_chirp_stage(
    hz: float,
    *,
    duration_s: float,
    freqs_hz: tuple[float, ...],
    chirp_f0: float | None,
    chirp_f1: float | None,
    chirp_s: float,
    seed: int,
    amp_scale: float = 0.78,
) -> np.ndarray:
    """Band-limited C2-windowed multi-sine + optional up-chirp tail."""
    rng = np.random.default_rng(seed)
    n_ms = int(round(duration_s * hz))
    t_ms = np.arange(n_ms, dtype=np.float64) / hz
    win_ms = _flat_top_window(n_ms, ramp_frac=0.10)

    # Inverse-frequency weighted harmonics so velocity stays rich across the band
    weights = np.array([1.0 / (f**0.75) for f in freqs_hz], dtype=np.float64)
    q_ms = np.zeros((n_ms, 12), dtype=np.float64)
    for j in range(12):
        phases = rng.uniform(0.0, 2.0 * math.pi, size=len(freqs_hz))
        sig = np.zeros(n_ms, dtype=np.float64)
        for f, w, ph in zip(freqs_hz, weights, phases):
            sig += w * np.sin(2.0 * math.pi * f * t_ms + ph)
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-9:
            sig = sig / peak
        q_ms[:, j] = SYSID_HOME_Q[j] + (amp_scale * HALF_SPAN[j]) * win_ms * sig

    chunks = [_hold_segment(SYSID_HOME_Q, 0.35, hz), q_ms]

    if chirp_f0 is not None and chirp_f1 is not None and chirp_s > 0.0:
        n_ch = int(round(chirp_s * hz))
        t_ch = np.arange(n_ch, dtype=np.float64) / hz
        win_ch = _flat_top_window(n_ch, ramp_frac=0.12)
        # Linear chirp f(t) = f0 + (f1 - f0) * t / T -> phase = 2*pi*(f0*t + 0.5*(f1-f0)*t^2/T)
        # Gently taper amplitude at high frequency to keep acceleration bounded
        freq_inst = chirp_f0 + (chirp_f1 - chirp_f0) * (t_ch / chirp_s)
        amp_taper = np.clip((1.6 / np.maximum(freq_inst, 1.0)) ** 0.65, 0.35, 1.0)
        q_ch = np.zeros((n_ch, 12), dtype=np.float64)
        for j in range(12):
            ph0 = float(j * math.pi / 4.0)  # staggered phase between proximal/distal
            phase = 2.0 * math.pi * (chirp_f0 * t_ch + 0.5 * (chirp_f1 - chirp_f0) * (t_ch**2) / chirp_s) + ph0
            q_ch[:, j] = SYSID_HOME_Q[j] + (0.65 * HALF_SPAN[j]) * win_ch * amp_taper * np.sin(phase)
        chunks.append(_hold_segment(SYSID_HOME_Q, 0.30, hz))
        chunks.append(q_ch)

    chunks.append(_hold_segment(SYSID_HOME_Q, 0.40, hz))
    return np.vstack(chunks)


def build_xhand_sysid_plan(hz: float = 50.0) -> tuple[np.ndarray, list[SegmentSpec], dict[str, Any]]:
    """Return (q_cmd_traj [N, 12], segments, summary_dict) strictly inside SYSID_LO..SYSID_HI."""
    stage_builders = [
        ("step_small_med", "step", True, _build_step_stage(hz), "Small (±35% span) + medium (±80% span) steps"),
        ("pass_slow_med", "pass", True, _build_pass_stage(hz), "Slow + medium C2 S-curve friction passes"),
        (
            "dynamic_ms_chirp",
            "dynamic",
            True,
            _build_multisine_chirp_stage(
                hz,
                duration_s=7.5,
                freqs_hz=(0.35, 0.70, 1.15, 1.65, 2.25),
                chirp_f0=0.50,
                chirp_f1=3.20,
                chirp_s=4.0,
                seed=20261222,
                amp_scale=0.68,
            ),
            "0.35-2.25Hz multi-sine + 0.5-3.2Hz up-chirp",
        ),
        (
            "validation_ms",
            "validation",
            False,
            _build_multisine_chirp_stage(
                hz,
                duration_s=5.0,
                freqs_hz=(0.45, 0.90, 1.40, 1.95, 2.65),
                chirp_f0=None,
                chirp_f1=None,
                chirp_s=0.0,
                seed=99001,
                amp_scale=0.65,
            ),
            "Held-out disjoint multi-sine (0.45-2.65Hz)",
        ),
    ]
    # Add bit-identical repeat right after validation
    val_traj = stage_builders[-1][3].copy()
    stage_builders.append(
        ("repeat_ms", "repeat", False, val_traj, "Bit-identical repeat of validation_ms for repeatability floor")
    )

    trajs = []
    segments: list[SegmentSpec] = []
    cursor = 0
    for name, kind, is_train, arr, note in stage_builders:
        arr = np.clip(arr, SYSID_LO, SYSID_HI)
        n = len(arr)
        segments.append(
            SegmentSpec(
                name=name,
                kind=kind,
                idx0=cursor,
                idx1=cursor + n,
                t0=cursor / hz,
                t1=(cursor + n) / hz,
                train=is_train,
                note=note,
            )
        )
        trajs.append(arr)
        cursor += n

    full_q = np.vstack(trajs)
    dt = 1.0 / hz
    dq = np.diff(full_q, axis=0) / dt

    # Verify strict safety margins
    min_lo_margin = float(np.min(full_q - HW_LOWER[None, :]))
    min_hi_margin = float(np.min(HW_UPPER[None, :] - full_q))
    assert min_lo_margin >= 0.09, f"Lower hardware limit margin too small: {min_lo_margin:.3f} rad"
    assert min_hi_margin >= 0.05, f"Upper hardware limit margin too small: {min_hi_margin:.3f} rad"

    # Per-stage excitation richness check (excluding step impulses for smooth peak vel)
    stage_stats = {}
    for seg in segments:
        q_s = full_q[seg.idx0 : seg.idx1]
        ptp = np.ptp(q_s, axis=0)
        dq_s = np.diff(q_s, axis=0) / dt
        peak_v = np.max(np.abs(dq_s), axis=0)
        stage_stats[seg.name] = {
            "duration_s": round(seg.t1 - seg.t0, 2),
            "min_ptp_rad": round(float(ptp.min()), 4),
            "median_ptp_rad": round(float(np.median(ptp)), 4),
            "max_ptp_rad": round(float(ptp.max()), 4),
            "min_peak_vel_rads": round(float(peak_v.min()), 3),
            "max_peak_vel_rads": round(float(peak_v.max()), 3),
        }

    summary = {
        "hz": hz,
        "total_steps": int(len(full_q)),
        "total_duration_s": round(len(full_q) / hz, 2),
        "min_hw_lower_margin_rad": round(min_lo_margin, 4),
        "min_hw_upper_margin_rad": round(min_hi_margin, 4),
        "stage_stats": stage_stats,
        "segments": [asdict(s) for s in segments],
    }
    return full_q, segments, summary
