"""Lightweight 50 Hz deployment policy & state machine for XHandRight-BlindSpinZ-50Hz.

Zero PyTorch / mjlab / ROS 2 dependency: runs identically on macOS, GPU host, and
physical robot host (192.168.50.5) using either:
  - ``onnxruntime`` on ``blind_spin_v3.onnx`` (preferred when installed), or
  - Exact float32 pure-NumPy GRU + MLP + ObsNorm on ``blind_spin_v3_weights.npz``
    (verified < 1e-5 max abs diff vs both PyTorch and ONNX Runtime over 500 recurrent steps).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import numpy as np

from xhand_reorient.assets.xhand_right_constants import (
    ACTION_JOINT_UPPER_OVERRIDES,
    HAND_JOINT_NAMES,
    JOINT_LIMITS_RAD,
    REORIENT_DEFAULT_JOINT_POS,
)


class RecurrentPolicyBackend(Protocol):
    backend_name: str
    obs_dim: int
    action_dim: int
    hidden_dim: int

    def reset(self) -> None: ...
    def step(self, obs_1d: np.ndarray) -> np.ndarray: ...


class OnnxBlindSpinModel:
    """ONNX Runtime wrapper with explicit recurrent GRU state ``h_in -> h_out``."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        in_shapes = {i.name: i.shape for i in self.sess.get_inputs()}
        out_shapes = {o.name: o.shape for o in self.sess.get_outputs()}
        self.obs_dim = int(in_shapes["obs"][-1])
        self.hidden_dim = int(in_shapes["h_in"][-1])
        self.action_dim = int(out_shapes["action"][-1])
        self.backend_name = f"onnxruntime({onnx_path.name})"
        self.h = np.zeros((1, 1, self.hidden_dim), dtype=np.float32)

    def reset(self) -> None:
        self.h = np.zeros((1, 1, self.hidden_dim), dtype=np.float32)

    def step(self, obs_1d: np.ndarray) -> np.ndarray:
        obs_in = np.asarray(obs_1d, dtype=np.float32).reshape(1, self.obs_dim)
        action, h_out = self.sess.run(
            ["action", "h_out"], {"obs": obs_in, "h_in": self.h}
        )
        self.h = h_out
        return action[0].astype(np.float32, copy=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


class NumpyBlindSpinModel:
    """Exact float32 NumPy implementation of rsl-rl ObsNorm + 1-layer GRU + ELU MLP mean head."""

    def __init__(self, npz_path: Path) -> None:
        d = np.load(npz_path, allow_pickle=False)
        self.obs_mean = d["obs_mean"].astype(np.float32).reshape(-1)
        self.obs_std = d["obs_std"].astype(np.float32).reshape(-1)
        self.obs_eps = float(d["obs_eps"].reshape(-1)[0])

        self.w_ih = d["gru_weight_ih_l0"].astype(np.float32)  # (3H, obs_dim)
        self.w_hh = d["gru_weight_hh_l0"].astype(np.float32)  # (3H, H)
        self.b_ih = d["gru_bias_ih_l0"].astype(np.float32)    # (3H,)
        self.b_hh = d["gru_bias_hh_l0"].astype(np.float32)    # (3H,)

        self.mlp_weights: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f"mlp_w_{idx}" in d:
            self.mlp_weights.append(
                (d[f"mlp_w_{idx}"].astype(np.float32), d[f"mlp_b_{idx}"].astype(np.float32))
            )
            idx += 1
        if not self.mlp_weights:
            raise ValueError(f"No MLP weights found in {npz_path}")

        self.obs_dim = int(self.obs_mean.shape[0])
        self.hidden_dim = int(self.w_hh.shape[1])
        self.action_dim = int(d["action_dim"].reshape(-1)[0])
        self.backend_name = f"numpy({npz_path.name})"
        self.h = np.zeros((self.hidden_dim,), dtype=np.float32)

    def reset(self) -> None:
        self.h = np.zeros((self.hidden_dim,), dtype=np.float32)

    def step(self, obs_1d: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_1d, dtype=np.float32).reshape(self.obs_dim)
        x = (x - self.obs_mean) / (self.obs_std + self.obs_eps)

        # PyTorch nn.GRU gate order: [reset (r), update (z), new (n)], linear_before_reset=1
        H = self.hidden_dim
        gi = self.w_ih @ x + self.b_ih
        gh = self.w_hh @ self.h + self.b_hh
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H : 2 * H] + gh[H : 2 * H])
        n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
        self.h = (1.0 - z) * n + z * self.h

        feat = self.h
        for i, (w, b) in enumerate(self.mlp_weights):
            feat = w @ feat + b
            if i < len(self.mlp_weights) - 1:
                feat = _elu(feat)
        # HeteroscedasticGaussianDistribution deterministic output is first slice [:action_dim]
        return feat[: self.action_dim].astype(np.float32, copy=True)


def load_blind_spin_model(model_path: Path, backend: str = "auto") -> RecurrentPolicyBackend:
    """Load ONNX or NumPy blind-spin policy cleanly.

    Args:
        model_path: Path to ``.onnx`` or ``.npz`` policy file. If ``backend='auto'`` and
            an ``.onnx`` path is given while ``onnxruntime`` is missing, automatically
            falls back to the sibling ``*_weights.npz`` (or ``.npz``) file if present.
        backend: ``'auto'`` | ``'onnx'`` | ``'numpy'``.
    """
    model_path = Path(model_path)
    if backend == "numpy" or model_path.suffix == ".npz":
        npz = model_path
        if npz.suffix != ".npz":
            cand = model_path.with_name(model_path.stem + "_weights.npz")
            npz = cand if cand.is_file() else model_path.with_suffix(".npz")
        if not npz.is_file():
            raise FileNotFoundError(f"NumPy weights file not found: {npz}")
        return NumpyBlindSpinModel(npz)

    if backend == "onnx":
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        return OnnxBlindSpinModel(model_path)

    # auto: prefer ONNX Runtime if available, else exact NumPy companion weights
    try:
        import onnxruntime  # noqa: F401

        if model_path.is_file() and model_path.suffix == ".onnx":
            return OnnxBlindSpinModel(model_path)
    except ImportError:
        pass

    for cand in (
        model_path.with_name(model_path.stem + "_weights.npz"),
        model_path.with_suffix(".npz"),
        model_path,
    ):
        if cand.is_file() and cand.suffix == ".npz":
            return NumpyBlindSpinModel(cand)

    raise RuntimeError(
        f"Cannot load policy from {model_path}: onnxruntime is not installed and no "
        f"companion *_weights.npz file was found."
    )


class BlindSpinController:
    """Exact 1-to-1 50 Hz deploy state machine matching XHandRight-BlindSpinZ-50Hz.

    Implements:
      - Soft joint limit normalization (factor=0.95) matching EntityCfg
      - 36D Actor observation: [q_norm(12), q_norm - t_norm(12), prev_raw_action(12)]
      - Action mapping: clamp(q_default + action_scale * clamp(a, -1, 1), soft_lo, eff_hi)
        with PIT-009 J03 <= 0.20 rad hard upper clamp
      - EMA smoothing (alpha=0.3) and 0.4 s (20-tick) warmup hold at cup_2 pose
    """

    def __init__(
        self,
        policy: RecurrentPolicyBackend,
        *,
        action_scale: float = 0.75,
        ema_alpha: float = 0.3,
        warmup_time_s: float = 0.4,
        step_dt: float = 0.02,
        soft_limit_factor: float = 0.95,
        use_qpos_error: bool = True,
    ) -> None:
        self.policy = policy
        self.action_scale = float(action_scale)
        self.ema_alpha = float(ema_alpha)
        self.step_dt = float(step_dt)
        self.warmup_n = max(0, math.ceil(warmup_time_s / step_dt - 1e-9))
        self.use_qpos_error = bool(use_qpos_error)

        expected_obs = 36 if self.use_qpos_error else 24
        if policy.obs_dim != expected_obs:
            raise ValueError(
                f"Policy obs_dim={policy.obs_dim} != expected {expected_obs} "
                f"(use_qpos_error={self.use_qpos_error})"
            )

        self.hard_lo = np.array([JOINT_LIMITS_RAD[j][0] for j in HAND_JOINT_NAMES], dtype=np.float64)
        self.hard_hi = np.array([JOINT_LIMITS_RAD[j][1] for j in HAND_JOINT_NAMES], dtype=np.float64)
        self.mid = 0.5 * (self.hard_lo + self.hard_hi)
        self.half = 0.5 * (self.hard_hi - self.hard_lo) * float(soft_limit_factor)
        self.soft_lo = self.mid - self.half
        self.soft_hi = self.mid + self.half

        self.eff_hi = self.soft_hi.copy()
        for i, j in enumerate(HAND_JOINT_NAMES):
            if j in ACTION_JOINT_UPPER_OVERRIDES:
                self.eff_hi[i] = min(self.eff_hi[i], float(ACTION_JOINT_UPPER_OVERRIDES[j]))

        self.q_default = np.array(
            [REORIENT_DEFAULT_JOINT_POS[j] for j in HAND_JOINT_NAMES], dtype=np.float64
        )
        self.q_ema = self.q_default.copy()
        self.prev_raw_action = np.zeros(12, dtype=np.float64)
        self.step_count = 0
        self.reset()

    def reset(self) -> None:
        self.policy.reset()
        self.q_ema = self.q_default.copy()
        self.prev_raw_action = np.zeros(12, dtype=np.float64)
        self.step_count = 0

    def step(self, q_meas_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one 50 Hz policy tick.

        Returns:
            ``(q_cmd_rad [12], raw_action [12], obs [36 or 24])``
        """
        q = np.asarray(q_meas_rad, dtype=np.float64).reshape(12)
        q_norm = np.clip((q - self.mid) / (self.half + 1e-6), -1.0, 1.0)
        t_norm = np.clip((self.q_ema - self.mid) / (self.half + 1e-6), -1.0, 1.0)
        if self.use_qpos_error:
            obs = np.concatenate([q_norm, q_norm - t_norm, self.prev_raw_action], axis=0).astype(
                np.float32
            )
        else:
            obs = np.concatenate([q_norm, self.prev_raw_action], axis=0).astype(np.float32)

        act = self.policy.step(obs).astype(np.float64)
        self.prev_raw_action = act.copy()

        raw_target = np.clip(
            self.q_default + self.action_scale * np.clip(act, -1.0, 1.0),
            self.soft_lo,
            self.eff_hi,
        )
        if self.step_count < self.warmup_n:
            self.q_ema = self.q_default.copy()
        else:
            self.q_ema = self.ema_alpha * raw_target + (1.0 - self.ema_alpha) * self.q_ema

        self.step_count += 1
        return self.q_ema.copy(), act, obs
