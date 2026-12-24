#!/usr/bin/env python3
"""Export a trained M3 BlindSpinZ recurrent PPO checkpoint to ONNX + NumPy companion weights,
and run a strict 500-step recurrent parity test (PyTorch vs ONNX Runtime vs pure NumPy).

Usage (on GPU host haining14):
    CUDA_VISIBLE_DEVICES=2 /home/loopkok/xhand-reorient-mjlab/.venv/bin/python \
        scripts/export_onnx_blind_spin.py \
        --task XHandRight-BlindSpinZ-50Hz \
        --checkpoint logs/rsl_rl/xhand_blind_spin/2026-12-23_19-36-51_EXP001_BlindSpinZ_v3/model_999.pt \
        --out-dir data/eval/exp001 --name blind_spin_v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import xhand_reorient.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from tensordict import TensorDict
from xhand_reorient.assets.xhand_right_constants import (
    ACTION_JOINT_UPPER_OVERRIDES,
    HAND_JOINT_NAMES,
    REORIENT_DEFAULT_JOINT_POS,
    SYSID_HARDWARE_PROFILE,
)
from xhand_reorient.deploy.blind_spin_policy import (
    NumpyBlindSpinModel,
    OnnxBlindSpinModel,
)


class ExportableBlindSpinActor(nn.Module):
    """Explicit stateless-signature wrapper: (obs[1, obs_dim], h_in[1, 1, H]) -> (action[1, 12], h_out[1, 1, H])."""

    def __init__(self, actor: nn.Module, action_dim: int = 12) -> None:
        super().__init__()
        self.obs_normalizer = actor.obs_normalizer
        self.gru = actor.rnn.rnn
        self.mlp = actor.mlp
        self.det_head = (
            actor.distribution.as_deterministic_output_module()
            if getattr(actor, "distribution", None) is not None
            else None
        )
        self.action_dim = int(action_dim)

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.obs_normalizer(obs)
        # Single-step sequence: (seq_len=1, batch=1, obs_dim)
        gru_out, h_out = self.gru(x.unsqueeze(0), h_in)
        mlp_out = self.mlp(gru_out.squeeze(0))
        if self.det_head is not None:
            action = self.det_head(mlp_out)
        else:
            action = mlp_out[..., : self.action_dim]
        return action, h_out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_numpy_weights(actor: nn.Module, out_npz: Path, action_dim: int = 12) -> None:
    """Save exact float32 weights for zero-dependency NumPy deployment fallback."""
    sd = actor.state_dict()
    arrays: dict[str, np.ndarray] = {
        "obs_mean": sd["obs_normalizer._mean"].detach().cpu().numpy().astype(np.float32),
        "obs_std": sd["obs_normalizer._std"].detach().cpu().numpy().astype(np.float32),
        "obs_eps": np.array([float(actor.obs_normalizer.eps)], dtype=np.float32),
        "gru_weight_ih_l0": sd["rnn.rnn.weight_ih_l0"].detach().cpu().numpy().astype(np.float32),
        "gru_weight_hh_l0": sd["rnn.rnn.weight_hh_l0"].detach().cpu().numpy().astype(np.float32),
        "gru_bias_ih_l0": sd["rnn.rnn.bias_ih_l0"].detach().cpu().numpy().astype(np.float32),
        "gru_bias_hh_l0": sd["rnn.rnn.bias_hh_l0"].detach().cpu().numpy().astype(np.float32),
        "action_dim": np.array([int(action_dim)], dtype=np.int32),
    }

    linear_idx = 0
    for mod in actor.mlp:
        if isinstance(mod, nn.Linear):
            arrays[f"mlp_w_{linear_idx}"] = mod.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"mlp_b_{linear_idx}"] = mod.bias.detach().cpu().numpy().astype(np.float32)
            linear_idx += 1

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **arrays)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, default="XHandRight-BlindSpinZ-50Hz")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/eval/exp001"))
    ap.add_argument("--name", type=str, default="blind_spin_v3")
    ap.add_argument("--parity-steps", type=int, default=500)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    device = "cpu"
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = 1
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(raw_env)

    rl_cfg = load_rl_cfg(args.task)
    runner_cls = load_runner_cls(args.task)
    runner = runner_cls(vec_env, asdict(rl_cfg), log_dir=None, device=device)
    runner.load(str(args.checkpoint), map_location=device)
    actor = runner.get_inference_policy(device=device)
    actor.eval()
    raw_env.close()

    obs_dim = int(actor.obs_normalizer._mean.shape[-1])
    hidden_dim = int(actor.rnn.rnn.hidden_size)
    action_dim = 12

    wrapper = ExportableBlindSpinActor(actor, action_dim=action_dim).eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / f"{args.name}.onnx"
    npz_path = args.out_dir / f"{args.name}_weights.npz"
    meta_path = args.out_dir / f"{args.name}_meta.json"

    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
    dummy_h = torch.zeros((1, 1, hidden_dim), dtype=torch.float32)

    print(f"Exporting ONNX (opset={args.opset}): {onnx_path}")
    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        str(onnx_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["obs", "h_in"],
        output_names=["action", "h_out"],
    )

    print(f"Exporting NumPy companion weights: {npz_path}")
    export_numpy_weights(actor, npz_path, action_dim=action_dim)

    # 500-step sequential recurrent parity verification
    rng = np.random.default_rng(42)
    obs_seq = rng.uniform(-1.0, 1.0, size=(args.parity_steps, obs_dim)).astype(np.float32)

    # 1. Live rsl-rl PyTorch actor (exact eval_blind_spin inference path)
    if hasattr(actor, "rnn"):
        actor.rnn.hidden_state = None
    pt_actions = np.zeros((args.parity_steps, action_dim), dtype=np.float32)
    with torch.inference_mode():
        for k in range(args.parity_steps):
            td = TensorDict({"policy": torch.from_numpy(obs_seq[k : k + 1])}, batch_size=[1])
            pt_actions[k] = actor(td)[0].cpu().numpy()

    # 2. ONNX Runtime
    ort_model = OnnxBlindSpinModel(onnx_path)
    ort_actions = np.zeros((args.parity_steps, action_dim), dtype=np.float32)
    ort_times = []
    for k in range(args.parity_steps):
        t0 = time.perf_counter()
        ort_actions[k] = ort_model.step(obs_seq[k])
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    # 3. Pure NumPy
    np_model = NumpyBlindSpinModel(npz_path)
    np_actions = np.zeros((args.parity_steps, action_dim), dtype=np.float32)
    np_times = []
    for k in range(args.parity_steps):
        t0 = time.perf_counter()
        np_actions[k] = np_model.step(obs_seq[k])
        np_times.append((time.perf_counter() - t0) * 1000.0)

    diff_pt_ort = float(np.max(np.abs(pt_actions - ort_actions)))
    diff_pt_np = float(np.max(np.abs(pt_actions - np_actions)))
    diff_ort_np = float(np.max(np.abs(ort_actions - np_actions)))

    print(f"\n=== {args.parity_steps}-STEP SEQUENTIAL RECURRENT PARITY ===")
    print(f"  max |PyTorch - ONNXRuntime| = {diff_pt_ort:.3e}  (gate < 1e-5)")
    print(f"  max |PyTorch - PureNumPy  | = {diff_pt_np:.3e}  (gate < 1e-5)")
    print(f"  max |ONNX    - PureNumPy  | = {diff_ort_np:.3e}  (gate < 1e-5)")
    print(
        f"  Latency (ms/step) | ONNX: p50={np.percentile(ort_times, 50):.3f}, p95={np.percentile(ort_times, 95):.3f}"
        f" | NumPy: p50={np.percentile(np_times, 50):.3f}, p95={np.percentile(np_times, 95):.3f}"
    )

    assert diff_pt_ort < 1e-5, f"PyTorch vs ONNX parity FAILED: {diff_pt_ort}"
    assert diff_pt_np < 1e-5, f"PyTorch vs NumPy parity FAILED: {diff_pt_np}"
    assert diff_ort_np < 1e-5, f"ONNX vs NumPy parity FAILED: {diff_ort_np}"
    print("  ALL PARITY CHECKS PASSED!")

    act_cfg = env_cfg.actions["joint_pos"]
    meta = {
        "task": args.task,
        "checkpoint": str(args.checkpoint),
        "onnx_file": onnx_path.name,
        "onnx_sha256": _sha256(onnx_path),
        "numpy_weights_file": npz_path.name,
        "numpy_weights_sha256": _sha256(npz_path),
        "obs_dim": obs_dim,
        "hidden_dim": hidden_dim,
        "action_dim": action_dim,
        "obs_norm_eps": float(actor.obs_normalizer.eps),
        "deploy_contract": {
            "control_hz": 50.0,
            "action_scale": float(act_cfg.action_scale),
            "ema_alpha": float(act_cfg.ema_alpha),
            "warmup_time_s": float(act_cfg.warmup_time_s),
            "soft_limit_factor": 0.95,
            "joint_order": list(HAND_JOINT_NAMES),
            "cup2_default_pos": dict(REORIENT_DEFAULT_JOINT_POS),
            "upper_overrides": dict(ACTION_JOINT_UPPER_OVERRIDES),
            "hardware_profile": dict(SYSID_HARDWARE_PROFILE),
        },
        "parity": {
            "steps": int(args.parity_steps),
            "max_abs_diff_pytorch_vs_onnx": diff_pt_ort,
            "max_abs_diff_pytorch_vs_numpy": diff_pt_np,
            "max_abs_diff_onnx_vs_numpy": diff_ort_np,
            "onnx_p50_ms": float(np.percentile(ort_times, 50)),
            "onnx_p95_ms": float(np.percentile(ort_times, 95)),
            "numpy_p50_ms": float(np.percentile(np_times, 50)),
            "numpy_p95_ms": float(np.percentile(np_times, 95)),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Saved metadata: {meta_path}")


if __name__ == "__main__":
    main()
