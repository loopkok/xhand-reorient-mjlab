#!/usr/bin/env python3
"""Evaluate a trained M3 BlindSpinZ policy on GPU (mjlab) + render MP4 video + CPU 500Hz Sim2Sim check.

Usage:
    CUDA_VISIBLE_DEVICES=2 ~/xhand-reorient-mjlab/.venv/bin/python scripts/eval_blind_spin.py \
        --task XHandRight-BlindSpinZ-50Hz \
        --checkpoint logs/rsl_rl/xhand_blind_spin/<run>/model_999.pt \
        --num-envs 64 --steps 1000 --render-mp4 eval_exp001.mp4 --sim2sim
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

import xhand_reorient.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xhand_reorient.assets.xhand_right_cfg import load_cube_spec, load_xhand_right_spec
from xhand_reorient.assets.xhand_right_constants import (
    ACTION_JOINT_UPPER_OVERRIDES,
    DEFAULT_CUBE_EDGE_M,
    DEFAULT_CUBE_MASS_KG,
    DEFAULT_CUBE_SPAWN_POS,
    DEFAULT_CUBE_SPAWN_QUAT,
    HAND_JOINT_NAMES,
    JOINT_LIMITS_RAD,
    PALM_UP_ROOT_POS,
    PALM_UP_ROOT_QUAT,
    REORIENT_DEFAULT_JOINT_POS,
    SYSID_DELAY_POLICY_STEPS_50HZ,
)


def _extract_policy(task_id: str, ckpt_path: Path, env: RslRlVecEnvWrapper, device: str):
    rl_cfg = load_rl_cfg(task_id)
    runner_cls = load_runner_cls(task_id)
    runner = runner_cls(env, asdict(rl_cfg), log_dir=None, device=device)
    runner.load(str(ckpt_path), map_location=device)
    policy = runner.get_inference_policy(device=device)
    return policy, runner


def run_gpu_eval(
    task_id: str,
    ckpt_path: Path,
    num_envs: int,
    steps: int,
    device: str,
    with_dr: bool = False,
):
    env_cfg = load_env_cfg(task_id, play=not with_dr)
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.episode_length_s = float(steps) * 0.02 + 1.0
    env_cfg.observations["policy"].enable_corruption = bool(with_dr)
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(raw_env)

    policy, runner = _extract_policy(task_id, ckpt_path, vec_env, device)
    if hasattr(policy, "rnn"):
        policy.rnn.hidden_state = None
    obs = vec_env.get_observations()

    robot = raw_env.scene["robot"]
    obj = raw_env.scene["object"]
    palm_id = robot.find_bodies(("right_hand_link",))[0][0]

    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    surv_steps = torch.zeros(num_envs, device=device)
    cum_rad = torch.zeros(num_envs, device=device)
    angvel_samples = []
    torque_sat_samples = []
    jerk_samples = []
    prev_c1 = None
    prev_c2 = None

    with torch.inference_mode():
        for step in range(steps):
            actions = policy(obs)
            obs, _, dones, _ = vec_env.step(actions)

            # Collect spin & safety stats on still-alive trajectories (first episode only)
            palm_quat = robot.data.body_link_pose_w[:, palm_id, 3:7]
            from mjlab.utils.lab_api.math import quat_apply_inverse

            omega_palm = quat_apply_inverse(palm_quat, obj.data.root_link_ang_vel_w)
            omega_z = omega_palm[:, 0]  # palm normal (+X local = world +Z)
            cum_rad += torch.where(alive, omega_z * 0.02, torch.zeros_like(omega_z))
            surv_steps += alive.float()
            if alive.any():
                angvel_samples.append(float(omega_z[alive].mean().item()))

            ctrl_ids = robot.indexing.ctrl_ids
            limits = raw_env.sim.model.actuator_forcerange[:, ctrl_ids, :].abs().amax(dim=-1)
            sat = (robot.data.actuator_force.abs() > 0.9 * limits).float().mean(dim=-1)
            if alive.any():
                torque_sat_samples.append(float(sat[alive].mean().item()))

            c = raw_env.action_manager.get_term("joint_pos").processed_action.clone()
            if prev_c1 is not None and prev_c2 is not None and alive.any():
                jerk = torch.sqrt(torch.mean((c - 2.0 * prev_c1 + prev_c2) ** 2, dim=-1))
                jerk_samples.append(float(jerk[alive].mean().item()))
            prev_c2 = prev_c1
            prev_c1 = c

            alive = alive & (~dones.bool())
            if not alive.any():
                break

    summary = {
        "mode": "gpu_with_dr" if with_dr else "gpu_nominal",
        "num_envs": num_envs,
        "horizon_steps": steps,
        "survival_rate": float(alive.float().mean().item()),
        "mean_survival_steps": float(surv_steps.mean().item()),
        "mean_spin_angvel_z_rad_s": float(np.mean(angvel_samples)) if angvel_samples else 0.0,
        "mean_revolutions": float((cum_rad / (2.0 * math.pi)).mean().item()),
        "max_revolutions": float((cum_rad / (2.0 * math.pi)).max().item()),
        "mean_torque_sat_ratio": float(np.mean(torque_sat_samples)) if torque_sat_samples else 0.0,
        "mean_action_jerk_rms_rad": float(np.mean(jerk_samples)) if jerk_samples else 0.0,
    }
    raw_env.close()
    return summary, runner


def run_cpu_sim2sim(
    task_id: str,
    ckpt_path: Path,
    steps: int = 1000,
    delay_steps: int = SYSID_DELAY_POLICY_STEPS_50HZ,
    render_mp4: Path | None = None,
    render_grid: Path | None = None,
    device: str = "cpu",
    preloaded_policy=None,
):
    """Independent CPU 500 Hz implicitfast MuJoCo Sim2Sim verification & optional MP4 render."""
    # Build standalone 500 Hz implicitfast CPU scene directly from M1/M2 assets (no mjlab sim!).
    world = mujoco.MjSpec()
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.iterations = 50
    world.option.gravity = [0.0, 0.0, -9.81]
    world.visual.global_.offwidth = 640
    world.visual.global_.offheight = 480

    # Ground + lighting
    world.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        rgba=[0.18, 0.20, 0.23, 1.0],
        contype=1,
        conaffinity=1,
    )
    world.worldbody.add_light(pos=[0.3, -0.3, 1.0], dir=[-0.2, 0.2, -1.0], diffuse=[0.85, 0.85, 0.85])
    world.worldbody.add_light(pos=[-0.3, 0.3, 0.8], dir=[0.2, -0.2, -1.0], diffuse=[0.45, 0.45, 0.50])

    hand_spec = load_xhand_right_spec(mocap=False, populate_assets=True)
    hframe = world.worldbody.add_frame(pos=list(PALM_UP_ROOT_POS), quat=list(PALM_UP_ROOT_QUAT))
    hframe.attach_body(hand_spec.body("right_hand_link"), "", "")

    cube_spec = load_cube_spec(DEFAULT_CUBE_EDGE_M, DEFAULT_CUBE_MASS_KG, add_freejoint=True)
    cframe = world.worldbody.add_frame(pos=list(DEFAULT_CUBE_SPAWN_POS), quat=list(DEFAULT_CUBE_SPAWN_QUAT))
    cframe.attach_body(cube_spec.body("reorient_cube"), "", "")

    model = world.compile()
    data = mujoco.MjData(model)

    env_cfg = load_env_cfg(task_id, play=True)
    use_qpos_err = "qpos_error" in env_cfg.observations["policy"].terms
    act_cfg = env_cfg.actions["joint_pos"]
    action_scale = float(act_cfg.action_scale)
    ema_alpha = float(act_cfg.ema_alpha)
    if preloaded_policy is not None:
        policy = preloaded_policy
    else:
        env_cfg.scene.num_envs = 1
        dummy_raw = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        dummy_vec = RslRlVecEnvWrapper(dummy_raw)
        policy, _ = _extract_policy(task_id, ckpt_path, dummy_vec, device)
        dummy_raw.close()

    # Joint ordering & soft limits (exact match to EntityCfg soft_joint_pos_limit_factor=0.95)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in HAND_JOINT_NAMES]
    qpos_adr = np.array([model.jnt_qposadr[j] for j in jids], dtype=int)
    aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in HAND_JOINT_NAMES]
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "reorient_cube")
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = int(model.jnt_qposadr[cube_jid])
    cube_qvel_adr = int(model.jnt_dofadr[cube_jid])

    hard_lo = np.array([JOINT_LIMITS_RAD[j][0] for j in HAND_JOINT_NAMES], dtype=np.float64)
    hard_hi = np.array([JOINT_LIMITS_RAD[j][1] for j in HAND_JOINT_NAMES], dtype=np.float64)
    mid = 0.5 * (hard_lo + hard_hi)
    half = 0.5 * (hard_hi - hard_lo) * 0.95
    soft_lo = mid - half
    soft_hi = mid + half
    eff_hi = soft_hi.copy()
    for i, j in enumerate(HAND_JOINT_NAMES):
        if j in ACTION_JOINT_UPPER_OVERRIDES:
            eff_hi[i] = min(eff_hi[i], ACTION_JOINT_UPPER_OVERRIDES[j])

    q_default = np.array([REORIENT_DEFAULT_JOINT_POS[j] for j in HAND_JOINT_NAMES], dtype=np.float64)
    data.qpos[qpos_adr] = q_default
    data.ctrl[aids] = q_default
    data.qpos[cube_qpos_adr : cube_qpos_adr + 3] = DEFAULT_CUBE_SPAWN_POS
    data.qpos[cube_qpos_adr + 3 : cube_qpos_adr + 7] = DEFAULT_CUBE_SPAWN_QUAT
    mujoco.mj_forward(model, data)

    q_ema = q_default.copy()
    prev_raw_action = np.zeros(12, dtype=np.float64)
    delay_fifo = [q_default.copy() for _ in range(delay_steps + 1)]
    warmup_n = 20  # 0.4 s @ 50 Hz

    frames = []
    grid_samples: list[tuple[int, float, np.ndarray]] = []
    grid_steps = set(np.linspace(0, max(steps - 1, 1), 8, dtype=int).tolist()) if render_grid is not None else set()
    renderer = None
    cam = None
    if render_mp4 is not None or render_grid is not None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.10, 0.0, 0.33]
        cam.distance = 0.34
        cam.elevation = -32.0
        cam.azimuth = 140.0

    # Clear recurrent hidden state so GRU re-initializes cleanly for batch_size=1
    if hasattr(policy, "rnn"):
        policy.rnn.hidden_state = None
    elif hasattr(policy, "reset"):
        policy.reset(torch.ones(1, dtype=torch.bool, device=device))

    cum_rad = 0.0
    angvels = []
    dropped_step = None
    substeps = 10  # 10 * 0.002s = 0.02s (50 Hz)

    from tensordict import TensorDict

    with torch.inference_mode():
        for step in range(steps):
            q = data.qpos[qpos_adr].copy()
            q_norm = np.clip((q - mid) / (half + 1e-6), -1.0, 1.0)
            t_norm = np.clip((q_ema - mid) / (half + 1e-6), -1.0, 1.0)
            if use_qpos_err:
                obs_np = np.concatenate([q_norm, q_norm - t_norm, prev_raw_action], axis=0)
            else:
                obs_np = np.concatenate([q_norm, prev_raw_action], axis=0)

            obs_td = TensorDict(
                {"policy": torch.from_numpy(obs_np.astype(np.float32)).unsqueeze(0).to(device)},
                batch_size=[1],
            )
            act = policy(obs_td)[0].detach().cpu().numpy().astype(np.float64)
            prev_raw_action = act.copy()

            raw_target = np.clip(q_default + action_scale * np.clip(act, -1.0, 1.0), soft_lo, eff_hi)
            if step < warmup_n:
                q_ema = q_default.copy()
            else:
                q_ema = ema_alpha * raw_target + (1.0 - ema_alpha) * q_ema

            delay_fifo.insert(0, q_ema.copy())
            delay_fifo.pop()
            data.ctrl[aids] = delay_fifo[delay_steps]

            mujoco.mj_step(model, data, nstep=substeps)

            cpos = data.xpos[cube_bid].copy()
            omega_z = float(data.qvel[cube_qvel_adr + 5])  # world +Z = palm normal when flat
            cum_rad += omega_z * 0.02
            angvels.append(omega_z)

            if renderer is not None and ((render_mp4 is not None and step % 2 == 0) or step in grid_steps):
                renderer.update_scene(data, camera=cam)
                rgb = renderer.render().copy()
                if render_mp4 is not None and step % 2 == 0:  # 25 fps MP4
                    frames.append(rgb)
                if step in grid_steps:
                    grid_samples.append((step, cum_rad / (2.0 * math.pi), rgb))

            if cpos[2] < 0.22 or np.linalg.norm(cpos[:2] - np.array(DEFAULT_CUBE_SPAWN_POS[:2])) > 0.14:
                dropped_step = step
                break

    if renderer is not None:
        renderer.close()
    if render_mp4 is not None and frames:
        render_mp4.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v2 as imageio

            imageio.mimsave(str(render_mp4), frames, fps=25)
        except Exception:
            # Fallback to ffmpeg via raw frames or PIL animated GIF
            gif_path = render_mp4.with_suffix(".gif")
            from PIL import Image

            imgs = [Image.fromarray(f) for f in frames]
            imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=40, loop=0)
            render_mp4 = gif_path

    if render_grid is not None and grid_samples:
        from PIL import Image, ImageDraw

        render_grid.parent.mkdir(parents=True, exist_ok=True)
        h, w, _ = grid_samples[0][2].shape
        cols, rows = 4, 2
        canvas = Image.new("RGB", (cols * w, rows * h), (20, 22, 26))
        draw = ImageDraw.Draw(canvas)
        for idx, (st, revs, rgb) in enumerate(grid_samples[:8]):
            r, c = divmod(idx, cols)
            canvas.paste(Image.fromarray(rgb), (c * w, r * h))
            label = f"t={st * 0.02:.1f}s | rev={revs:+.2f}"
            draw.rectangle([c * w + 8, r * h + 8, c * w + 270, r * h + 34], fill=(0, 0, 0))
            draw.text((c * w + 14, r * h + 14), label, fill=(245, 245, 245))
        canvas.save(render_grid)

    return {
        "mode": "cpu_500hz_implicitfast_sim2sim",
        "delay_steps_50hz": delay_steps,
        "survived_steps": int(dropped_step if dropped_step is not None else steps),
        "dropped": dropped_step is not None,
        "mean_spin_angvel_z_rad_s": float(np.mean(angvels)) if angvels else 0.0,
        "total_revolutions": float(cum_rad / (2.0 * math.pi)),
        "video_path": str(render_mp4) if render_mp4 is not None else None,
        "grid_path": str(render_grid) if render_grid is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="XHandRight-BlindSpinZ-50Hz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--sim2sim", action="store_true")
    parser.add_argument("--render-mp4", type=Path, default=None)
    parser.add_argument("--render-grid", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res: dict[str, object] = {"task": args.task, "checkpoint": str(args.checkpoint)}
    res["gpu_nominal"], runner_nom = run_gpu_eval(
        args.task, args.checkpoint, args.num_envs, args.steps, args.device, with_dr=False
    )
    res["gpu_with_dr"], _ = run_gpu_eval(
        args.task, args.checkpoint, args.num_envs, args.steps, args.device, with_dr=True
    )
    if args.sim2sim or args.render_mp4 is not None or args.render_grid is not None:
        res["cpu_sim2sim"] = run_cpu_sim2sim(
            args.task,
            args.checkpoint,
            steps=args.steps,
            render_mp4=args.render_mp4,
            render_grid=args.render_grid,
            device=args.device,
            preloaded_policy=runner_nom.get_inference_policy(device=args.device),
        )

    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
