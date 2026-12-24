#!/usr/bin/env python3
"""M3 Hands-on Learning Exercise: ~200-Line Minimal PyTorch PPO for Continuous Control.

Goal (Master Doc V2.1 §4.1(6)):
  Write core PPO from scratch (no rsl_rl / SB3) and verify the 5 classic RL pitfalls
  on a fast built-in continuous control env (2D pendulum / single-finger torque-limited
  PD tracker — zero extra gym dependencies required!).

How to use:
  1. Run ``python scripts/mini_ppo_practice.py --check`` right now to see all TODO tests.
  2. Fill in the 4 marked TODO blocks (RunningMeanStd, ActorCritic.act, compute_gae
     with terminated-vs-truncated bootstrap, and clipped ppo_update).
  3. Re-run ``--check`` until all 4 unit assertions PASS, then run ``--train`` to watch
     your own PPO solve the task and log approx_kl / clip_frac / explained_variance!
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


# ---------------------------------------------------------------------------
# Built-in Vectorized Continuous Control Toy Env (XHand 1-DOF Finger Tracking!)
# ---------------------------------------------------------------------------
class VectorizedFingerTrackEnv:
    """N parallel 1-DOF damped finger joints tracking a moving sinusoidal target.

    State (4D): [q - q_target, qd, q_target, sin(phase)]
    Action (1D): target offset in [-1, 1], with 1-step transport delay (just like M2!).
    Terminates early if |q| > 1.8 rad (hard stop crash), truncates at 200 steps.
    """

    def __init__(self, num_envs: int = 64, seed: int = 0) -> None:
        self.num_envs = num_envs
        self.obs_dim = 4
        self.act_dim = 1
        self.dt = 0.02
        self.max_steps = 200
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros(num_envs, dtype=np.float32)
        self.qd = np.zeros(num_envs, dtype=np.float32)
        self.phase = np.zeros(num_envs, dtype=np.float32)
        self.step_count = np.zeros(num_envs, dtype=np.int32)
        self.prev_cmd = np.zeros(num_envs, dtype=np.float32)
        self.reset()

    def _target(self) -> np.ndarray:
        return 0.7 * np.sin(self.phase)

    def _obs(self) -> np.ndarray:
        tgt = self._target()
        return np.stack([self.q - tgt, self.qd * 0.2, tgt, np.cos(self.phase)], axis=-1).astype(
            np.float32
        )

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            mask = np.ones(self.num_envs, dtype=bool)
        n = int(mask.sum())
        if n > 0:
            self.q[mask] = self.rng.uniform(-0.4, 0.4, size=n)
            self.qd[mask] = self.rng.uniform(-0.2, 0.2, size=n)
            self.phase[mask] = self.rng.uniform(0.0, 2.0 * math.pi, size=n)
            self.step_count[mask] = 0
            self.prev_cmd[mask] = self.q[mask]
        return self._obs()

    def step(self, action: np.ndarray):
        cmd = np.clip(action.reshape(-1), -1.0, 1.0) * 1.2
        # 1-step transport delay (mirrors M2 20 ms RS485 delay!)
        delayed_cmd = self.prev_cmd.copy()
        self.prev_cmd = cmd.copy()

        # Simple second-order PD + friction dynamics (2 substeps)
        for _ in range(2):
            tau = np.clip(12.0 * (delayed_cmd - self.q) - 0.6 * self.qd, -3.0, 3.0)
            qdd = (tau - 0.08 * np.tanh(10.0 * self.qd)) / 0.04
            self.qd = self.qd + qdd * (self.dt / 2.0)
            self.q = self.q + self.qd * (self.dt / 2.0)

        self.phase += 2.5 * self.dt
        self.step_count += 1

        err = self.q - self._target()
        reward = (1.0 - 2.0 * err * err - 0.02 * (cmd ** 2)).astype(np.float32)

        terminated = np.abs(self.q) > 1.8  # True failure (must NOT bootstrap!)
        truncated = (self.step_count >= self.max_steps) & (~terminated)  # Time-out (MUST bootstrap!)
        next_obs_before_reset = self._obs().copy()

        done = terminated | truncated
        if done.any():
            self.reset(done)
        obs_after_reset = self._obs()
        return obs_after_reset, reward, terminated, truncated, next_obs_before_reset


# ---------------------------------------------------------------------------
# MODULE 1: RunningMeanStd (Pitfall #1: freeze stats at inference!)
# ---------------------------------------------------------------------------
class RunningMeanStd:
    """Online Welford mean/variance tracker for observation normalization."""

    def __init__(self, shape: int, eps: float = 1e-8) -> None:
        self.mean = torch.zeros(shape, dtype=torch.float32)
        self.var = torch.ones(shape, dtype=torch.float32)
        self.count = float(eps)

    def update(self, x: torch.Tensor) -> None:
        """TODO(1): Update running mean, var, count from batch ``x`` of shape ``(B, D)``.

        Hint (parallel Chan/Welford merge):
          batch_mean = x.mean(dim=0)
          batch_var  = x.var(dim=0, unbiased=False)
          batch_cnt  = x.shape[0]
          delta = batch_mean - self.mean
          tot_cnt = self.count + batch_cnt
          new_mean = self.mean + delta * batch_cnt / tot_cnt
          m_a = self.var * self.count
          m_b = batch_var * batch_cnt
          M2 = m_a + m_b + delta.square() * self.count * batch_cnt / tot_cnt
          self.mean, self.var, self.count = new_mean, M2 / tot_cnt, tot_cnt
        """
        raise NotImplementedError("Fill in TODO(1): RunningMeanStd.update")

    def normalize(self, x: torch.Tensor, clip: float = 10.0) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -clip, clip)


# ---------------------------------------------------------------------------
# MODULE 2: ActorCritic (Pitfall #2: sum log_prob across action dim!)
# ---------------------------------------------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(0.5)))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, 1),
        )

    def get_dist_and_value(self, obs: torch.Tensor):
        mean = self.actor_mean(obs)
        std = torch.exp(self.log_std).clamp(0.05, 2.0).expand_as(mean)
        return Normal(mean, std), self.critic(obs).squeeze(-1)

    def act(self, obs: torch.Tensor):
        """TODO(2): Sample action, compute scalar log_prob per env, and value.

        Pitfall #2: ``dist.log_prob(a)`` has shape ``(N, act_dim)`` — you MUST sum over
        ``dim=-1`` so log_prob has shape ``(N,)``! Forgetting ``.sum(-1)`` silently
        broadcasts wrong shapes in ``ratio * adv`` when act_dim > 1!
        """
        raise NotImplementedError("Fill in TODO(2): ActorCritic.act")


# ---------------------------------------------------------------------------
# MODULE 3: GAE (Pitfall #3: distinguish terminated vs time-out truncated!)
# ---------------------------------------------------------------------------
def compute_gae(
    rewards: torch.Tensor,          # (T, N)
    values: torch.Tensor,           # (T, N)
    next_values: torch.Tensor,      # (T, N)  V(s_{t+1}) BEFORE auto-reset!
    terminated: torch.Tensor,       # (T, N)  True ONLY on real failure
    dones: torch.Tensor,            # (T, N)  terminated | truncated
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TODO(3): Compute Generalized Advantage Estimation ``(advantages, returns)``.

    Pitfall #3:
      - TD target uses ``non_terminal = (~terminated).float()`` so time-outs STILL
        bootstrap ``gamma * next_values[t]``!
      - GAE recursion cuts across episode boundaries using ``not_done = (~dones).float()``:
          delta = rewards[t] + gamma * next_values[t] * non_terminal[t] - values[t]
          gae   = delta + gamma * lam * not_done[t] * gae
      - ``returns = advantages + values``
    """
    raise NotImplementedError("Fill in TODO(3): compute_gae")


# ---------------------------------------------------------------------------
# MODULE 4: Clipped PPO Update (Pitfalls #4 & #5: adv norm, ratio clip, grad norm)
# ---------------------------------------------------------------------------
@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 1.0
    epochs: int = 5
    mini_batch_size: int = 256


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,          # (B, obs_dim)
    actions: torch.Tensor,      # (B, act_dim)
    old_logp: torch.Tensor,     # (B,)
    advantages: torch.Tensor,   # (B,)
    returns: torch.Tensor,      # (B,)
    cfg: PPOConfig,
) -> dict[str, float]:
    """TODO(4): Perform ``cfg.epochs`` mini-batch PPO updates and return diagnostic dict.

    Must include:
      1. Normalize advantages: ``adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)``
      2. Random mini-batch shuffling each epoch
      3. ``ratio = torch.exp(new_logp - mb_old_logp)``
      4. Clipped surrogate: ``-torch.min(ratio * mb_adv, torch.clamp(ratio, 1-eps, 1+eps) * mb_adv).mean()``
      5. Value loss: ``0.5 * (values - mb_ret).square().mean()``
      6. Entropy bonus: ``-cfg.ent_coef * dist.entropy().sum(dim=-1).mean()``
      7. ``nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)``
      8. Return ``{"approx_kl": ..., "clip_frac": ..., "policy_loss": ..., "value_loss": ...}``
    """
    raise NotImplementedError("Fill in TODO(4): ppo_update")


# ---------------------------------------------------------------------------
# Self-Test Harness (verifies all 5 classic PPO pitfalls before training!)
# ---------------------------------------------------------------------------
def run_self_checks() -> None:
    print("Running M3 Mini-PPO self-checks...")
    # Check 1: RunningMeanStd
    rms = RunningMeanStd(4)
    x = torch.randn(500, 4) * 3.0 + 5.0
    rms.update(x[:250])
    rms.update(x[250:])
    assert torch.allclose(rms.mean, x.mean(0), atol=1e-3), "RunningMeanStd mean mismatch"
    assert torch.allclose(rms.var, x.var(0, unbiased=False), atol=1e-2), "RunningMeanStd var mismatch"
    print("  [PASS] 1/4 RunningMeanStd Welford merge")

    # Check 2: ActorCritic shapes (test act_dim=3 to catch missing .sum(-1)!)
    ac = ActorCritic(obs_dim=4, act_dim=3)
    a, lp, v = ac.act(torch.zeros(8, 4))
    assert a.shape == (8, 3) and lp.shape == (8,) and v.shape == (8,), f"Bad shapes: {a.shape}, {lp.shape}, {v.shape}"
    print("  [PASS] 2/4 ActorCritic log_prob shape (summed over action dim)")

    # Check 3: GAE timeout bootstrapping vs true termination
    r = torch.ones(2, 2)
    val = torch.zeros(2, 2)
    nval = torch.full((2, 2), 10.0)
    term = torch.tensor([[False, False], [True, False]])  # env0 died, env1 timed out!
    dones = torch.tensor([[False, False], [True, True]])
    adv, ret = compute_gae(r, val, nval, term, dones, gamma=0.9, lam=0.95)
    assert abs(float(adv[1, 0]) - 1.0) < 1e-5, f"Terminated env should not bootstrap! got {adv[1, 0]}"
    assert abs(float(adv[1, 1]) - 10.0) < 1e-5, f"Truncated env MUST bootstrap! got {adv[1, 1]}"
    print("  [PASS] 3/4 compute_gae terminated vs truncated bootstrap")

    # Check 4: PPO update runs & returns diagnostics
    opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
    obs_b = torch.randn(64, 4)
    act_b, lp_b, _ = ac.act(obs_b)
    stats = ppo_update(
        ac, opt, obs_b, act_b.detach(), lp_b.detach(), torch.randn(64), torch.randn(64), PPOConfig(mini_batch_size=32)
    )
    for k in ("approx_kl", "clip_frac", "policy_loss", "value_loss"):
        assert k in stats and math.isfinite(stats[k]), f"Missing/non-finite metric {k}"
    print("  [PASS] 4/4 ppo_update & diagnostic metrics")
    print("ALL SELF-CHECKS PASSED! Run with --train to train your own PPO.")


def train_loop(iters: int = 80) -> None:
    env = VectorizedFingerTrackEnv(num_envs=64)
    model = ActorCritic(env.obs_dim, env.act_dim)
    rms = RunningMeanStd(env.obs_dim)
    cfg = PPOConfig()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    T = 64
    obs_np = env.reset()
    for it in range(1, iters + 1):
        obs_buf = torch.zeros(T, env.num_envs, env.obs_dim)
        act_buf = torch.zeros(T, env.num_envs, env.act_dim)
        lp_buf = torch.zeros(T, env.num_envs)
        val_buf = torch.zeros(T, env.num_envs)
        nval_buf = torch.zeros(T, env.num_envs)
        rew_buf = torch.zeros(T, env.num_envs)
        term_buf = torch.zeros(T, env.num_envs, dtype=torch.bool)
        done_buf = torch.zeros(T, env.num_envs, dtype=torch.bool)

        for t in range(T):
            raw_obs_t = torch.from_numpy(obs_np)
            rms.update(raw_obs_t)
            norm_obs_t = rms.normalize(raw_obs_t)
            with torch.no_grad():
                act_t, lp_t, val_t = model.act(norm_obs_t)
            obs_np, rew, term, trunc, next_before_reset = env.step(act_t.numpy())
            with torch.no_grad():
                _, nval_t = model.get_dist_and_value(rms.normalize(torch.from_numpy(next_before_reset)))

            obs_buf[t] = norm_obs_t
            act_buf[t] = act_t
            lp_buf[t] = lp_t
            val_buf[t] = val_t
            nval_buf[t] = nval_t
            rew_buf[t] = torch.from_numpy(rew)
            term_buf[t] = torch.from_numpy(term)
            done_buf[t] = torch.from_numpy(term | trunc)

        adv, ret = compute_gae(rew_buf, val_buf, nval_buf, term_buf, done_buf, cfg.gamma, cfg.lam)
        stats = ppo_update(
            model,
            opt,
            obs_buf.reshape(-1, env.obs_dim),
            act_buf.reshape(-1, env.act_dim),
            lp_buf.reshape(-1),
            adv.reshape(-1),
            ret.reshape(-1),
            cfg,
        )
        y_var = ret.var().item()
        ev = 1.0 - (ret - val_buf).var().item() / max(y_var, 1e-8)
        if it % 10 == 0 or it == 1:
            print(
                f"iter={it:03d} | rew/step={rew_buf.mean().item():+.3f} | "
                f"kl={stats['approx_kl']:.4f} | clip={stats['clip_frac']:.3f} | "
                f"EV={ev:+.3f} | std={model.log_std.exp().item():.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Run the 4 unit checks on your TODOs")
    parser.add_argument("--train", action="store_true", help="Train on VectorizedFingerTrackEnv")
    parser.add_argument("--iters", type=int, default=80)
    args = parser.parse_args()
    if args.check:
        run_self_checks()
    elif args.train:
        train_loop(args.iters)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
