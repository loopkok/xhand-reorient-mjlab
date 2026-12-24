"""Quaternion and SO(3) sampling helpers (wxyz convention, matching MuJoCo & mjlab)."""
from __future__ import annotations

import math

import torch


def random_quat_uniform(num_samples: int, device: torch.device | str) -> torch.Tensor:
    """Shoemake uniform random unit quaternions on SO(3), shape ``(N, 4)`` in ``(w, x, y, z)``."""
    u1 = torch.rand(num_samples, device=device)
    u2 = torch.rand(num_samples, device=device) * (2.0 * math.pi)
    u3 = torch.rand(num_samples, device=device) * (2.0 * math.pi)

    s1 = torch.sqrt(1.0 - u1)
    s2 = torch.sqrt(u1)

    w = s2 * torch.cos(u3)
    x = s1 * torch.sin(u2)
    y = s1 * torch.cos(u2)
    z = s2 * torch.sin(u3)
    return torch.stack((w, x, y, z), dim=-1)


def random_axis_angle_quat(
    num_samples: int,
    axis: tuple[float, float, float],
    angle_range: tuple[float, float],
    device: torch.device | str,
) -> torch.Tensor:
    """Uniform random rotation around a fixed unit axis, shape ``(N, 4)`` in ``(w, x, y, z)``."""
    angles = torch.empty(num_samples, device=device).uniform_(
        float(angle_range[0]), float(angle_range[1])
    )
    half = 0.5 * angles
    ax = torch.tensor(axis, dtype=torch.float32, device=device)
    ax = ax / ax.norm().clamp_min(1e-8)
    w = torch.cos(half)
    xyz = torch.sin(half).unsqueeze(-1) * ax.unsqueeze(0)
    return torch.cat((w.unsqueeze(-1), xyz), dim=-1)
