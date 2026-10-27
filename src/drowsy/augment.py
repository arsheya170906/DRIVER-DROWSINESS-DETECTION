"""Batched, device-side augmentation and low-light simulation (all on float tensors in [0, 1])."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def darken(x: torch.Tensor, level: float, noise: float = 0.0, generator=None) -> torch.Tensor:
    """Simulate low light. level 0 = unchanged, 1 = very dark.

    Mimics a camera in a dim cabin: lower exposure (gain), a gamma lift of the shadows and
    sensor noise that is relatively stronger in dark images.
    """
    gain = 1.0 - 0.9 * level
    out = gain * x.clamp(0, 1) ** (1.0 + 0.8 * level)
    sigma = noise if noise > 0 else 0.03 * level
    if sigma > 0:
        out = out + sigma * torch.randn(out.shape, device=out.device, generator=generator)
    return out.clamp(0, 1)


def geometric(x: torch.Tensor, rot_deg=10.0, shift=0.1, scale=0.1, flip=True) -> torch.Tensor:
    n = x.shape[0]
    dev = x.device
    ang = (torch.rand(n, device=dev) * 2 - 1) * math.radians(rot_deg)
    sc = 1 + (torch.rand(n, device=dev) * 2 - 1) * scale
    tx = (torch.rand(n, device=dev) * 2 - 1) * shift * 2
    ty = (torch.rand(n, device=dev) * 2 - 1) * shift * 2
    fl = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0) if flip else torch.ones(n, device=dev)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([
        torch.stack([cos * fl, -sin, tx], 1),
        torch.stack([sin * fl, cos, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def photometric(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Random exposure, gamma, contrast, blur and noise: what a real webcam does to an eye crop."""
    n = x.shape[0]
    dev = x.device

    def u(lo, hi):
        return (lo + (hi - lo) * torch.rand(n, 1, 1, 1, device=dev))

    # exposure / low-light: gain in [0.15, 1.3], gamma in [0.7, 2.0]
    gain = 1 - strength * (1 - u(0.15, 1.3))
    gamma = 1 + strength * (u(0.7, 2.0) - 1)
    out = gain * x.clamp(1e-4, 1) ** gamma
    # contrast around the mean
    c = 1 + strength * (u(0.6, 1.4) - 1)
    m = out.mean((1, 2, 3), keepdim=True)
    out = (out - m) * c + m
    # blur on ~30% of samples (webcam defocus / motion)
    blurred = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), 3, 1)
    out = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.3 * strength, blurred, out)
    # sensor noise, stronger when the image is dark
    sigma = strength * u(0.0, 0.06) * (1.5 - gain.clamp(0, 1))
    out = out + sigma * torch.randn_like(out)
    return out.clamp(0, 1)


def train_augment(x: torch.Tensor, photometric_aug: bool = True) -> torch.Tensor:
    x = geometric(x)
    if photometric_aug:
        x = photometric(x)
    return x
