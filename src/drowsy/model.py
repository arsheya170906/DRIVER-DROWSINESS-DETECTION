"""CNN architectures for open/closed eye classification (input: 1x64x64 grayscale)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from . import config


class BaselineCNN(nn.Module):
    """Re-implementation of the reference repo's model: 3 x (conv+pool) -> dense 64 -> 2.

    Differences from the original are only the framework (PyTorch) and the 1-channel input.
    """

    def __init__(self, size: int = config.IMG_SIZE):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        )
        with torch.no_grad():
            flat = self.features(torch.zeros(1, 1, size, size)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(flat, 64), nn.ReLU(),
                                  nn.Dropout(0.5), nn.Linear(64, 2))

    def forward(self, x):
        return self.head(self.features(x))


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class EyeNet(nn.Module):
    """Improved model: BatchNorm, double-conv blocks, global average pooling (fewer params,
    translation tolerant), dropout. Per-image standardisation makes it less sensitive to exposure."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(_block(1, 16), _block(16, 32), _block(32, 64), _block(64, 96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, 2))

    @staticmethod
    def standardise(x):
        m = x.mean((1, 2, 3), keepdim=True)
        s = x.std((1, 2, 3), keepdim=True) + 1e-3
        return (x - m) / s

    def forward(self, x):
        return self.head(self.features(self.standardise(x)))


ARCHS = {"baseline": BaselineCNN, "eyenet": EyeNet}


def build(arch: str) -> nn.Module:
    return ARCHS[arch]()


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(model: nn.Module, arch: str, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "state": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["arch"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()
