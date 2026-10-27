"""Training loop for the eye-state CNNs (data lives on the accelerator, augmentation is batched)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import augment, config, data, model as M


def to_tensor(X: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(X).to(device).unsqueeze(1)  # uint8 (N,1,S,S)


@torch.no_grad()
def predict_proba(net, X_u8: torch.Tensor, batch: int = 1024, transform=None) -> np.ndarray:
    """Returns P(open) for every image (class index 1)."""
    net.eval()
    out = []
    for i in range(0, len(X_u8), batch):
        xb = X_u8[i:i + batch].float() / 255.0
        if transform is not None:
            xb = transform(xb)
        out.append(F.softmax(net(xb), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def train(arch: str, name: str, photometric: bool, epochs: int = 15, batch: int = 256,
          lr: float = 3e-3, seed: int = config.SEED, log=print) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = M.pick_device()
    ds = data.load_cache()
    sp = data.get_splits(ds)
    Xtr = to_tensor(sp["train"].X, device)
    ytr = torch.from_numpy(sp["train"].y).to(device)
    Xva = to_tensor(sp["val"].X, device)
    yva = sp["val"].y

    net = M.build(arch).to(device)
    log(f"[{name}] arch={arch} params={M.n_params(net):,} device={device} "
        f"train={len(ytr):,} val={len(yva):,} photometric_aug={photometric}")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(ytr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best, best_state = 1e9, None
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ytr), device=device)
        tot = 0.0
        for i in range(len(ytr) // batch):
            idx = perm[i * batch:(i + 1) * batch]
            xb = augment.train_augment(Xtr[idx].float() / 255.0, photometric)
            loss = F.cross_entropy(net(xb), ytr[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        p = predict_proba(net, Xva)
        va_loss = float(F.binary_cross_entropy(torch.tensor(p).clamp(1e-6, 1 - 1e-6),
                                               torch.tensor(yva, dtype=torch.float32)))
        va_acc = float(((p > 0.5) == yva).mean())
        hist["train_loss"].append(tot / (len(ytr) // batch))
        hist["val_loss"].append(va_loss)
        hist["val_acc"].append(va_acc)
        log(f"[{name}] epoch {ep + 1:2d}/{epochs} train_loss={hist['train_loss'][-1]:.4f} "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} ({time.time() - t0:.0f}s)")
        if va_loss < best:
            best = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    ckpt = config.MODELS_DIR / f"{name}.pt"
    M.save_checkpoint(net, arch, ckpt, {"photometric_aug": photometric, "epochs": epochs})
    (config.RESULTS_DIR / "history").mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "history" / f"{name}.json").write_text(json.dumps(
        {"arch": arch, "params": M.n_params(net), "photometric_aug": photometric,
         "train_seconds": time.time() - t0, **hist}, indent=2))
    log(f"[{name}] saved {ckpt}")
    return hist
