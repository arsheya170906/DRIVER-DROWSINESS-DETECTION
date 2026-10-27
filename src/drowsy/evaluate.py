"""Metrics and experiments for the CNN eye-state classifiers."""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import augment, config, data, lowlight, train
from . import model as M


def metrics(y_open: np.ndarray, p_open: np.ndarray, thr: float = 0.5) -> dict:
    """Positive class = CLOSED (the safety-critical class). `p_open` is P(open)."""
    y_closed = (y_open == 0).astype(int)
    p_closed = 1 - p_open
    pred = (p_closed > 1 - thr).astype(int)
    cm = confusion_matrix(y_closed, pred, labels=[0, 1])
    return {
        "n": int(len(y_open)),
        "accuracy": float(accuracy_score(y_closed, pred)),
        "precision_closed": float(precision_score(y_closed, pred, zero_division=0)),
        "recall_closed": float(recall_score(y_closed, pred, zero_division=0)),
        "f1_closed": float(f1_score(y_closed, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_closed, p_closed)) if len(np.unique(y_closed)) == 2 else float("nan"),
        "confusion": cm.tolist(),   # rows: true open/closed, cols: predicted open/closed
    }


def roc_points(y_open: np.ndarray, p_open: np.ndarray):
    fpr, tpr, _ = roc_curve((y_open == 0).astype(int), 1 - p_open)
    return fpr, tpr


def load_model(name: str):
    return M.load_checkpoint(config.MODELS_DIR / f"{name}.pt", M.pick_device())


def test_probs(net, X: np.ndarray, transform=None) -> np.ndarray:
    dev = next(net.parameters()).device
    return train.predict_proba(net, train.to_tensor(X, dev), transform=transform)


def per_condition(ds: data.Dataset, p_open: np.ndarray) -> list[dict]:
    rows = []
    groups = {
        "glasses": {0: "no glasses", 1: "glasses"},
        "reflections": {0: "no reflections", 1: "low reflections", 2: "high reflections"},
        "lighting": {0: "bad lighting", 1: "good lighting"},
        "sensor": {1: "RealSense SR300", 2: "IDS Imaging", 3: "Aptina"},
        "gender": {0: "male", 1: "female"},
    }
    for field_, names in groups.items():
        for v, label in names.items():
            m = ds.meta[field_] == v
            if m.sum() < 20 or len(np.unique(ds.y[m])) < 2:
                continue
            r = metrics(ds.y[m], p_open[m])
            rows.append({"group": field_, "condition": label, "n": r["n"], "accuracy": r["accuracy"],
                         "f1_closed": r["f1_closed"], "auc": r["auc"]})
    return rows


def lowlight_sweep(net, ds: data.Dataset, levels=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9), seed: int = 0) -> list[dict]:
    """Accuracy on synthetically darkened test images: raw, gamma-lift only, and gamma + CLAHE."""
    rng = np.random.default_rng(seed)
    rows = []
    for lv in levels:
        dark = np.stack([lowlight.darken_np(x, lv, rng) for x in ds.X])
        gam = np.stack([lowlight.enhance_gray(x, clahe=False) for x in dark])
        enh = np.stack([lowlight.enhance_gray(x) for x in dark])
        m_raw, m_gam, m_enh = (metrics(ds.y, test_probs(net, v)) for v in (dark, gam, enh))
        rows.append({"level": lv, "mean_brightness": float(dark.mean()),
                     "acc_raw": m_raw["accuracy"], "acc_gamma": m_gam["accuracy"], "acc_enhanced": m_enh["accuracy"],
                     "recall_closed_raw": m_raw["recall_closed"], "recall_closed_gamma": m_gam["recall_closed"],
                     "recall_closed_enhanced": m_enh["recall_closed"]})
    return rows


def latency_ms(name: str, runs: int = 200) -> dict:
    net = M.load_checkpoint(config.MODELS_DIR / f"{name}.pt", "cpu")
    x = torch.rand(2, 1, config.IMG_SIZE, config.IMG_SIZE)   # two eyes per frame
    with torch.no_grad():
        for _ in range(20):
            net(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            net(x)
    return {"cpu_ms_per_frame": (time.perf_counter() - t0) / runs * 1000,
            "params": M.n_params(net),
            "size_kb": (config.MODELS_DIR / f"{name}.pt").stat().st_size / 1024}
