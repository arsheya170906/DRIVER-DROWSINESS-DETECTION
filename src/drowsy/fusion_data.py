"""Guided recording protocol that produces ground-truthed per-frame evidence for the fusion comparison.

Only numbers are stored (EAR, CNN probability, brightness, label), never the camera frames.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable

from . import config

FIELDS = ["subject", "condition", "closed", "ear", "p_cnn", "brightness", "enhanced"]
OPEN_TEXT = "OPEN your eyes and blink naturally"
CLOSED_TEXT = "CLOSE your eyes"


def schedule(rounds: int = 2, open_s: float = 15.0, closed_s: float = 8.0):
    """[(instruction, seconds, closed_label), ...]"""
    return [(OPEN_TEXT, open_s, 0), (CLOSED_TEXT, closed_s, 1)] * rounds


def total_seconds(rounds: int = 2, lead_in: float = 1.5) -> float:
    return sum(s for _, s, _ in schedule(rounds)) + lead_in * 2 * rounds


def run_protocol(engine, cap, subject: str, condition: str, rounds: int = 2, lead_in: float = 1.5,
                 on_frame: Callable | None = None, clock: Callable[[], float] = time.time):
    """Drive the camera through the protocol. `on_frame(frame, text, remaining_s, recording)` is for the UI.

    The `lead_in` seconds before each segment are *not* recorded, so the transition (eyelids moving) does not
    pollute the labels.
    """
    rows = []
    for text, secs, label in schedule(rounds):
        end = clock() + lead_in
        while clock() < end:
            ok, frame = cap.read()
            if ok and on_frame:
                on_frame(frame, f"GET READY: {text.lower()}", end - clock(), False)
        end = clock() + secs
        while clock() < end:
            ok, frame = cap.read()
            if not ok:
                continue
            r = engine.process(frame, 0.0)
            if r.face and r.p_cnn is not None:
                rows.append(dict(subject=subject, condition=condition, closed=label, ear=r.ear, p_cnn=r.p_cnn,
                                 brightness=r.brightness, enhanced=int(r.enhanced)))
            if on_frame:
                on_frame(frame, text, end - clock(), True)
    return rows


def save_rows(rows: list[dict], subject: str, condition: str, directory: Path | None = None) -> Path:
    directory = directory or config.RESULTS_DIR / "fusion_data"
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"{subject}_{condition}.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    return out


def summarize(rows: list[dict]) -> str:
    n_closed = sum(r["closed"] for r in rows)
    return f"{len(rows)} frames with a face ({n_closed} closed / {len(rows) - n_closed} open)"
