"""Temporal drowsiness logic: PERCLOS, micro-sleeps, blinks, yawns and the alert state machine.

Everything is time-based (seconds), so behaviour does not depend on the camera frame rate.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

OK, WARNING, ALERT = 0, 1, 2
STATE_NAMES = {OK: "ALERT-FREE", WARNING: "WARNING", ALERT: "DROWSY"}


@dataclass
class MonitorConfig:
    closed_prob_threshold: float = 0.5    # P(closed) above this counts as an eye-closed frame
    perclos_window_s: float = 30.0
    perclos_warn: float = 0.15
    perclos_alert: float = 0.30
    microsleep_s: float = 1.2             # continuous closure that triggers an alert
    blink_min_s: float = 0.04
    blink_max_s: float = 0.50
    yawn_min_s: float = 1.0               # mouth must stay open this long to count as a yawn
    yawn_window_s: float = 600.0
    yawns_warn: int = 3
    no_face_s: float = 3.0
    yawn_cooldown_s: float = 3.0


@dataclass
class MonitorStatus:
    state: int = OK
    eyes_closed: bool = False
    closure_s: float = 0.0
    perclos: float = 0.0
    blinks_per_min: float = 0.0
    yawns_recent: int = 0
    yawning: bool = False
    face_present: bool = True
    fatigue_score: float = 0.0
    reasons: list = field(default_factory=list)
    events: list = field(default_factory=list)   # new events emitted by this update

    @property
    def state_name(self) -> str:
        return STATE_NAMES[self.state]


class DrowsinessMonitor:
    def __init__(self, cfg: MonitorConfig | None = None):
        self.cfg = cfg or MonitorConfig()
        self.reset()

    def reset(self) -> None:
        self._samples: deque = deque()        # (t, closed 0/1)
        self._blinks: deque = deque()         # blink end times
        self._yawns: deque = deque()          # yawn times
        self._closure_start: float | None = None
        self._mouth_start: float | None = None
        self._yawn_counted = False
        self._last_yawn_t = -1e9
        self._no_face_start: float | None = None
        self._microsleep_flagged = False
        self._prev_t: float | None = None
        self.n_microsleeps = 0
        self.n_yawns = 0
        self.n_blinks = 0

    def update(self, t: float, closed_prob: float | None, mouth_open: bool, face_present: bool = True) -> MonitorStatus:
        c = self.cfg
        st = MonitorStatus(face_present=face_present)

        # --- face presence --------------------------------------------------
        if not face_present or closed_prob is None:
            if self._no_face_start is None:
                self._no_face_start = t
            self._end_closure(t, st)
            absent = t - self._no_face_start
            st.face_present = absent < c.no_face_s
            if not st.face_present:
                st.reasons.append("driver not visible")
            self._finish(t, st)
            return st
        self._no_face_start = None

        # --- eye closure ----------------------------------------------------
        closed = closed_prob > c.closed_prob_threshold
        self._samples.append((t, 1 if closed else 0))
        while self._samples and t - self._samples[0][0] > c.perclos_window_s:
            self._samples.popleft()

        if closed:
            if self._closure_start is None:
                self._closure_start = t
            st.closure_s = t - self._closure_start
            if st.closure_s >= c.microsleep_s and not self._microsleep_flagged:
                self._microsleep_flagged = True
                self.n_microsleeps += 1
                st.events.append({"type": "microsleep", "t": t, "value": st.closure_s})
        else:
            self._end_closure(t, st)
        st.eyes_closed = closed

        # --- yawning --------------------------------------------------------
        if mouth_open:
            if self._mouth_start is None:
                self._mouth_start = t
            if (t - self._mouth_start >= c.yawn_min_s and not self._yawn_counted
                    and t - self._last_yawn_t >= c.yawn_cooldown_s):
                self._yawn_counted = True
                self._last_yawn_t = t
                self._yawns.append(t)
                self.n_yawns += 1
                st.events.append({"type": "yawn", "t": t, "value": t - self._mouth_start})
            st.yawning = self._yawn_counted
        else:
            self._mouth_start = None
            self._yawn_counted = False

        self._finish(t, st)
        return st

    # ------------------------------------------------------------------
    def _end_closure(self, t: float, st: MonitorStatus) -> None:
        if self._closure_start is not None:
            dur = t - self._closure_start
            if self.cfg.blink_min_s <= dur <= self.cfg.blink_max_s:
                self._blinks.append(t)
                self.n_blinks += 1
            self._closure_start = None
            self._microsleep_flagged = False

    def _finish(self, t: float, st: MonitorStatus) -> None:
        c = self.cfg
        while self._yawns and t - self._yawns[0] > c.yawn_window_s:
            self._yawns.popleft()
        while self._blinks and t - self._blinks[0] > 60.0:
            self._blinks.popleft()
        n = len(self._samples)
        st.perclos = sum(s[1] for s in self._samples) / n if n else 0.0
        st.blinks_per_min = float(len(self._blinks))
        st.yawns_recent = len(self._yawns)
        if self._closure_start is not None and st.closure_s == 0.0:
            st.closure_s = t - self._closure_start

        level = OK
        if st.perclos >= c.perclos_warn:
            level = max(level, WARNING)
            st.reasons.append(f"PERCLOS {st.perclos:.0%}")
        if st.perclos >= c.perclos_alert:
            level = ALERT
        if st.closure_s >= c.microsleep_s:
            level = ALERT
            st.reasons.append(f"eyes closed {st.closure_s:.1f}s")
        if st.yawns_recent >= c.yawns_warn:
            level = max(level, WARNING)
            st.reasons.append(f"{st.yawns_recent} yawns")
        if st.yawning:
            level = max(level, WARNING)
            st.reasons.append("yawning")
        if not st.face_present:
            level = max(level, WARNING)
        st.state = level
        st.fatigue_score = 100.0 * (0.6 * min(st.perclos / c.perclos_alert, 1.0)
                                    + 0.25 * min(st.closure_s / c.microsleep_s, 1.0)
                                    + 0.15 * min(st.yawns_recent / c.yawns_warn, 1.0))
