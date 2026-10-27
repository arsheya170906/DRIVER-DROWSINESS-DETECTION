"""SQLite persistence for monitoring sessions, per-second samples and alert events."""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import config


def _local_time(seconds: pd.Series) -> pd.Series:
    """Unix seconds -> naive local wall-clock time (so the dashboard matches your clock, not UTC)."""
    tz = datetime.now().astimezone().tzinfo
    return pd.to_datetime(seconds, unit="s", utc=True).dt.tz_convert(tz).dt.tz_localize(None)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, ended REAL, profile TEXT, mode TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS samples(
  session_id INTEGER, t REAL, ear REAL, mar REAL, p_closed REAL, perclos REAL,
  fatigue REAL, state INTEGER, brightness REAL);
CREATE TABLE IF NOT EXISTS events(
  session_id INTEGER, t REAL, type TEXT, value REAL, detail TEXT);
"""


class History:
    def __init__(self, path: Path = config.DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def start_session(self, profile: str, mode: str, source: str) -> int:
        with closing(self._conn()) as c, c:
            cur = c.execute("INSERT INTO sessions(started, profile, mode, source) VALUES(?,?,?,?)",
                            (time.time(), profile, mode, source))
            return cur.lastrowid

    def end_session(self, sid: int) -> None:
        with closing(self._conn()) as c, c:
            c.execute("UPDATE sessions SET ended=? WHERE id=?", (time.time(), sid))

    def log_sample(self, sid: int, t: float, ear, mar, p_closed, perclos, fatigue, state, brightness) -> None:
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)",
                      (sid, t, ear, mar, p_closed, perclos, fatigue, state, brightness))

    def log_event(self, sid: int, t: float, type_: str, value: float = 0.0, detail: str = "") -> None:
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO events VALUES(?,?,?,?,?)", (sid, t, type_, value, detail))

    # -- queries ------------------------------------------------------------
    def sessions(self) -> pd.DataFrame:
        with closing(self._conn()) as c:
            df = pd.read_sql_query(
                "SELECT s.id, s.started, s.ended, s.profile, s.mode, s.source, "
                "(SELECT COUNT(*) FROM events e WHERE e.session_id=s.id AND e.type='alert') AS alerts, "
                "(SELECT COUNT(*) FROM events e WHERE e.session_id=s.id AND e.type='yawn') AS yawns, "
                "(SELECT COUNT(*) FROM events e WHERE e.session_id=s.id AND e.type='microsleep') AS microsleeps "
                "FROM sessions s ORDER BY s.id DESC", c)
        # A session with no end time is either still running or was cut off (browser closed, Ctrl+C, crash).
        with closing(self._conn()) as c:
            last = pd.read_sql_query("SELECT session_id AS id, MAX(t) AS last_t FROM samples GROUP BY session_id", c)
        df = df.merge(last, on="id", how="left")
        now = time.time()
        open_ = df["ended"].isna()
        recent = (now - df["last_t"].fillna(df["started"])) < 15
        df["status"] = "finished"
        df.loc[open_ & recent, "status"] = "running"
        df.loc[open_ & ~recent, "status"] = "interrupted"
        df["ended"] = df["ended"].fillna(df["last_t"].where(df["status"] == "interrupted"))
        df["duration_s"] = (df["ended"].fillna(now) - df["started"]).round(0)
        for col in ("started", "ended"):
            df[col] = _local_time(df[col])
        return df.drop(columns="last_t")

    def events(self, sid: int | None = None) -> pd.DataFrame:
        q = "SELECT * FROM events" + (" WHERE session_id=?" if sid is not None else "") + " ORDER BY t DESC"
        with closing(self._conn()) as c:
            df = pd.read_sql_query(q, c, params=(sid,) if sid is not None else ())
        df["time"] = _local_time(df["t"])
        return df

    def samples(self, sid: int) -> pd.DataFrame:
        with closing(self._conn()) as c:
            return pd.read_sql_query("SELECT * FROM samples WHERE session_id=? ORDER BY t", c, params=(sid,))
