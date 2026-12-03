"""SQLite session, state-transition and alert records, with local-day summaries."""
from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import TextIO

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    started_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    ended_at REAL
);
CREATE TABLE IF NOT EXISTS transitions (
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    at REAL NOT NULL,
    metric TEXT NOT NULL,
    state TEXT NOT NULL,
    PRIMARY KEY (session_id, metric, at)
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    at REAL NOT NULL,
    metric TEXT NOT NULL,
    state TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS alerts_by_session ON alerts(session_id, at);
"""
METRICS = ("mouth", "attention", "posture")
ZONES = ("MONITOR", "LEFT", "RIGHT", "KEYBOARD", "AWAY")


class SessionLog:
    def __init__(self, path: Path, started_at: float) -> None:
        self.connection = sqlite3.connect(path, timeout=5)
        try:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA foreign_keys=ON")
            self.connection.executescript(SCHEMA)
            with self.connection:
                cursor = self.connection.execute(
                    "INSERT INTO sessions(started_at, last_seen_at) VALUES (?, ?)",
                    (started_at, started_at),
                )
                self.id = cursor.lastrowid
                self.connection.executemany(
                    "INSERT INTO transitions VALUES (?, ?, ?, 'UNKNOWN')",
                    [(self.id, started_at, metric) for metric in METRICS],
                )
        except BaseException:
            self.connection.close()
            raise
        self.last_seen = started_at
        self.states = dict.fromkeys(METRICS, "UNKNOWN")

    def record(
        self, at: float, states: dict[str, str], alerts: list[tuple[str, str]] | None = None
    ) -> None:
        changes = [(self.id, at, metric, state) for metric, state in states.items()
                   if self.states[metric] != state]
        if not changes and not alerts and at - self.last_seen < 1.0:
            return
        with self.connection:
            if changes:
                self.connection.executemany(
                    "INSERT INTO transitions VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(session_id, metric, at) DO UPDATE SET state=excluded.state",
                    changes,
                )
            if alerts:
                self.connection.executemany(
                    "INSERT INTO alerts(session_id, at, metric, state) VALUES (?, ?, ?, ?)",
                    [(self.id, at, metric, state) for metric, state in alerts],
                )
            self.connection.execute("UPDATE sessions SET last_seen_at=? WHERE id=?", (at, self.id))
        self.states.update(states)
        self.last_seen = at

    def close(self, at: float) -> None:
        try:
            with self.connection:
                self.connection.execute(
                    "UPDATE sessions SET last_seen_at=?, ended_at=? WHERE id=?",
                    (at, at, self.id),
                )
        finally:
            self.connection.close()


@dataclass
class Totals:
    duration: float = 0.0
    states: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    alerts: Counter[str] = field(default_factory=Counter)

    def percent(self, metric: str, state: str) -> str:
        known = sum(seconds for key, seconds in self.states[metric].items() if key != "UNKNOWN")
        return f"{100 * self.states[metric][state] / known:.1f}%" if known else "n/a"

    def summary(self) -> str:
        elapsed = str(timedelta(seconds=int(self.duration + 0.5)))
        mouth = self.percent("mouth", "MOUTH_OPEN")
        posture = self.percent("posture", "GOOD_POSTURE")
        zones = " ".join(f"{zone} {self.percent('attention', zone)}" for zone in ZONES)
        counts = ", ".join(f"{metric} {self.alerts[metric]}" for metric in METRICS)
        return (f"  Duration {elapsed}  |  Lips parted {mouth}  |  Good posture {posture}\n"
                f"  Gaze  {zones}\n"
                f"  Alerts {sum(self.alerts.values())} ({counts})")


def _local_day(at: float) -> date:
    return datetime.fromtimestamp(at).date()


def _daily_slices(start: float, end: float) -> Iterator[tuple[date, float]]:
    while start < end:
        day = _local_day(start)
        midnight = datetime.combine(day + timedelta(days=1), time.min).timestamp()
        stop = min(midnight, end)
        yield day, stop - start
        start = stop


def collect_stats(
    path: Path,
) -> tuple[dict[date, Totals], list[tuple[int, float, Totals]]]:
    days: dict[date, Totals] = defaultdict(Totals)
    sessions = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        # One read snapshot keeps transitions and heartbeats from different frames separate.
        connection.execute("BEGIN")
        for sid, start, end in connection.execute(
            "SELECT id, started_at, COALESCE(ended_at, last_seen_at) FROM sessions"
        ):
            totals = Totals(end - start)
            sessions.append((sid, start, totals))
            for day, seconds in _daily_slices(start, end):
                days[day].duration += seconds

            rows = connection.execute(
                "SELECT metric, state, at FROM transitions WHERE session_id=? ORDER BY metric, at",
                (sid,),
            )
            previous = {}
            for metric, state, at in rows:
                if metric in previous:
                    prior_state, prior_at = previous[metric]
                    _add_interval(totals, days, metric, prior_state, prior_at, at)
                previous[metric] = state, at
            for metric, (state, at) in previous.items():
                _add_interval(totals, days, metric, state, at, end)

            for at, metric in connection.execute(
                "SELECT at, metric FROM alerts WHERE session_id=?", (sid,)
            ):
                totals.alerts[metric] += 1
                days[_local_day(at)].alerts[metric] += 1
    return days, sessions


def _add_interval(
    totals: Totals, days: dict[date, Totals], metric: str, state: str, start: float, end: float
) -> None:
    totals.states[metric][state] += end - start
    for day, seconds in _daily_slices(start, end):
        days[day].states[metric][state] += seconds


def print_stats(path: Path, output: TextIO) -> None:
    if not path.is_file():
        print("No sessions recorded yet.", file=output)
        return
    days, sessions = collect_stats(path)
    if not sessions:
        print("No sessions recorded yet.", file=output)
        return
    print("Daily totals (local time)", file=output)
    for day, totals in sorted(days.items(), reverse=True):
        print(f"{day:%Y-%m-%d}\n{totals.summary()}", file=output)
    print("\nSessions", file=output)
    for sid, start, totals in sorted(sessions, key=lambda item: item[1], reverse=True):
        print(f"#{sid}  {datetime.fromtimestamp(start):%Y-%m-%d %H:%M:%S}\n"
              f"{totals.summary()}", file=output)
