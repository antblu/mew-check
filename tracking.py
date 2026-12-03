"""Monotonic timers for observations that must persist across frames."""
from dataclasses import dataclass


@dataclass
class Hold:
    seconds: float
    since: float | None = None

    def update(self, condition: bool, now: float) -> bool:
        if not condition:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.seconds
