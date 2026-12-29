"""Wall-clock, local-time-window, and signal-safe execution guards."""

from __future__ import annotations

import signal
import time
from datetime import datetime, timedelta
from typing import Any


def _parse_hhmm(hhmm: str) -> tuple[int, int]:
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time string, got {hhmm!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid HH:MM time string: {hhmm!r}")
    return hour, minute


class ScheduleGuard:
    """Tracks wall-clock limits, local stop-before deadlines, and SIGINT/SIGTERM."""

    def __init__(
        self,
        max_wall_minutes: float | None = None,
        stop_before_local: str | None = None,
        now_fn: Any = None,
        mono_fn: Any = None,
    ) -> None:
        self.max_wall_minutes = max_wall_minutes
        self.stop_before_local = stop_before_local
        self._now_fn = now_fn or datetime.now
        self._mono_fn = mono_fn or time.monotonic

        self._start_mono = float(self._mono_fn())
        self._start_local: datetime = self._now_fn()
        self._deadline_local: datetime | None = None
        if stop_before_local:
            raw = stop_before_local.strip()
            if "-" in raw:
                self._deadline_local = datetime.fromisoformat(raw.replace(" ", "T"))
            else:
                hour, minute = _parse_hhmm(raw)
                candidate = self._start_local.replace(hour=hour, minute=minute, second=0, microsecond=0)
                if candidate <= self._start_local:
                    candidate = candidate + timedelta(days=1)
                self._deadline_local = candidate

        self._signal_received: int | None = None
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self._installed = False

    def install(self) -> "ScheduleGuard":
        """Install non-fatal SIGINT/SIGTERM handlers that trigger clean checkpoint-and-exit."""
        if self._installed:
            return self

        def _handler(signum: int, _frame: Any) -> None:
            self._signal_received = signum

        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)
        self._installed = True
        return self

    def uninstall(self) -> None:
        """Restore previous signal handlers."""
        if not self._installed:
            return
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
        self._installed = False

    def __enter__(self) -> "ScheduleGuard":
        return self.install()

    def __exit__(self, *_args: Any) -> None:
        self.uninstall()

    @property
    def elapsed_minutes(self) -> float:
        return (float(self._mono_fn()) - self._start_mono) / 60.0

    def stop_reason(self) -> str | None:
        """Return a human-readable stop reason if a limit or signal triggered, else None."""
        if self._signal_received is not None:
            return f"signal:{self._signal_received}"
        if self.max_wall_minutes is not None and self.elapsed_minutes >= self.max_wall_minutes:
            return f"max_wall_minutes:{self.max_wall_minutes}"
        if self._deadline_local is not None and self._now_fn() >= self._deadline_local:
            return f"stop_before_local:{self.stop_before_local}"
        return None

    def should_stop(self) -> bool:
        return self.stop_reason() is not None
