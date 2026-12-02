"""Percentage progress reporting through :mod:`logging`."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from trascrivi.timefmt import format_elapsed, format_hms

log = logging.getLogger(__name__)


class ProgressLogger:
    """Logs ``label: NN% (pos / total), elapsed …, ETA …`` every ``step`` percent.

    ``position`` and ``total`` are expressed in seconds of audio.
    """

    def __init__(
        self,
        label: str,
        total: float,
        step: int = 5,
        clock: Callable[[], float] = time.monotonic,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        self.label = label
        self.total = max(total, 0.0)
        self.step = step
        self._clock = clock
        self._emit = emit or log.info
        self._started = clock()
        self._last_bucket = -1

    def update(self, position: float) -> None:
        if self.total <= 0:
            return
        percent = min(100, int(position / self.total * 100))
        bucket = percent // self.step
        if bucket <= self._last_bucket:
            return
        self._last_bucket = bucket
        elapsed = self._clock() - self._started
        msg = (
            f"{self.label}: {percent:3d}% "
            f"({format_hms(position)} / {format_hms(self.total)}), "
            f"elapsed {format_elapsed(elapsed)}"
        )
        if 0 < percent < 100:
            eta = elapsed * (100 - percent) / percent
            msg += f", ETA {format_elapsed(eta)}"
        self._emit(msg)

    def finish(self) -> float:
        """Log the 100% line if not already done; returns elapsed seconds."""
        if self._last_bucket < 100 // self.step:
            self.update(self.total)
        return self._clock() - self._started
