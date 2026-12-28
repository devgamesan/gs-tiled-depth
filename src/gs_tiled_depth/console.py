"""Helpers for consistent command-line output."""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime
from threading import Event, Thread
from time import monotonic
from typing import TextIO

_PROGRESS_INTERVAL_SECONDS = 15


def log(message: str, *, stream: TextIO | None = None) -> None:
    """Write a timestamped message using the local time zone."""
    output = sys.stdout if stream is None else stream
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    message = "".join(char if char.isprintable() else repr(char)[1:-1] for char in message)
    print(f"[{timestamp}] {message}", file=output, flush=True)


class Progress:
    """Report elapsed time and loop progress at most once every 15 seconds."""

    def __init__(self, label: str, *, emit: Callable[[str], None] = log) -> None:
        self.label = label
        self.emit = emit
        self.started = self.last = monotonic()

    def update(self, completed: int, total: int, *, detail: str = "") -> None:
        self.heartbeat(f"{detail} {completed:,}/{total:,}".strip())

    def heartbeat(self, detail: str = "") -> None:
        now = monotonic()
        if now - self.last >= _PROGRESS_INTERVAL_SECONDS:
            self.last = now
            self.emit(
                f"{self.label} {detail + ' ' if detail else ''}elapsed={now - self.started:.1f}s"
            )

    @contextmanager
    def waiting(self, detail: str) -> Generator[None]:
        """Keep reporting while a blocking dependency call controls the work."""
        finished = Event()

        def report_until_finished() -> None:
            while not finished.wait(_PROGRESS_INTERVAL_SECONDS):
                self.heartbeat(detail)

        reporter = Thread(target=report_until_finished, daemon=True)
        reporter.start()
        try:
            yield
        finally:
            finished.set()
            reporter.join()
