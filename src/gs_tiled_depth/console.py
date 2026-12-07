"""Helpers for consistent command-line output."""

from __future__ import annotations

import sys
from datetime import datetime
from typing import TextIO


def log(message: str, *, stream: TextIO | None = None) -> None:
    """Write a timestamped message using the local time zone."""
    output = sys.stdout if stream is None else stream
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", file=output, flush=True)
