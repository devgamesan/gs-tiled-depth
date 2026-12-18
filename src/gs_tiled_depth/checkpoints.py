"""Atomic NPZ checkpoint storage and cache-key validation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def _save_tile(path: Path, key: str, vertices, faces, metrics):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                vertices=np.asarray(vertices, dtype=np.float64),
                faces=np.asarray(faces, dtype=np.int64),
                cache_key=np.asarray(key),
                metadata=np.asarray(json.dumps(metrics, ensure_ascii=False)),
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_tile(path: Path, key: str):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["cache_key"].item()) != key:
                return None
            return (
                archive["vertices"],
                archive["faces"],
                json.loads(str(archive["metadata"].item())),
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
