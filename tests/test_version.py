from __future__ import annotations

import tomllib
from pathlib import Path

import gs_tiled_depth

PROJECT_ROOT = Path(__file__).parents[1]


def test_package_version_matches_pyproject():
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
        expected = tomllib.load(f)["project"]["version"]

    assert gs_tiled_depth.__version__ == expected
