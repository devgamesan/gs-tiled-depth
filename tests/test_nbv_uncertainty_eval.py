"""CPU-only regression tests for NBV uncertainty evaluation metrics."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.eval_nbv_uncertainty import boundaries, summarize, write_json  # noqa: E402


@pytest.fixture
def telemetry_case(tmp_path):
    tiles = {
        "0_0": {
            "frames": 40,
            "pixels": 160,
            "probes": 10,
            "flagged": 5,
            "flagged_unresolved": 2,
            "c0": 0.2,
            "c2": 0.5,
            "fallback_frames": 1,
            "matched": True,
        },
        "0_1": {
            "frames": 60,
            "pixels": 240,
            "probes": 30,
            "flagged": 10,
            "flagged_unresolved": 4,
            "c0": 0.4,
            "c2": 0.3,
            "fallback_frames": 2,
            "matched": True,
        },
    }
    write_json(tmp_path / "tiles.json", tiles)
    write_json(tmp_path / "control.json", tiles)
    write_json(tmp_path / "quality.json", {"W05": 43.0, "floor_rms": None})
    write_json(
        tmp_path / "report.json",
        {
            "elapsed_seconds": 100,
            "cpu_peak_rss_bytes": 1000,
            "gpu_peak_memory_bytes": 2000,
            "profile": {"process_vram_peak_bytes": 3000},
        },
    )
    return tmp_path, tiles


def test_summary_aggregates_probe_weighted_metrics(telemetry_case):
    case, _ = telemetry_case
    summary = summarize(case, case / "control.json")
    assert summary["budget_matched"] is True
    assert summary["frames"] == 100
    assert summary["pixels"] == 400
    assert summary["probes"] == 40
    assert summary["flagged"] == 15
    assert summary["flagged_unresolved"] == 6
    assert summary["flagged_satisfied"] == 9
    assert summary["fallback_frames"] == 3
    assert summary["c0"] == pytest.approx(0.35)
    assert summary["c2"] == pytest.approx(0.35)
    assert summary["W05"] == 43.0
    assert summary["floor_rms"] is None
    assert summary["elapsed_seconds"] == 100
    assert summary["peak_rss_bytes"] == 1000
    assert summary["peak_vram_bytes"] == 3000
    assert summary["tile_peak_vram_bytes"] == 2000
    assert summarize(case, None)["budget_matched"] is None


@pytest.mark.parametrize("mismatch", ["tiles", "frames", "pixels", "matched"])
def test_summary_requires_matching_per_tile_budget(telemetry_case, mismatch):
    case, tiles = telemetry_case
    if mismatch == "tiles":
        tiles["1_0"] = tiles.pop("0_1")
    elif mismatch == "matched":
        tiles["0_0"]["matched"] = False
    else:
        # Preserve totals to ensure the check requires per-tile agreement.
        tiles["0_0"][mismatch] += 1
        tiles["0_1"][mismatch] -= 1
    write_json(case / "tiles.json", tiles)
    assert summarize(case, case / "control.json")["budget_matched"] is False


def test_boundary_metrics_use_connected_components_and_diagonal_threshold():
    # The first triangle has a diagonal of exactly 0.5 m.
    large = [[0, 0, 0], [0.3, 0, 0], [0, 0.4, 0]]
    small = [[1, 0, 0], [1.1, 0, 0], [1, 0.1, 0]]
    # Two triangles touch at one vertex; their connected boundary has
    # a diagonal above 0.5 m even though each triangle's is smaller.
    touching = [[2, 0, 0], [1.7, 0, 0], [1.9, 0.1, 0], [2.3, 0, 0], [2.1, 0.1, 0]]
    vertices = np.array(large + small + touching, dtype=np.float64)
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [6, 9, 10]])
    result = boundaries(vertices, faces)
    assert result["ge05"] == 2
    assert result["boundary_edges"] == 12
    assert result["non_manifold_edges"] == 0
    expected_length = sum(
        np.linalg.norm(vertices[face] - vertices[np.roll(face, 1)], axis=1).sum() for face in faces
    )
    assert result["bndLen"] == pytest.approx(expected_length)
