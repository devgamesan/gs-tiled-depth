import json
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.compare_mesh_quality import _ray_segment_depth, _scene_for_mesh  # noqa: E402
from tools.measure_occupancy import (  # noqa: E402
    COUNT,
    FILES,
    VOXEL,
    cells,
    column_probe,
    free_metrics,
    occupied_metrics,
    path_metrics,
    segment_hit,
    summary,
    validate,
)
from tools.measure_surfaces import STEP, contrast, support  # noqa: E402


def slab(low, high):
    extents = np.asarray(high) - np.asarray(low)
    return trimesh.creation.box(extents=extents).apply_translation(
        (np.asarray(low) + np.asarray(high)) / 2
    )


def door_wall():
    parts = [
        slab([-0.5, 0.0, -0.05], [0.5, 0.2, 0.05]),
        slab([-0.5, 0.7, -0.05], [0.5, 1.0, 0.05]),
        slab([-0.5, 0.2, -0.05], [-0.15, 0.7, 0.05]),
        slab([0.15, 0.2, -0.05], [0.5, 0.7, 0.05]),
    ]
    return trimesh.util.concatenate(parts)


def test_observed_retention_and_lost_obstacle():
    # A single pixel observes one of four cells, exactly like #121.
    views = dict(depth=[np.ones((1, 1))], view=[np.eye(4)], intrinsics=np.eye(3))
    lo = np.array([0.49, 0.4, 0.99])
    hi = lo + [2.1 * STEP, 0.2, 2.1 * STEP]
    x, z, mask = support(views, lo, hi)
    assert mask.tolist() == [[True, False], [False, False]]
    floor = slab(
        [x[0, 0] - STEP / 2, 0.4, z[0, 0] - STEP / 2], [x[0, 0] + STEP / 2, 0.5, z[0, 0] + STEP / 2]
    )
    y, _ = column_probe(floor, x, z, lo[1], hi[1])
    metrics = occupied_metrics(y, mask)
    assert metrics["hits"] == 1 and metrics["misses"] == 0
    assert metrics["retention"] == 1.0
    assert metrics["gap_area"] == 0.0
    assert metrics["gap_clusters"] == 0 and metrics["max_gap_area"] == 0.0
    # Lost obstacle control: the surface drops out of the probed band.
    floor.apply_translation([0, -1.0, 0])
    y, _ = column_probe(floor, x, z, lo[1], hi[1])
    metrics = occupied_metrics(y, mask)
    assert metrics["misses"] == 1 == int(mask.sum())
    assert metrics["retention"] == 0.0
    assert metrics["gap_area"] == pytest.approx(mask.sum() * STEP**2)
    assert metrics["gap_clusters"] == 1


def test_blocked_opening_control():
    path = np.array([[0.0, 0.45, -0.5], [0.0, 0.45, 0.5]])
    opened = path_metrics(door_wall(), path, "clear")
    assert opened["segments"] == 1
    assert opened["false_hits"] == 0
    assert opened["blocked"] is False
    assert opened["min_clearance"] == pytest.approx(0.15 - VOXEL, abs=1e-5)
    closed = path_metrics(slab([-0.5, 0.0, -0.05], [0.5, 1.0, 0.05]), path, "clear")
    assert closed["false_hits"] == 1
    assert closed["obstacle_hits"] == 1
    assert closed["blocked"] is True
    assert closed["min_clearance"] == pytest.approx(-VOXEL, abs=1e-5)
    # The wall surface itself is retained in both variants away from the door.
    x, z = np.array([[-0.4]]), np.array([[0.0]])
    for wall in (door_wall(), slab([-0.5, 0.0, -0.05], [0.5, 1.0, 0.05])):
        y, _ = column_probe(wall, x, z, 0.2, 1.2)
        assert occupied_metrics(y, np.array([[True]]))["misses"] == 0


def test_free_region_false_hits_debris_and_obstacle():
    lo = np.array([0.3, 0.8, 0.3])
    hi = np.array([0.7, 1.2, 0.7])
    box = np.array([lo, hi])
    x, z = cells(lo, hi)
    assert x.size == 961  # Float rounding floors 0.4 / STEP to 31 columns per axis.
    empty = slab([9.9, 9.9, 9.9], [10.1, 10.1, 10.1])
    y, faces = column_probe(empty, x, z, lo[1], hi[1])
    metrics = free_metrics(y, faces, box, empty)
    assert metrics["probes"] == x.size
    assert metrics["false_hits"] == 0
    assert metrics["false_hit_rate"] == 0.0
    assert metrics["debris_hits"] == 0 and metrics["obstacle_hits"] == 0
    assert metrics["debris_components"] == 0
    # A floating box fully inside the annotated free volume is debris.
    float_box = slab([0.46, 0.95, 0.46], [0.54, 1.05, 0.54])
    y, faces = column_probe(float_box, x, z, lo[1], hi[1])
    metrics = free_metrics(y, faces, box, float_box)
    expected = int(((x >= 0.46) & (x <= 0.54) & (z >= 0.46) & (z <= 0.54)).sum())
    assert metrics["false_hits"] == expected > 0
    assert metrics["debris_hits"] == expected
    assert metrics["obstacle_hits"] == 0
    assert metrics["debris_components"] == 1
    # A box crossing the region edge toward outside structure is an obstacle.
    anchored = slab([0.51, 0.9, 0.46], [1.5, 1.1, 0.54])
    y, faces = column_probe(anchored, x, z, lo[1], hi[1])
    metrics = free_metrics(y, faces, box, anchored)
    expected = int(((x >= 0.51) & (x <= 0.7) & (z >= 0.46) & (z <= 0.54)).sum())
    assert metrics["false_hits"] == expected > 0
    assert metrics["obstacle_hits"] == expected
    assert metrics["debris_hits"] == 0
    assert metrics["debris_components"] == 0


def test_unknown_handling():
    metrics = occupied_metrics(np.array([[np.nan]]), np.zeros((1, 1), bool))
    assert all(value is None for value in metrics.values())
    x, z = cells(np.array([0.0, 0.0, 0.0]), np.array([0.01, 1.0, 0.01]))
    assert x.size == 0
    mesh = slab([9.9, 9.9, 9.9], [10.1, 10.1, 10.1])
    y, faces = column_probe(mesh, x, z, 0.0, 1.0)
    metrics = free_metrics(y, faces, np.array([[0.0, 0.0, 0.0], [0.01, 1.0, 0.01]]), mesh)
    assert metrics["probes"] == 0 and metrics["false_hit_rate"] is None
    # Unknown regions are excluded and single pairs carry no verdict.
    runs = {
        f"run-0{i}": {f"{case}/{file}": {} for case in ("baseline", "production") for file in FILES}
        for i in (1, 2, 3)
    }
    item = dict(
        n_runs=3,
        configs={},
        commits={f"run-0{i}/{c}": "a" for i in (1, 2, 3) for c in ("baseline", "production")},
        export_error={f"run-0{i}/{c}": 0.0 for i in (1, 2, 3) for c in ("baseline", "production")},
        regions={"wall": dict(label="unknown", cells=0)},
        paths={},
        runs=runs,
        limitations="",
    )
    assert "excluded" in summary({"scene": item})
    single = dict(
        n_runs=1,
        configs={},
        commits={"run-01/baseline": "a"},
        export_error={"run-01/baseline": 0.0},
        regions={"hall": dict(label="free", cells=4)},
        paths={},
        runs={
            "run-01": {
                f"{case}/{file}": {
                    "region:hall/false_hits": 2,
                    "region:hall/debris_hits": 1,
                    "region:hall/obstacle_hits": 1,
                }
                for case in ("baseline", "production")
                for file in FILES
            }
        },
        limitations="",
    )
    assert "|2|2|—|unknown|" in summary({"scene": single})


def test_path_segments_and_segment_hit_parity():
    mesh = slab([-0.2, -0.2, -0.2], [0.2, 0.5, 0.2])
    scene = _scene_for_mesh(mesh)
    depth, face = segment_hit(scene, (0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
    assert depth == pytest.approx(0.5)
    assert face is not None and face >= 0
    assert _ray_segment_depth(scene, (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)) == pytest.approx(depth)
    assert segment_hit(scene, (0.0, 1.0, 0.0), (0.0, 0.8, 0.0)) == (None, None)
    assert _ray_segment_depth(scene, (0.0, 1.0, 0.0), (0.0, 0.8, 0.0)) is None
    plate = slab([-0.2, 0.4, -0.2], [0.2, 0.5, 0.2])
    path = np.array([[0.0, 1.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.0]])
    metrics = path_metrics(plate, path, "hit")
    assert metrics["segments"] == 3
    assert metrics["hits"] == 3 and metrics["missed"] == 0
    short = path_metrics(plate, np.array([[0.0, 1.0, 0.0], [0.0, 0.8, 0.0]]), "hit")
    assert short["hits"] == 0 and short["missed"] == 1


def test_clearance_exact():
    floor = slab([-1.0, 0.9, -1.0], [1.0, 1.0, 1.0])
    path = np.array([[-0.5, 1.2, 0.0], [0.5, 1.2, 0.0]])
    metrics = path_metrics(floor, path, "clear")
    assert metrics["false_hits"] == 0
    assert metrics["min_clearance"] == pytest.approx(0.2 - VOXEL, abs=1e-5)
    assert metrics["blocked"] is False
    crossed = path_metrics(floor, np.array([[0.0, 1.2, 0.0], [0.0, 0.8, 0.0]]), "clear")
    assert crossed["false_hits"] == 1
    assert crossed["min_clearance"] == pytest.approx(-VOXEL, abs=1e-5)
    assert crossed["blocked"] is True


def test_validation_rejects_mismatched_capture(tmp_path):
    ref = dict(tiles=[[1, 2]], input_sha256="abc")
    root = tmp_path / "capture"
    root.mkdir()
    (root / "report.json").write_text(json.dumps(dict(tiles=[dict(tile=[9])], input_sha256="abc")))
    with pytest.raises(ValueError, match="Tile mismatch"):
        validate(root, ref)
    (root / "report.json").write_text(
        json.dumps(dict(tiles=[dict(tile=[1, 2])], input_sha256="zzz"))
    )
    with pytest.raises(ValueError, match="Input or frame"):
        validate(root, ref)


def test_verdict_pathway():
    def compare(base, prod):
        runs = {
            i: {"baseline/m": {"misses": b}, "production/m": {"misses": p}}
            for i, (b, p) in enumerate(zip(base, prod, strict=True))
        }
        return contrast(runs, "m", "misses", COUNT)

    assert compare([0, 0, 0], [2, 3, 4])["verdict"] == "higher"
    assert compare([0, 1, 0], [0, 1, 1])["verdict"] == "within band"
    assert compare([0, 2, 0], [3, 2, 0])["verdict"] == "mixed"
