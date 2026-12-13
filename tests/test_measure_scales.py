import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.compare_mesh_quality import _scene_for_mesh  # noqa: E402
from tools.measure_occupancy import cells, column_probe  # noqa: E402
from tools.measure_scales import (  # noqa: E402
    DETECT,
    FILES,
    LOCALIZATION,
    SCALES,
    STEP,
    aggregate,
    clear_path_verdicts,
    detail_lines,
    false_component_extents,
    feature_kind,
    feature_label,
    free_verdicts,
    hit_path_verdicts,
    matrix_lines,
    max_support_distance,
    mesh_measurements,
    mode_verdict,
    occupied_verdicts,
    patch_verdicts,
    rise_verdicts,
    scale_label,
)


def slab(low, high):
    extents = np.asarray(high) - np.asarray(low)
    return trimesh.creation.box(extents=extents).apply_translation(
        (np.asarray(low) + np.asarray(high)) / 2
    )


def test_scale_constants():
    assert DETECT == 2 * STEP == 0.025
    assert LOCALIZATION == 0.05
    assert SCALES == (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
    assert scale_label(0.01) == "1 cm" and scale_label(1.0) == "100 cm"


def test_occupied_verdicts_support_rule():
    # A perfect footprint stays retained from the first evaluable grid scale.
    assert occupied_verdicts(0.18, 10, 10, 0.0) == {0.01: "U", 0.02: "U", 0.05: "R", 0.1: "R"}
    # One grid cell of missing support keeps 5 cm but fails nothing finer.
    row = occupied_verdicts(0.18, 10, 9, STEP)
    assert row == {0.01: "U", 0.02: "U", 0.05: "R", 0.1: "R"}
    # Support further than s/2 loses the scale.
    row = occupied_verdicts(0.18, 10, 9, 0.075)
    assert row == {0.01: "U", 0.02: "U", 0.05: "L", 0.1: "L"}
    # No hits at all is lost at every evaluable scale.
    assert occupied_verdicts(0.18, 10, 0, np.inf)[0.05] == "L"
    # No observed cells cannot be scored.
    assert occupied_verdicts(0.18, 0, 0, np.inf) == {0.01: "U", 0.02: "U", 0.05: "U", 0.1: "U"}


def test_free_verdicts():
    row = free_verdicts(0.2, [])
    assert row == {0.01: "U", 0.02: "U", 0.05: "R", 0.1: "R", 0.2: "R"}
    # A measured component of 3 cm is spurious only at scales it reaches and
    # that the grid guarantees to evaluate.
    row = free_verdicts(0.2, [0.03])
    assert row == {0.01: "U", 0.02: "U", 0.05: "R", 0.1: "R", 0.2: "R"}
    row = free_verdicts(0.2, [0.06])
    assert row[0.05] == "S" and row[0.1] == "R"


def test_path_verdicts():
    assert hit_path_verdicts(0.33, 1, 0) == {s: "L" for s in SCALES if s <= 0.33}
    assert hit_path_verdicts(0.33, 2, 2) == {s: "R" for s in SCALES if s <= 0.33}
    row = clear_path_verdicts(0.1, 0, {0.05: 0.01, 0.1: -0.02})
    assert row == {0.05: "C", 0.1: "B"}
    assert clear_path_verdicts(0.1, 1, {0.05: 0.01}) == {0.05: "B"}


def test_rise_verdicts_localization_floor():
    assert rise_verdicts(0.177, None, 0.177) == {s: "U" for s in SCALES if s <= 0.177}
    row = rise_verdicts(0.177, 0.19, 0.177)
    assert row == {0.01: "U", 0.02: "U", 0.05: "U", 0.1: "R"}
    assert rise_verdicts(0.177, 0.237, 0.177)[0.1] == "L"
    # The flight row spans the coarse scales; a 1 m tolerance is s/2.
    assert rise_verdicts(1.973, 1.8, 1.973)[1.0] == "R"
    assert rise_verdicts(1.973, 1.4, 1.973)[1.0] == "L"


def test_patch_verdicts():
    row = patch_verdicts(0.13, 0.003, None)
    assert row == {0.01: "U", 0.02: "U", 0.05: "R", 0.1: "R"}
    row = patch_verdicts(0.13, 0.03, None)
    assert row[0.05] == "L" and row[0.1] == "R"
    # A seam jump reaching s loses the scale regardless of flatness.
    row = patch_verdicts(0.18, 0.001, 0.15)
    assert row[0.05] == "L" and row[0.1] == "L"


def test_mode_verdict():
    assert mode_verdict(["R", "R", "L"]) == "R"
    assert mode_verdict(["L", "L", "L"]) == "L"
    assert mode_verdict(["R", "L", "U"]) == "?"


def test_max_support_distance():
    grid = np.ones((4, 4), bool)
    y = np.zeros_like(grid, dtype=float)
    assert max_support_distance(y, grid) == 0.0
    y[1, 1] = np.nan
    assert max_support_distance(y, grid) == pytest.approx(STEP)
    # A miss in a corner with hits two cells away needs two grid steps.
    y[:, :] = np.nan
    y[2:, 2:] = 1.0
    assert max_support_distance(y, grid) == pytest.approx(2 * STEP)
    assert max_support_distance(y, np.zeros_like(grid, bool)) == 0.0
    all_miss = np.ones_like(grid, bool)
    assert max_support_distance(np.full(grid.shape, np.nan), all_miss) == np.inf


def test_false_component_extents():
    lo = np.array([0.3, 0.8, 0.3])
    hi = np.array([0.42, 0.92, 0.42])
    box = np.vstack((lo, hi))
    x, z = cells(lo, hi)
    empty = slab([9.9, 9.9, 9.9], [10.1, 10.1, 10.1])
    y, faces = column_probe(empty, x, z, lo[1], hi[1])
    assert false_component_extents(y, faces, box, empty) == []
    debris = slab([0.34, 0.85, 0.34], [0.4, 0.91, 0.4])
    y, faces = column_probe(debris, x, z, lo[1], hi[1])
    components = false_component_extents(y, faces, box, debris)
    assert len(components) == 1
    assert components[0]["kind"] == "debris"
    assert components[0]["extent"] == pytest.approx(0.06)
    anchored = slab([0.38, 0.85, 0.34], [0.8, 0.91, 0.4])
    y, faces = column_probe(anchored, x, z, lo[1], hi[1])
    components = false_component_extents(y, faces, box, anchored)
    assert components[0]["kind"] == "obstacle"
    assert components[0]["extent"] == pytest.approx(0.42)


def test_mesh_measurements_scale_rows():
    # Occupied floor of four columns; the surface survives only in column 0.
    x, z = np.meshgrid(0.00625 + STEP * np.arange(4), 0.00625 + STEP * np.arange(2))
    floor = slab([0.0, 0.4, 0.0], [STEP, 0.5, 0.025])
    debris = slab([0.13, 0.85, 0.13], [0.19, 0.91, 0.19])
    mesh = trimesh.util.concatenate([floor, debris])
    observed = np.ones(x.shape, bool)
    free_lo = np.array([0.1, 0.8, 0.1])
    free_hi = np.array([0.22, 0.92, 0.22])
    free_x, free_z = cells(free_lo, free_hi)
    probes = {
        "floor": dict(
            kind="occupied",
            size=0.05,
            x=x,
            z=z,
            observed=observed,
            observed_n=int(observed.sum()),
            low=0.3,
            high=0.6,
            box_low=0.4,
            box_high=0.5,
            columns=True,
        ),
        "air": dict(
            kind="free",
            size=0.12,
            box=np.vstack((free_lo, free_hi)),
            x=free_x,
            z=free_z,
            observed_n=int(free_x.size),
        ),
    }
    paths = {
        "floor-probe": dict(
            expected="hit",
            points=np.array([[0.00625, 1.0, 0.0125], [0.00625, 0.3, 0.0125]]),
            segments=1,
            size=0.7,
        ),
        "over-debris": dict(
            expected="clear",
            points=np.array([[0.1, 0.95, 0.16], [0.2, 0.95, 0.16]]),
            segments=1,
            size=0.1,
        ),
    }
    entry = mesh_measurements(probes, paths, None, None, mesh)
    assert entry["region:floor"]["hits"] == 2
    assert entry["region:floor"]["max_support_distance"] == pytest.approx(3 * STEP)
    assert entry["region:floor"]["row"] == {0.01: "U", 0.02: "U", 0.05: "L"}
    assert entry["path:floor-probe"]["row"] == {s: "R" for s in SCALES if s <= 0.7}
    free_row = entry["region:air"]["row"]
    assert free_row[0.05] == "S" and free_row[0.1] == "R"
    assert entry["path:over-debris"]["row"][0.05] == "C"
    assert entry["path:over-debris"]["row"][0.1] == "B"


def test_aggregate_and_matrix_render():
    def entry(letter):
        return {"row": {0.05: letter, 0.1: letter}, "hits": 1, "retention": 0.5}

    runs = {}
    for i in (1, 2, 3):
        fields = {}
        for file in FILES:
            fields[f"baseline/{file}"] = {"region:r": entry("R")}
            fields[f"production/{file}"] = {"region:r": entry("L")}
        runs[f"run-0{i}"] = fields
    base = aggregate(runs, FILES[1], "baseline")
    prod = aggregate(runs, FILES[1], "production")
    assert base["region:r"]["row"][0.05] == "R"
    assert prod["region:r"]["row"][0.1] == "L"
    scene_data = dict(
        n_runs=3,
        commits={},
        export_error={"run-01/baseline": 0.0},
        resources={},
        probes={"r": dict(kind="occupied", size=0.2, cells=5, columns=True)},
        paths={},
        features={FILES[1]: {"baseline": base, "production": prod}},
        limitations="",
    )
    assert feature_label("region:r") == "r"
    assert feature_kind("region:r", scene_data) == "occupied"
    lines = matrix_lines(FILES[1], scene_data["features"][FILES[1]], scene_data)
    data_rows = [line for line in lines if line.startswith("|r|")]
    assert len(data_rows) == 1 and "R/L" in data_rows[0] and "|0.2|" in data_rows[0]
    detail = detail_lines(scene_data)
    assert "|r|retention|0.5|0.5|" in detail


def test_matrix_note_row():
    base = {"region:v": {"row": {}, "note": "horizontal probe path; path row carries it"}}
    scene_data = dict(
        n_runs=1,
        commits={},
        export_error={},
        resources={},
        probes={"v": dict(kind="occupied", size=0.43, cells=19, columns=False)},
        paths={},
        features={FILES[1]: {"baseline": base, "production": base}},
        limitations="",
    )
    lines = matrix_lines(FILES[1], scene_data["features"][FILES[1]], scene_data)
    assert any("horizontal probe path" in line for line in lines)


def test_scene_for_mesh_matches_column_probe():
    floor = slab([0.0, 0.4, 0.0], [0.05, 0.5, 0.025])
    x = np.array([[0.025]])
    z = np.array([[0.0125]])
    y, _ = column_probe(floor, x, z, 0.3, 0.6)
    assert y[0, 0] == pytest.approx(0.5)
    scene = _scene_for_mesh(floor)
    assert scene is not None
