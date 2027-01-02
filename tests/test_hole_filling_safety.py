import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from gs_tiled_depth.cli import main
from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_hole_filling import _hole_edge_count_table
from gs_tiled_depth.mesh_topology import _boundary_loops
from gs_tiled_depth.meshio import load_mesh, save_mesh
from gs_tiled_depth.meshops import (
    apply_pipeline,
    edge_topology_counts,
    fill_holes,
)
from gs_tiled_depth.plyio import read_gaussian_ply

PROJECT_ROOT = Path(__file__).parents[1]

_SETTINGS = {"max_boundary_edges": 32, "max_diameter": 2.0}


def _sample_config():
    config = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    pf = config["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf["stairs"] = False
    pf["semantic"]["enabled"] = False
    return config


def _sheet_with_interior_diagonals():
    """Quad sheet plus a closed tetrahedron so both loop diagonals hit count-2 edges.

    The sheet carries interior edge (0, 2) and the tetrahedron shares the other
    diagonal (1, 3), so whichever chord the ear clipping picks for the boundary
    loop [0, 1, 2, 3], the patch would place a fourth face on a count-2 edge.
    """
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.25, 0.25, 0.0],
            [0.6, 0.6, 0.5],
            [0.6, 0.6, -0.5],
        ]
    )
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [1, 3, 4], [1, 3, 5], [1, 4, 5], [3, 4, 5]])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _box_without_top():
    """Unit box whose two top-cap faces are removed, leaving a square 4-edge hole."""
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    vertices = np.asarray(box.vertices)
    faces = np.asarray(box.faces)
    keep = vertices[faces].mean(axis=1)[:, 2] < 0.4
    return trimesh.Trimesh(vertices=vertices, faces=faces[keep], process=False)


def _top_evidence(tolerance):
    """Gaussian surface points on the removed top plane of _box_without_top."""
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    top = np.unique(np.asarray(box.vertices)[np.asarray(box.vertices)[:, 2] > 0], axis=0)
    positions = np.vstack((top, (top + np.roll(top, -1, axis=0)) / 2.0))
    return {"positions": positions.astype(np.float32), "tolerance": tolerance}


def _write_gaussian_ply(path, values):
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(values)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float opacity\nproperty float scale_0\nproperty float scale_1\n"
        "property float scale_2\nproperty float rot_0\nproperty float rot_1\n"
        "property float rot_2\nproperty float rot_3\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(values.astype("<f4").tobytes())


@pytest.mark.parametrize("third_face", [[1, 2, 4], [1, 2, 1]])
def test_hole_edge_counts_include_each_incident_face_once(third_face):
    faces = np.array([[0, 1, 2], [2, 1, 3], third_face], dtype=np.int64)
    keys, counts = _hole_edge_count_table(faces)
    # The degenerate face traverses (1, 2) twice but contributes only one incident face.
    expected = {(0, 1): 1, (0, 2): 1, (1, 2): 3, (1, 3): 1, (2, 3): 1}
    if third_face[2] == 4:
        expected.update({(1, 4): 1, (2, 4): 1})
    edges = [(int(key) >> 32, int(key) & 0xFFFFFFFF) for key in keys]
    assert edges == sorted(set(edges))
    assert {
        edge: n for edge, n in zip(edges, counts, strict=True) if edge[0] != edge[1]
    } == expected


def test_fill_holes_rejects_a_patch_that_would_create_nonmanifold_edges():
    mesh = _sheet_with_interior_diagonals()
    before = edge_topology_counts(mesh.faces, len(mesh.vertices))
    assert before == {"boundary_edges": 4, "non_manifold_edges": 0}
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"non_manifold_edges": 1}
    assert metrics["accepted"]["loops"] == 0
    record = metrics["fills"][0]
    assert record["accepted"] is False
    assert record["reason"] == "non_manifold_edges"
    assert record["edges"] == 4
    assert record["triangles"] == 2
    assert np.allclose(record["center"], [0.5625, 0.3125, 0.0])
    assert edge_topology_counts(result.faces, len(result.vertices)) == before


def test_fill_holes_rejects_a_duplicate_isolated_triangle():
    mesh = trimesh.Trimesh(
        vertices=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.asarray([[0, 1, 2]]),
        process=False,
    )
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"duplicate_faces": 1}
    assert metrics["fills"][0]["reason"] == "duplicate_faces"


def test_fill_holes_rejects_self_intersecting_boundary_with_nonzero_signed_area():
    # The two lobes of this bow tie have unequal areas, so an area check alone passes.
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0, 0], [0.5, 0.5, -1]],
        faces=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        process=False,
    )
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"self_intersecting": 1}


def test_fill_holes_does_not_cover_a_flat_fan_with_a_second_sheet():
    # Neither diagonal is present, so duplicate-face and edge-count checks alone pass.
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0]],
        faces=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        process=False,
    )
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, metrics=metrics)
    assert result is mesh
    assert metrics["boundary_loops"] == 1
    assert metrics["accepted"]["loops"] == 0
    assert metrics["rejected"] == {"overlapping_surface": 1}
    assert len(result.faces) == 4


def test_fill_holes_rejects_slightly_curved_open_sheet_with_evidence():
    # A 1 mm center bump on a 10 cm x 10 cm sheet tilts normals by ~1.1 deg,
    # bypassing an anti-parallel tolerance of 1e-6 while Gaussian evidence sits on the sheet.
    mesh = trimesh.Trimesh(
        vertices=[
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.1, 0.1, 0.0],
            [0.0, 0.1, 0.0],
            [0.05, 0.05, 0.001],
        ],
        faces=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        process=False,
    )
    grid = np.linspace(0.0, 0.1, 9)
    positions = np.asarray(
        [
            (x, y, 0.001 * (1.0 - max(abs(x - 0.05), abs(y - 0.05)) / 0.05))
            for y in grid
            for x in grid
        ],
        dtype=np.float32,
    )
    evidence = {"positions": positions, "tolerance": 0.05}
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, evidence=evidence, metrics=metrics)
    assert result is mesh
    assert metrics["boundary_loops"] == 1
    assert metrics["accepted"]["loops"] == 0
    assert metrics["rejected"] == {"overlapping_surface": 1}
    assert len(result.faces) == 4


def test_fill_holes_rejects_bent_saddle_open_sheet_with_evidence():
    # Opposing bends produce a small net patch normal compared to individual triangle areas
    # and strongly non-parallel rim face normals, yet the patch folds directly back over the sheet.
    vertices = np.asarray(
        [
            [-0.05, -0.05, 0.05],
            [0.0, -0.05, 0.0],
            [0.05, -0.05, 0.05],
            [0.05, 0.05, -0.05],
            [0.0, 0.05, 0.0],
            [-0.05, 0.05, -0.05],
            [0.0, 0.0, 0.0],
        ]
    )
    faces = np.asarray([[i, (i + 1) % 6, 6] for i in range(6)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    samples = []
    for face in faces:
        a, b, c = vertices[face]
        for u in (0.2, 0.4, 0.6):
            for v in (0.2, 0.4, 0.6):
                if u + v < 1.0:
                    samples.append(a + u * (b - a) + v * (c - a))
    evidence = {"positions": np.asarray(samples, dtype=np.float32), "tolerance": 0.05}
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, evidence=evidence, metrics=metrics)
    assert result is mesh
    assert metrics["boundary_loops"] == 1
    assert metrics["accepted"]["loops"] == 0
    assert metrics["rejected"] == {"overlapping_surface": 1}
    assert len(result.faces) == 6


def test_fill_holes_rejects_open_sheet_with_local_boundary_noise():
    # One rim triangle is tilted steeply (noise), so an all-faces check would fail,
    # while the length-weighted rim-to-patch normal dot product still indicates back-capping.
    mesh = trimesh.Trimesh(
        vertices=[
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.1, 0.1, 0.0],
            [0.0, 0.1, 0.0],
            [0.05, 0.02, 0.03],
        ],
        faces=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        process=False,
    )
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, metrics=metrics)
    assert result is mesh
    assert metrics["boundary_loops"] == 1
    assert metrics["accepted"]["loops"] == 0
    assert metrics["rejected"] == {"overlapping_surface": 1}
    assert len(result.faces) == 4


def _grid_with_center_hole(half_width, curvature):
    points = np.linspace(-half_width, half_width, 4)
    vertices = np.asarray(
        [[x, y, curvature * (x * x + y * y)] for y in points for x in points], dtype=np.float64
    )
    faces = []
    for row in range(3):
        for col in range(3):
            if row == 1 and col == 1:
                continue
            i0 = row * 4 + col
            i1 = i0 + 1
            i2 = i1 + 4
            i3 = i0 + 4
            faces.append([i0, i1, i2])
            faces.append([i0, i2, i3])
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)


def test_fill_holes_fills_legitimate_hole_on_curved_surface_with_evidence():
    mesh = _grid_with_center_hole(half_width=0.15, curvature=0.5)
    grid = np.linspace(-0.04, 0.04, 5)
    positions = np.asarray(
        [(x, y, 0.5 * (x * x + y * y)) for y in grid for x in grid], dtype=np.float32
    )
    evidence = {"positions": positions, "tolerance": 0.05}
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, evidence=evidence, metrics=metrics)
    assert result is not mesh
    assert metrics["boundary_loops"] == 2
    assert metrics["accepted"]["loops"] == 1
    assert metrics["accepted"]["triangles"] == 2
    assert "overlapping_surface" not in metrics["rejected"]
    assert metrics["rejected"] == {"non_manifold_edges": 1}
    assert len(result.faces) == len(mesh.faces) + 2


@pytest.mark.parametrize(
    ("half_width", "geometry_diameter", "should_fill"),
    [(0.03, None, False), (0.03, 0.0, False), (0.06, 0.04, False), (0.03, 0.04, True)],
)
def test_fill_holes_geometry_requires_opt_in_and_small_diameter(
    half_width, geometry_diameter, should_fill
):
    mesh = _grid_with_center_hole(half_width=half_width, curvature=0.0)
    settings = {**_SETTINGS, "max_diameter": 0.1}
    if geometry_diameter is not None:
        settings["geometric_fill_max_diameter"] = geometry_diameter
    # A single point on the rim cannot support a patch via Gaussian evidence.
    evidence = {"positions": np.array([[0.01, 0.01, 0.0]], dtype=np.float32), "tolerance": 0.04}
    metrics = {}
    result = fill_holes(mesh, settings, evidence=evidence, metrics=metrics)
    expected_delta = 2 if should_fill else 0
    assert len(result.faces) == len(mesh.faces) + expected_delta
    assert metrics["accepted"]["loops"] == int(should_fill)
    topology = edge_topology_counts(result.faces, len(result.vertices))
    assert topology["boundary_edges"] == 16 - 4 * int(should_fill)
    assert topology["non_manifold_edges"] == 0
    if should_fill:
        assert metrics["accepted_by_geometry"] == {
            "loops": 1,
            "triangles": 2,
            "area": pytest.approx(0.0004),
        }
        (accepted,) = [record for record in metrics["fills"] if record["accepted"]]
        assert accepted["method"] == "geometry"
    else:
        assert metrics["rejected"]["no_surface_evidence"] == 1


@pytest.mark.parametrize("offset_x", [0.0, 262144.0])
def test_fill_holes_accepts_exact_evidence_with_perpendicular_offset(offset_x):
    side = 3.0 / 64.0
    mesh = _box_without_top()
    # Rotate opening from +Z to +X, scale to side, shift opening plane to x=offset_x.
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0])
    mesh.apply_transform(rot)
    mesh.apply_scale(side)
    mesh.apply_translation([offset_x - 0.5 * side, 0.0, 0.0])
    positions = np.asarray(
        [
            [offset_x, -1.0 / 128.0, -1.0 / 128.0],
            [offset_x, -1.0 / 128.0, 1.0 / 128.0],
            [offset_x, 1.0 / 128.0, -1.0 / 128.0],
            [offset_x, 1.0 / 128.0, 1.0 / 128.0],
        ],
        dtype=np.float32,
    )
    settings = {
        "max_boundary_edges": 32,
        "max_diameter": 0.1,
        "geometric_fill_max_diameter": 0.04,
    }
    evidence = {"positions": positions, "tolerance": 0.02}
    metrics = {}
    result = fill_holes(mesh, settings, evidence=evidence, metrics=metrics)
    assert result is not mesh
    assert result.is_watertight
    assert metrics["accepted"]["loops"] == 1
    assert metrics["accepted"]["triangles"] == 2
    assert metrics["fills"][0]["unsupported_centroids"] == 0


def test_fill_holes_builds_evidence_tree_lazily(monkeypatch):
    from scipy.spatial import cKDTree as real_ckdtree

    build_count = 0

    def counting_tree(data, *args, **kwargs):
        nonlocal build_count
        build_count += 1
        return real_ckdtree(data, *args, **kwargs)

    monkeypatch.setattr("gs_tiled_depth.mesh_hole_filling.cKDTree", counting_tree)

    # All candidates fail pre-query duplicate guard -> zero tree builds.
    triangle = trimesh.Trimesh(
        vertices=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.asarray([[0, 1, 2]]),
        process=False,
    )
    nonempty = {"positions": np.array([[0.25, 0.25, 0.0]], dtype=np.float32), "tolerance": 0.5}
    metrics = {}
    result = fill_holes(triangle, _SETTINGS, evidence=nonempty, metrics=metrics)
    assert result is triangle
    assert metrics["rejected"] == {"duplicate_faces": 1}
    assert build_count == 0

    # Multiple queried loops -> exactly one tree build.
    box_a = _box_without_top()
    box_b = _box_without_top()
    box_b.apply_translation([5.0, 0.0, 0.0])
    combined = trimesh.util.concatenate([box_a, box_b])
    ev_a = _top_evidence(0.6)["positions"]
    ev_b = ev_a + np.asarray([5.0, 0.0, 0.0], dtype=np.float32)
    evidence = {"positions": np.vstack((ev_a, ev_b)), "tolerance": 0.6}
    metrics = {}
    filled = fill_holes(combined, _SETTINGS, evidence=evidence, metrics=metrics)
    assert filled is not combined
    assert metrics["accepted"]["loops"] == 2
    assert build_count == 1

    # Absent evidence skips tree build and fills; empty evidence queries and rejects.
    build_count = 0
    metrics = {}
    absent_res = fill_holes(box_a, _SETTINGS, evidence=None, metrics=metrics)
    assert absent_res.is_watertight
    assert metrics["accepted"]["loops"] == 1
    assert build_count == 0

    build_count = 0
    empty_ev = {"positions": np.empty((0, 3), dtype=np.float32), "tolerance": 1.0}
    metrics = {}
    empty_res = fill_holes(box_a, _SETTINGS, evidence=empty_ev, metrics=metrics)
    assert empty_res is box_a
    assert metrics["rejected"] == {"no_surface_evidence": 1}
    assert build_count == 1


def test_fill_holes_geometry_rejects_sharp_open_rim():
    mesh = _box_without_top()
    mesh.apply_scale(0.02)
    settings = {**_SETTINGS, "max_diameter": 0.1, "geometric_fill_max_diameter": 0.04}
    evidence = {"positions": np.array([[0.01, 0.01, 0.01]], dtype=np.float32), "tolerance": 0.04}
    metrics = {}
    result = fill_holes(mesh, settings, evidence=evidence, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"no_surface_evidence": 1}
    assert metrics["accepted_by_geometry"]["loops"] == 0


def test_fill_holes_records_cap_rejected_loops_with_locations():
    mesh = _box_without_top()
    settings = {"max_boundary_edges": 32, "max_diameter": 0.1}
    metrics = {}
    result = fill_holes(mesh, settings, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"max_diameter": 1}
    record = metrics["fills"][0]
    assert record["reason"] == "max_diameter"
    assert record["area"] is None
    assert record["diameter"] == pytest.approx(np.sqrt(2))
    assert record["unsupported_centroids"] is None
    assert record["bounds"] == [[-0.5, -0.5, 0.5], [0.5, 0.5, 0.5]]
    settings = {"max_boundary_edges": 3, "max_diameter": 2.0}
    metrics = {}
    result = fill_holes(mesh, settings, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"max_boundary_edges": 1}


def test_fill_holes_evidence_guard_preserves_supported_holes_and_skips_ambiguous_ones():
    mesh = _box_without_top()
    metrics = {}
    supported = fill_holes(mesh, _SETTINGS, evidence=_top_evidence(0.6), metrics=metrics)
    assert supported is not mesh
    assert supported.is_watertight
    assert metrics["fills"][0]["unsupported_centroids"] == 0
    assert metrics["fills"][0]["centroid_distance_max"] == pytest.approx(np.sqrt(2) / 6)
    far = _top_evidence(0.6)
    far["positions"] = far["positions"] + np.asarray([10.0, 0.0, 0.0])
    metrics = {}
    rejected = fill_holes(mesh, _SETTINGS, evidence=far, metrics=metrics)
    assert rejected is mesh
    assert metrics["rejected"] == {"no_surface_evidence": 1}
    assert metrics["fills"][0]["evidence_distance_min"] > 8.0


def test_fill_holes_rejects_evidence_only_at_one_boundary_vertex():
    mesh = _box_without_top()
    mesh.apply_scale(0.06)
    # Both triangle centroids are within tolerance, but the interior has no support.
    evidence = {"positions": np.array([[0.03, 0.03, 0.03]], dtype=np.float32), "tolerance": 0.1}
    metrics = {}
    settings = {"max_boundary_edges": 32, "max_diameter": 0.1}
    result = fill_holes(mesh, settings, evidence=evidence, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"no_surface_evidence": 1}


def test_fill_holes_rejects_float32_rim_point_rounded_towards_centroid():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0.05, 0], [0.06, 0.05, 0], [0.03, 0.07, 0], [0.03, 0.06, -0.05]],
        faces=[[0, 1, 3], [1, 2, 3], [2, 0, 3]],
        process=False,
    )
    positions = np.array([[0.03, 0.05, 0]], dtype=np.float32)
    assert float(positions[0, 1]) > 0.05
    metrics = {}
    evidence = {"positions": positions, "tolerance": 0.1}
    result = fill_holes(mesh, _SETTINGS, evidence=evidence, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"no_surface_evidence": 1}
    record = metrics["fills"][0]
    assert record["evidence_tolerance"] == 0.1
    assert record["unsupported_centroids"] == 1
    assert record["centroid_distance_max"] == pytest.approx(0.02 / 3)


def test_fill_holes_empty_evidence_rejects_every_loop():
    mesh = _box_without_top()
    evidence = {"positions": np.empty((0, 3), dtype=np.float32), "tolerance": 1.0}
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, evidence=evidence, metrics=metrics)
    assert result is mesh
    assert metrics["rejected"] == {"no_surface_evidence": 1}
    assert metrics["fills"][0]["centroid_distance_max"] is None
    assert metrics["fills"][0]["unsupported_centroids"] == 2
    json.dumps(metrics, allow_nan=False)


def test_fill_holes_without_evidence_keeps_filling():
    mesh = _box_without_top()
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, metrics=metrics)
    assert result is not mesh
    assert result.is_watertight
    assert metrics["accepted"] == {"loops": 1, "triangles": 2, "area": pytest.approx(1.0)}
    assert metrics["rejected"] == {}
    assert metrics["boundary_loops"] == 1


def test_fill_holes_rejects_second_patch_through_incremental_edge_counts(monkeypatch):
    """Overlapping boundary loops collide only through accepted-patch bookkeeping.

    _boundary_loops never yields vertex-sharing loops, so feed two identical
    loops to exercise the accepted-patch side table: the first patch closes the
    tetrahedron, the second would place a third face on its rim edges.
    """
    mesh = trimesh.Trimesh(
        vertices=np.asarray(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, -1.0, -1.0]]
        ),
        faces=np.asarray([[0, 1, 3], [0, 2, 3], [1, 2, 3]]),
        process=False,
    )
    assert edge_topology_counts(mesh.faces, len(mesh.vertices)) == {
        "boundary_edges": 3,
        "non_manifold_edges": 0,
    }
    monkeypatch.setattr(
        "gs_tiled_depth.mesh_hole_filling._boundary_loops",
        lambda faces, boundary_faces: [[0, 1, 2], [0, 1, 2]],
    )
    metrics = {}
    result = fill_holes(mesh, _SETTINGS, metrics=metrics)
    assert [record["accepted"] for record in metrics["fills"]] == [True, False]
    assert metrics["fills"][1]["reason"] == "non_manifold_edges"
    assert edge_topology_counts(result.faces, len(result.vertices)) == {
        "boundary_edges": 0,
        "non_manifold_edges": 0,
    }


def test_apply_pipeline_records_hole_filling_metrics_in_the_source_frame():
    config = _sample_config()
    postprocess = config["pipelines"]["mesh_postprocess"]
    postprocess["cleaning"]["enabled"] = False
    postprocess["hole_filling"] = {"enabled": True, "max_boundary_edges": 32, "max_diameter": 2.0}
    postprocess["smoothing"]["enabled"] = False
    postprocess["simplification"]["enabled"] = False
    for key in ("floor", "walls", "ceiling", "merge"):
        postprocess["plane_flattening"][key] = False
    mesh = _box_without_top()
    source_origin = np.asarray([10.0, 20.0, 30.0])
    stage_metrics: dict = {}
    result = apply_pipeline(
        mesh,
        config,
        stage_metrics=stage_metrics,
        source_origin=source_origin,
    )
    metrics = stage_metrics["hole_filling"]
    assert metrics["accepted"]["loops"] == 1
    record = metrics["fills"][0]
    assert record["center"] == pytest.approx([10.0, 20.0, 30.5])
    for corner, expected in zip(
        record["bounds"],
        ([9.5, 19.5, 30.5], [10.5, 20.5, 30.5]),
        strict=True,
    ):
        assert corner == pytest.approx(expected)
    assert result.is_watertight


def test_boundary_loops_feed_the_fill_pipeline():
    mesh = _box_without_top()
    loops = _boundary_loops(mesh.faces)
    assert len(loops) == 1
    assert len(loops[0]) == 4


def test_cli_fill_holes_applies_source_evidence(tmp_path):
    config = _sample_config()
    config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"] = 0.05
    config["pipelines"]["mesh_postprocess"]["hole_filling"] = {
        "enabled": True,
        "max_boundary_edges": 32,
        "max_diameter": 2.0,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    mesh = _box_without_top()
    source = tmp_path / "box.ply"
    save_mesh(mesh, source, config)
    grid = np.linspace(-0.5, 0.5, 12)
    positions = np.asarray([(x, y, 0.5) for y in grid for x in grid], dtype=np.float32)
    values = np.zeros((len(positions), 11), dtype=np.float32)
    values[:, :3] = positions
    values[:, 3] = 1.0
    ply_path = tmp_path / "cloud.ply"
    _write_gaussian_ply(ply_path, values)
    assert read_gaussian_ply(ply_path).count == len(positions)
    output = tmp_path / "filled.ply"
    assert (
        main(
            [
                "fill-holes",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(output),
                "--source",
                str(ply_path),
            ]
        )
        == 0
    )
    assert load_mesh(output).is_watertight

    far_values = values.copy()
    far_values[:, 0] += 100.0
    far_path = tmp_path / "far.ply"
    _write_gaussian_ply(far_path, far_values)
    far_output = tmp_path / "far-filled.ply"
    assert (
        main(
            [
                "fill-holes",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(far_output),
                "--source",
                str(far_path),
            ]
        )
        == 0
    )
    unfilled = load_mesh(far_output)
    assert np.array_equal(np.asarray(unfilled.faces), np.asarray(mesh.faces))


def test_cli_fill_holes_without_source_still_rejects_duplicates(tmp_path):
    config = _sample_config()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    mesh = trimesh.Trimesh(
        vertices=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.asarray([[0, 1, 2]]),
        process=False,
    )
    source = tmp_path / "triangle.ply"
    save_mesh(mesh, source, config)
    output = tmp_path / "filled.ply"
    assert (
        main(["fill-holes", str(source), "--config", str(config_path), "--output", str(output)])
        == 0
    )
    result = load_mesh(output)
    assert np.array_equal(np.asarray(result.faces), np.asarray(mesh.faces))
