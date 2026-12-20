import numpy as np
import pytest
import trimesh

from gs_tiled_depth._simplification import topology
from gs_tiled_depth.mesh_simplification import _restore_collapses
from gs_tiled_depth.meshops import (
    _simplify_with_protected_faces,
    apply_pipeline,
    edge_topology_counts,
    simplify_mesh,
)
from gs_tiled_depth.tile_mesh import simplify_tile_mesh

PINCHED_TRIANGLES = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
NO_COLLAPSES = np.empty((0, 2), dtype=int)


def _tetrahedron_with_fins():
    """Six manifold faces; a pinched replacement adds one non-manifold edge."""
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, -1.0, 0.0],
            [1.5, -1.0, 0.0],
        ]
    )
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 2, 5], [2, 3, 5]])
    return vertices, faces


def _grid_with_hole(side=8, hole=(3, 5)):
    vertices = np.asarray(
        [(x, y, 0) for y in range(side + 1) for x in range(side + 1)],
        dtype=np.float64,
    )
    faces = []
    for y in range(side):
        for x in range(side):
            if hole[0] <= x < hole[1] and hole[0] <= y < hole[1]:
                continue
            lower_left = y * (side + 1) + x
            lower_right = lower_left + 1
            upper_left = lower_left + side + 1
            upper_right = upper_left + 1
            faces.extend(
                ((lower_left, lower_right, upper_right), (lower_left, upper_right, upper_left))
            )
    return trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)


def _pinching_simplify(vertices, faces):
    """Return the collapse that fakes fast_simplification would emit for a pinch."""

    def unsafe(*_args, **_kwargs):
        return vertices.copy(), PINCHED_TRIANGLES.copy(), NO_COLLAPSES.copy()

    return unsafe


def _boundary_coordinates(mesh):
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    pairs = edge_pairs(mesh)
    return vertices[np.unique(pairs)]


def edge_pairs(mesh):
    from gs_tiled_depth.mesh_topology import _boundary_edges

    return _boundary_edges(np.asarray(mesh.faces, dtype=np.int64))


@pytest.mark.parametrize("use_scratch", [False, True])
@pytest.mark.parametrize("offset", [0.0, 1e-9])
def test_protected_merge_keeps_distinct_nearby_edges(tmp_path, use_scratch, offset):
    # Two protected triangles share the first cell's diagonal. A separate
    # triangle has its own edge just above that diagonal.
    grid = _grid_with_hole(side=5, hole=(0, 0))
    nearby = np.array([[0, 0, offset], [1, 1, offset], [0, 0, 1]])
    mesh = trimesh.Trimesh(
        vertices=np.vstack((grid.vertices, nearby)),
        faces=np.vstack((grid.faces, np.arange(3) + len(grid.vertices))),
        process=False,
    )
    before = edge_topology_counts(mesh.faces, len(mesh.vertices))
    assert before["non_manifold_edges"] == 0
    rounded = mesh.copy()
    rounded.merge_vertices(digits_vertex=8)
    assert edge_topology_counts(rounded.faces, len(rounded.vertices))["non_manifold_edges"] == 1

    mask = np.arange(len(mesh.faces)) == 0
    mask[-1] = offset == 0
    protected = np.isin(mesh.faces, mesh.faces[mask]).any(axis=1)
    metrics = {}
    result = _simplify_with_protected_faces(
        mesh,
        {"target_face_ratio": 0.5},
        mask,
        scratch_dir=tmp_path if use_scratch else None,
        metrics=metrics,
    )
    assert metrics["kept_input"] is False
    assert len(result.faces) < len(mesh.faces)
    assert edge_topology_counts(result.faces, len(result.vertices)) == before
    actual = {tuple(t.ravel()) for t in result.triangles}
    assert all(tuple(t.ravel()) in actual for t in mesh.triangles[protected])
    assert tuple(nearby.ravel()) in actual


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_topology_distinguishes_shared_edges_from_reversed_duplicates(dtype):
    faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 0]], dtype=dtype)
    boundary, edges, non_manifold, duplicate = topology(faces[:2], 5)
    np.testing.assert_array_equal(boundary, [True, True, True, True, False])
    assert (edges, non_manifold, duplicate) == (4, 0, False)

    boundary, edges, non_manifold, duplicate = topology(faces, 5)
    np.testing.assert_array_equal(boundary, [True, True, False, True, False])
    assert (edges, non_manifold, duplicate) == (2, 1, True)


@pytest.mark.parametrize("face_count", [0, 60, 500])
def test_topology_matches_sorted_edge_and_face_counts(face_count):
    rng = np.random.default_rng(194)
    faces = np.array([rng.choice(30, 3, replace=False) for _ in range(face_count)], dtype=np.int64)
    faces = faces.reshape(-1, 3)
    pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    expected = np.zeros(31, dtype=bool)
    expected[unique[counts == 1]] = True

    boundary, edges, non_manifold, duplicate = topology(faces, 31)
    np.testing.assert_array_equal(boundary, expected)
    assert edges == np.count_nonzero(counts == 1)
    assert non_manifold == np.count_nonzero(counts >= 3)
    assert duplicate == (len(np.unique(np.sort(faces, axis=1), axis=0)) < face_count)


def test_final_simplification_rejects_nonmanifold_result(monkeypatch):
    import fast_simplification

    vertices, faces = _tetrahedron_with_fins()
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    before = edge_topology_counts(mesh.faces, len(mesh.vertices))
    assert before["non_manifold_edges"] == 0
    # Prove the fake result is unsafe without the guard.
    hazard = edge_topology_counts(PINCHED_TRIANGLES, len(vertices))
    assert hazard["non_manifold_edges"] > before["non_manifold_edges"]

    monkeypatch.setattr(fast_simplification, "simplify", _pinching_simplify(vertices, faces))
    metrics = {}
    result = simplify_mesh(
        mesh, {"target_face_count": 4, "preserve_border": False}, metrics=metrics
    )

    assert result is mesh
    assert metrics["kept_input"] is True
    assert metrics["applied_target_face_count"] is None
    assert metrics["output_faces"] == len(mesh.faces)
    assert metrics["retention"] == 1.0
    assert [attempt["rejected"] for attempt in metrics["attempts"]] == [
        "non-manifold edges",
        "non-manifold edges",
    ]


def test_restore_only_contractions_incident_to_pinched_edge():
    vertices = np.arange(27, dtype=float).reshape(-1, 3)
    faces = np.array([[0, 1, 2], [1, 0, 3], [5, 1, 4], [6, 7, 8], [6, 8, 2]])
    triangles = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [5, 6, 2]])
    # 5 -> 0 pinches edge (0,1). The unrelated 7 -> 6 should remain.
    points, result, restored = _restore_collapses(
        vertices,
        faces,
        vertices[[0, 1, 2, 3, 4, 6, 8]],
        triangles,
        np.array([[0, 5], [6, 7]]),
    )
    np.testing.assert_array_equal(points, vertices[[0, 1, 2, 3, 4, 5, 6, 8]])
    np.testing.assert_array_equal(result, [[0, 1, 2], [1, 0, 3], [5, 1, 4], [6, 7, 2]])
    assert restored == 1


@pytest.mark.parametrize("tile", [False, True])
def test_simplification_keeps_closed_components_free_of_duplicate_faces(tile):
    mesh = trimesh.util.concatenate(
        [
            trimesh.creation.icosphere(subdivisions=0).apply_translation([4 * i, 0, 0])
            for i in range(2)
        ]
    )

    if tile:
        vertices, faces = simplify_tile_mesh(mesh.vertices, mesh.faces, 0.1)
        simplified = trimesh.Trimesh(vertices, faces, process=False)
    else:
        metrics = {}
        simplified = simplify_mesh(mesh, {"target_face_count": 4}, metrics=metrics)
        assert len(metrics["attempts"]) == 1
        assert metrics["attempts"][0]["rejected"] is None

    assert 0 < len(simplified.faces) < len(mesh.faces)
    assert simplified.unique_faces().all()
    assert simplified.is_watertight
    assert simplified.volume > 0
    assert len(simplified.split()) == 2


def test_tile_simplification_preserves_seam_and_hole_edges():
    mesh = _grid_with_hole()

    def boundary_segments(surface):
        return {frozenset(map(tuple, segment)) for segment in surface.vertices[edge_pairs(surface)]}

    before = boundary_segments(mesh)
    vertices, faces = simplify_tile_mesh(mesh.vertices, mesh.faces, 0.5)

    assert len(faces) < len(mesh.faces)
    assert boundary_segments(trimesh.Trimesh(vertices, faces, process=False)) == before


def test_tile_simplification_discards_collapsed_faces_before_reduction():
    mesh = _grid_with_hole()
    collapsed = [[0, 0, 1], [1, 2, 2], [3, 4, 3], [5, 5, 5]]
    expected = simplify_tile_mesh(mesh.vertices, mesh.faces, 0.5)

    actual = simplify_tile_mesh(mesh.vertices, np.vstack((mesh.faces, collapsed)), 0.5)

    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize("count", [1, 4])
def test_tile_simplification_returns_empty_tile_when_all_faces_collapsed(count):
    vertices = np.eye(3)
    faces = [[0, 0, 1], [1, 2, 2], [0, 1, 0], [2, 2, 2]][:count]

    points, triangles = simplify_tile_mesh(vertices, faces, 0.5)

    assert points.shape == triangles.shape == (0, 3)


def test_tile_simplification_rejects_pinches_even_without_border_protection(monkeypatch):
    import fast_simplification

    vertices, faces = _tetrahedron_with_fins()
    monkeypatch.setattr(fast_simplification, "simplify", _pinching_simplify(vertices, faces))

    points, triangles = simplify_tile_mesh(vertices, faces, 0.5, preserve_border=False)

    np.testing.assert_array_equal(points, vertices)
    np.testing.assert_array_equal(triangles, faces)


@pytest.mark.parametrize(
    ("rejected_faces", "reason"),
    [
        (PINCHED_TRIANGLES, "non-manifold edges"),
        (np.empty((0, 3), dtype=int), "empty result"),
    ],
)
def test_final_simplification_falls_back_to_a_milder_target(monkeypatch, rejected_faces, reason):
    import fast_simplification

    boundary = [(np.cos(2 * np.pi * i / 16), np.sin(2 * np.pi * i / 16)) for i in range(16)]
    vertices = np.column_stack((np.asarray([*boundary, (0.0, 0.0)]), np.zeros(17)))
    faces = np.asarray([(16, index, (index + 1) % 16) for index in range(16)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    valid = np.asarray([[16, 0, 1], [16, 2, 3], [16, 4, 5]])

    def fake(*_args, target_count=None, **_kwargs):
        if target_count == 6:
            return vertices.copy(), rejected_faces.copy(), NO_COLLAPSES.copy()
        return vertices.copy(), valid.copy(), NO_COLLAPSES.copy()

    monkeypatch.setattr(fast_simplification, "simplify", fake)
    metrics = {}
    result = simplify_mesh(
        mesh, {"target_face_count": 6, "preserve_border": False}, metrics=metrics
    )

    np.testing.assert_array_equal(result.faces, valid)
    assert metrics["applied_target_face_count"] == 11
    assert metrics["kept_input"] is False
    assert metrics["attempts"][0]["rejected"] == reason
    assert metrics["attempts"][1]["rejected"] is None
    assert metrics["attempts"][1]["target_face_count"] == 11


def test_final_simplification_preserves_open_boundary_by_default():
    mesh = _grid_with_hole()
    before = edge_topology_counts(mesh.faces, len(mesh.vertices))
    before_points = _boundary_coordinates(mesh)

    simplified = simplify_mesh(mesh, {"target_face_ratio": 0.5})

    after = edge_topology_counts(simplified.faces, len(simplified.vertices))
    assert len(simplified.faces) < len(mesh.faces)
    assert after["boundary_edges"] == before["boundary_edges"]
    np.testing.assert_allclose(
        np.sort(_boundary_coordinates(simplified), axis=0),
        np.sort(before_points, axis=0),
        atol=1e-10,
    )


def test_final_simplification_without_border_preservation_still_reduces():
    mesh = _grid_with_hole()

    simplified = simplify_mesh(mesh, {"target_face_ratio": 0.5, "preserve_border": False})

    assert len(simplified.faces) < len(mesh.faces)


@pytest.mark.parametrize("file_backed", [False, True])
def test_bailout_returns_the_original_mesh_in_memory_and_scratch(
    tmp_path, file_backed, monkeypatch
):
    import fast_simplification

    vertices, faces = _tetrahedron_with_fins()
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    monkeypatch.setattr(fast_simplification, "simplify", _pinching_simplify(vertices, faces))
    metrics = {}

    if file_backed:
        result = simplify_mesh(
            mesh,
            {"target_face_count": 4, "preserve_border": False},
            scratch_dir=tmp_path,
            metrics=metrics,
        )
        np.testing.assert_array_equal(np.asarray(result.vertices, dtype=np.float64), vertices)
        np.testing.assert_array_equal(result.faces, faces)
        assert not list(tmp_path.glob(".simplification-input-*"))
    else:
        result = simplify_mesh(
            mesh,
            {"target_face_count": 4, "preserve_border": False},
            metrics=metrics,
        )
        assert result is mesh

    assert metrics["kept_input"] is True
    assert metrics["retention"] == 1.0


def test_scratch_guarded_output_matches_memory(tmp_path):
    mesh = _grid_with_hole()
    settings = {"target_face_ratio": 0.5}

    in_memory = simplify_mesh(mesh, settings)
    file_backed = simplify_mesh(mesh, settings, scratch_dir=tmp_path)

    np.testing.assert_array_equal(
        np.asarray(file_backed.vertices, dtype=np.float64),
        np.asarray(in_memory.vertices, dtype=np.float64),
    )
    np.testing.assert_array_equal(file_backed.faces, in_memory.faces)
    assert not list(tmp_path.glob(".simplification-input-*"))


def test_apply_pipeline_reports_simplification_stage_metrics():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    config = apply_pipeline_config()

    metrics = {}
    result = apply_pipeline(mesh, config, stage_metrics=metrics)

    report = metrics["simplification"]
    assert report["input_faces"] == len(mesh.faces)
    assert report["input_non_manifold_edges"] == 0
    assert report["preserve_border"] is True
    assert report["kept_input"] is False
    assert report["applied_target_face_count"] is not None
    assert 0.0 < report["retention"] < 1.0
    assert report["output_faces"] == len(result.faces)
    accepted = [attempt for attempt in report["attempts"] if attempt["rejected"] is None]
    assert len(accepted) == 1


def apply_pipeline_config():
    from pathlib import Path

    from gs_tiled_depth.config import load_config

    config = load_config(Path(__file__).parents[1] / "pipeline_config.outdoor.sample.yaml")
    stages = config["pipelines"]["mesh_postprocess"]
    for name in ("cleaning", "hole_filling", "smoothing"):
        stages[name]["enabled"] = False
    stages["simplification"].update({"enabled": True, "target_face_ratio": 0.5})
    stages["plane_flattening"]["stairs"] = False
    stages["plane_flattening"]["semantic"]["enabled"] = False
    return config


def test_unreachable_target_skips_protected_faces():
    mesh = _grid_with_hole(side=16)
    metrics = {}
    result = simplify_mesh(mesh, {"target_face_count": 4}, metrics=metrics)
    assert metrics["requested_target_face_count"] == 4
    assert metrics["attempts"][0]["target_face_count"] > 4
    assert len(metrics["attempts"]) == 1
    assert len(result.faces) < len(mesh.faces)
    np.testing.assert_array_equal(_boundary_coordinates(result), _boundary_coordinates(mesh))


@pytest.mark.parametrize("subdivisions, seed", [(0, 1), (1, 0)])
def test_restoration_preserves_each_closed_component(subdivisions, seed):
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    mesh = trimesh.util.concatenate([sphere, sphere.copy().apply_translation([4, 0, 0])])
    mesh.faces = np.random.default_rng(seed).permutation(mesh.faces)
    result = simplify_mesh(mesh, {"target_face_count": 4})
    parts = result.split(only_watertight=False)
    assert len(parts) == 2
    assert all(part.is_watertight and part.volume > 0 for part in parts)


def test_fully_protected_mesh_avoids_native_simplification(monkeypatch):
    import fast_simplification

    mesh = _grid_with_hole(side=2)
    monkeypatch.setattr(fast_simplification, "simplify", lambda *a, **kw: pytest.fail())
    metrics = {}
    result = simplify_mesh(mesh, {"target_face_count": 4}, metrics=metrics)
    assert result is mesh
    assert metrics["attempts"] == []
    assert metrics["kept_input"]
