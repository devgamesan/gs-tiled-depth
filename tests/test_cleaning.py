from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from gs_tiled_depth import mesh_cleaning
from gs_tiled_depth.cli import main
from gs_tiled_depth.mesh_topology import _face_adjacency_pairs, _unique_face_keep_mask
from gs_tiled_depth.meshops import clean_mesh


def _reference_clean_mesh(mesh: trimesh.Trimesh, settings: dict) -> trimesh.Trimesh:
    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices)
    keep = _unique_face_keep_mask(faces, len(vertices))
    areas = trimesh.triangles.area(vertices[faces])
    keep &= areas > 0
    if float(settings["min_triangle_area"]) > 0:
        keep &= areas >= float(settings["min_triangle_area"])
    filtered = faces[keep]
    min_comp = float(settings["min_component_area"])
    if min_comp > 0 and len(filtered):
        adj = _face_adjacency_pairs(filtered, len(vertices), include_nonmanifold=True)
        rows = np.concatenate((adj[:, 0], adj[:, 1]))
        cols = np.concatenate((adj[:, 1], adj[:, 0]))
        graph = coo_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
            shape=(len(filtered), len(filtered)),
        ).tocsr()
        n_comp, labels = connected_components(graph, directed=False)
        comp_areas = np.bincount(
            labels, weights=trimesh.triangles.area(vertices[filtered]), minlength=n_comp
        )
        filtered = filtered[comp_areas[labels] >= min_comp]
    if not len(filtered):
        raise ValueError("cleaning removed all faces")
    ref = np.zeros(len(vertices), dtype=bool)
    ref[filtered] = True
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[ref] = np.arange(np.count_nonzero(ref), dtype=np.int64)
    return trimesh.Trimesh(vertices=vertices[ref], faces=remap[filtered], process=False)


def test_cleaning_equivalence_with_reference_sparse_graph():
    vertices = np.asarray(
        [
            # Large component with a non-manifold edge (0, 1) and a duplicate face
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.5],
            # Degenerate collinear vertex
            [2.0, 0.0, 0.0],
            # Small isolated component below threshold
            [10.0, 0.0, 0.0],
            [10.2, 0.0, 0.0],
            [10.0, 0.2, 0.0],
            # Two faces connected only across a welded seam (vertex 9-10)
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 0.6, 0.0],
            [5.0, -0.6, 0.0],
            # Tiny sliver triangle below min_triangle_area
            [20.0, 0.0, 0.0],
            [21.0, 0.0, 0.0],
            [20.0, 1e-4, 0.0],
            # Unused vertex
            [99.0, 99.0, 99.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 1, 2],
            [2, 0, 1],  # duplicate of face 0 (rotated)
            [1, 0, 3],
            [0, 1, 5],  # degenerate collinear
            [1, 0, 4],  # third face on non-manifold edge (0, 1)
            [6, 7, 8],  # small component (area 0.02)
            [9, 10, 11],  # seam pair A (area 0.3)
            [10, 9, 12],  # seam pair B (area 0.3, total 0.6)
            [13, 14, 15],  # tiny triangle (area 5e-5)
            [0, 2, 1],  # duplicate of face 0 (reversed winding)
            [0, 0, 1],  # repeated vertex degenerate
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    settings = {"min_triangle_area": 1e-3, "min_component_area": 0.55}

    actual = clean_mesh(mesh, settings)
    expected = _reference_clean_mesh(mesh, settings)

    assert actual.faces.dtype == np.int64
    np.testing.assert_array_equal(actual.vertices, expected.vertices)
    np.testing.assert_array_equal(actual.faces, expected.faces)
    # First occurrence of [0, 1, 2] must win over [2, 0, 1] and [0, 2, 1].
    np.testing.assert_array_equal(actual.faces[0], [0, 1, 2])


def test_cleaning_equivalence_chain_of_nonmanifold_components():
    # Two separate sheets sharing a 4-face non-manifold edge chain.
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.4, 0.0],
            [0.0, -0.4, 0.0],
            [0.0, 0.0, 0.4],
            [0.0, 0.0, -0.4],
            [0.0, 0.4, 0.4],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4],
            [1, 0, 5],
            [1, 2, 6],
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    settings = {"min_triangle_area": 0.0, "min_component_area": 0.85}

    actual = clean_mesh(mesh, settings)
    expected = _reference_clean_mesh(mesh, settings)

    assert actual.faces.dtype == np.int64
    np.testing.assert_array_equal(actual.vertices, expected.vertices)
    np.testing.assert_array_equal(actual.faces, expected.faces)


def test_cleaning_connects_all_faces_sharing_a_nonmanifold_edge():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 0.5, 0], [0, -0.5, 0], [0, 0, 0.5]],
        faces=[[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        process=False,
    )

    # All three faces must contribute to reach the threshold exactly.
    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.75})

    np.testing.assert_array_equal(cleaned.triangles, mesh.triangles)


def test_cleaning_keeps_vertex_only_contacts_separate():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -0.5, 0]],
        faces=[[0, 1, 2], [0, 3, 4]],
        process=False,
    )

    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.5})

    np.testing.assert_array_equal(cleaned.triangles, mesh.triangles[:1])


def test_cleaning_compacts_component_area_batches_and_preserves_order(monkeypatch):
    batch_size = 2
    monkeypatch.setattr(mesh_cleaning, "_FACE_BATCH_SIZE", batch_size)

    vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    faces = []
    for index in range(25):
        vertices.append([0.0, float(index + 1), 0.0])
        faces.append([0, 1, len(vertices) - 1])
    for face_count in (2, 3):
        start = len(vertices)
        vertices.extend([[4, 0, 0], [5, 0, 0]])
        for index in range(face_count):
            height = (1, -1, 2)[index]
            vertices.append([4, height, 0])
            third_vertex = len(vertices) - 1
            faces.append(
                [start, start + 1, third_vertex] if index == 0 else [start + 1, start, third_vertex]
            )
    for _ in range(80):
        start = len(vertices)
        vertices.extend([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        faces.append([start, start + 1, start + 2])

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    original_bincount = np.bincount
    minlength_values = []

    def recording_bincount(values, *, weights=None, minlength=0):
        minlength_values.append(minlength)
        return original_bincount(values, weights=weights, minlength=minlength)

    monkeypatch.setattr(mesh_cleaning.np, "bincount", recording_bincount)
    settings = {"min_triangle_area": 0.0, "min_component_area": 1.0}

    cleaned = clean_mesh(mesh, settings)
    assert len(minlength_values) == (len(mesh.faces) + batch_size - 1) // batch_size
    assert max(minlength_values) <= batch_size
    minlength_values.clear()
    expected = _reference_clean_mesh(mesh, settings)

    np.testing.assert_array_equal(cleaned.vertices, expected.vertices)
    np.testing.assert_array_equal(cleaned.faces, expected.faces)
    assert len(cleaned.faces) == 30


def test_cleaning_zero_threshold_preserves_thin_faces_and_removes_collinear_faces():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1e-9, 0], [2, 0, 0]],
        faces=[[0, 1, 2], [0, 1, 3]],
        process=False,
    )

    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.0})

    np.testing.assert_array_equal(cleaned.triangles, mesh.triangles[:1])


@pytest.mark.parametrize("threshold", ["min_triangle_area", "min_component_area"])
def test_cleaning_reports_when_threshold_removes_all_faces(threshold):
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )
    settings = {"min_triangle_area": 0.0, "min_component_area": 0.0}
    settings[threshold] = 1.0

    with pytest.raises(ValueError, match="removed all faces"):
        clean_mesh(mesh, settings)


@pytest.mark.parametrize("extension", ["ply", "obj", "usdc"])
def test_clean_cli_preserves_existing_output_when_all_faces_are_removed(
    tmp_path, extension, capsys
):
    source = tmp_path / "small.ply"
    trimesh.creation.box(extents=[0.1] * 3).export(source)
    config = Path(__file__).parents[1] / "pipeline_config.indoor.sample.yaml"
    output = tmp_path / f"existing.{extension}"
    output.write_bytes(b"original")
    result = main(
        ["clean", str(source), "--config", str(config), "--output", str(output), "--overwrite"]
    )

    assert result == 2
    assert "removed all faces" in capsys.readouterr().err
    assert output.read_bytes() == b"original"


def test_clean_mesh_consume_input_matches_and_releases_source():
    settings = {"min_triangle_area": 0.0, "min_component_area": 0.5}
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [10, 0, 0], [10.1, 0, 0], [10, 0.1, 0]]
    faces = [[0, 1, 2], [3, 4, 5]]
    ref_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    consumed_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    ref = clean_mesh(ref_mesh, settings, consume_input=False)
    got = clean_mesh(consumed_mesh, settings, consume_input=True)

    np.testing.assert_array_equal(got.vertices, ref.vertices)
    np.testing.assert_array_equal(got.faces, ref.faces)
    assert len(ref_mesh.faces) == 2
    assert len(ref_mesh.vertices) == 6
    assert len(consumed_mesh.faces) == 0
    assert len(consumed_mesh.vertices) == 0

    # No-op early return must leave input intact even when consume_input=True.
    keep_mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [2, 0, 0], [0, 2, 0]], faces=[[0, 1, 2]], process=False
    )
    kept = clean_mesh(
        keep_mesh, {"min_triangle_area": 0.0, "min_component_area": 0.0}, consume_input=True
    )
    assert kept is keep_mesh
    assert len(keep_mesh.faces) == 1
    assert len(keep_mesh.vertices) == 3
