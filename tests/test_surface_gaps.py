import numpy as np
import pytest

from gs_tiled_depth.meshops import edge_topology_counts
from gs_tiled_depth.surface_gaps import fill_observed_gaps


def _ring(axis=2, size=0.1):
    # Use samples of the removed mesh surface as geometric evidence.
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    xy = np.vstack((square, square * size / 2))
    vertices = np.insert(xy, axis, 2.5, axis=1)
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, i + 4], [i + 4, j, j + 4]])
    faces = np.asarray(faces)
    region = (np.arange(len(faces)), np.eye(3)[axis], -2.5)
    evidence = dict(positions=vertices[4:].mean(axis=0, keepdims=True), tolerance=0.1)
    return vertices, faces, [region], evidence


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("reverse", [True, False])
def test_fill_observed_interior_gap_in_any_orientation(axis, reverse):
    vertices, faces, regions, evidence = _ring(axis)
    if reverse:
        faces = faces[:, ::-1]
    result, metrics = fill_observed_gaps(vertices, faces, regions, 0.05, evidence)
    np.testing.assert_array_equal(result[: len(faces)], faces)
    assert metrics["filled_faces"] == 2
    assert metrics["filled_area"] == pytest.approx(0.01)
    assert edge_topology_counts(result, len(vertices)) == dict(
        boundary_edges=4, non_manifold_edges=0
    )
    a, b, c = vertices[result].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    assert np.all(normals @ normals[0] > 0)


@pytest.mark.parametrize("case", ["none", "rim", "large", "other_layer", "shared", "off_plane"])
def test_leave_unsupported_or_unsafe_openings(case):
    vertices, faces, regions, evidence = _ring(size=0.4 if case == "large" else 0.1)
    if case == "none":
        evidence = None
    elif case == "rim":
        evidence["positions"] = vertices[4:]
    elif case == "other_layer":
        vertices = np.vstack((vertices, vertices[4:] - [0, 0, 0.2]))
        faces = np.vstack((faces, [[8, 9, 10], [8, 10, 11]]))
    elif case == "shared":
        vertices = np.vstack((vertices, vertices[4] - [0, 0, 0.2]))
        faces = np.vstack((faces, [4, 5, 8]))
    elif case == "off_plane":
        vertices[4, 2] += 0.04
    result, metrics = fill_observed_gaps(vertices, faces, regions, 0.05, evidence)
    np.testing.assert_array_equal(result, faces)
    assert metrics["filled_faces"] == 0


def test_small_exterior_loop_is_not_filled():
    vertices, _, _, evidence = _ring()
    faces = np.array([[4, 5, 6], [4, 6, 7]])
    regions = [(np.arange(2), np.eye(3)[2], -2.5)]
    result, metrics = fill_observed_gaps(vertices, faces, regions, 0.05, evidence)
    assert metrics["candidate_loops"] == 0
    np.testing.assert_array_equal(result, faces)


def test_off_center_obstacle_and_export_rounding_block_gap():
    vertices, faces, regions, evidence = _ring()
    _, metrics = fill_observed_gaps(
        vertices, faces, regions, 0.05, evidence, source_origin=np.full(3, 1e8)
    )
    assert metrics["filled_faces"] == 0
    vertices = np.vstack((vertices, [[0.04, 0.04, 2.49], [0.045, 0.04, 2.49], [0.04, 0.045, 2.49]]))
    faces = np.vstack((faces, [8, 9, 10]))
    _, metrics = fill_observed_gaps(vertices, faces, regions, 0.05, evidence)
    assert metrics["filled_faces"] == 0
