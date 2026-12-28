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


def test_conflicting_cap_rejected_while_valid_cap_retained(monkeypatch):
    from gs_tiled_depth import surface_gaps

    # Build two well-separated planar rings, each with supported interior gap evidence.
    v1, f1, r1, e1 = _ring(axis=2, size=0.1)
    v2, f2, r2, e2 = _ring(axis=2, size=0.1)
    v2 = v2 + np.array([4.0, 0.0, 0.0])
    f2 = f2 + len(v1)
    vertices = np.vstack((v1, v2))
    faces = np.vstack((f1, f2))
    # Add a third face sharing an existing interior edge of ring 1 to test duplicate rejection,
    # and use a separate cap sharing an already-2-incident edge for non-manifold rejection.
    offset = len(v1)
    valid_cap = np.array(
        [[offset + 4, offset + 5, offset + 6], [offset + 4, offset + 6, offset + 7]]
    )
    valid_ring = v2[4:]
    duplicate_cap = f1[:1].copy()
    duplicate_ring = v1[duplicate_cap[0]]
    non_manifold_cap = np.array([[0, 4, 5]])  # edge (0, 4) already has 2 incident faces in f1
    non_manifold_ring = v1[non_manifold_cap[0]]
    normal = np.array([0.0, 0.0, 1.0])
    evidence = dict(
        positions=np.vstack(
            (
                v1[duplicate_cap[0]].mean(axis=0, keepdims=True),
                v1[non_manifold_cap[0]].mean(axis=0, keepdims=True),
                v2[4:].mean(axis=0, keepdims=True),
            )
        ),
        tolerance=0.1,
    )

    monkeypatch.setattr(
        surface_gaps,
        "_candidates",
        lambda *_args: iter(
            [
                (duplicate_cap, normal, duplicate_ring),
                (non_manifold_cap, normal, non_manifold_ring),
                (valid_cap, normal, valid_ring),
            ]
        ),
    )
    regions = [r1[0], (r2[0][0] + len(f1), r2[0][1], r2[0][2])]
    result, metrics = fill_observed_gaps(vertices, faces, regions, 0.05, evidence)
    assert metrics["filled_loops"] == 1
    assert metrics["filled_faces"] == len(valid_cap)
    np.testing.assert_array_equal(result[: len(faces)], faces)
    np.testing.assert_array_equal(result[len(faces) :], valid_cap)
    assert (
        edge_topology_counts(result, len(vertices))["non_manifold_edges"]
        == edge_topology_counts(faces, len(vertices))["non_manifold_edges"]
    )


def test_cross_cap_non_manifold_edge_rejects_only_later_cap(monkeypatch):
    from gs_tiled_depth import surface_gaps

    v1, f1, r1, _ = _ring(axis=2, size=0.1)
    v2, f2, r2, _ = _ring(axis=2, size=0.1)
    v2 = v2 + np.array([4.0, 0.0, 0.0])
    f2 = f2 + len(v1)
    vertices = np.vstack((v1, v2))
    faces = np.vstack((f1, f2))
    normal = np.array([0.0, 0.0, 1.0])

    # Cap 1 fills ring 1 cleanly (raising rim edge (4, 5) incidence from 1 to 2).
    cap_1 = np.array([[4, 5, 6], [4, 6, 7]])
    # Cap 2 reuses boundary edge (4, 5) with interior vertex 7, raising (4, 5) to 3.
    cap_2 = np.array([[4, 5, 7]])
    # Cap 3 fills ring 2 cleanly and must still be accepted.
    offset = len(v1)
    cap_3 = np.array([[offset + 4, offset + 5, offset + 6], [offset + 4, offset + 6, offset + 7]])
    evidence = dict(
        positions=np.vstack(
            (
                v1[4:].mean(axis=0, keepdims=True),
                v2[4:].mean(axis=0, keepdims=True),
            )
        ),
        tolerance=0.1,
    )

    monkeypatch.setattr(
        surface_gaps,
        "_candidates",
        lambda *_args: iter(
            [
                (cap_1, normal, v1[4:]),
                (cap_2, normal, v1[[4, 5, 7]]),
                (cap_3, normal, v2[4:]),
            ]
        ),
    )
    regions = [r1[0], (r2[0][0] + len(f1), r2[0][1], r2[0][2])]
    result, metrics = fill_observed_gaps(vertices, faces, regions, 0.05, evidence)
    assert metrics["filled_loops"] == 2
    assert metrics["filled_faces"] == len(cap_1) + len(cap_3)
    np.testing.assert_array_equal(result[len(faces) :], np.vstack((cap_1, cap_3)))
    assert edge_topology_counts(result, len(vertices))["non_manifold_edges"] == 0
