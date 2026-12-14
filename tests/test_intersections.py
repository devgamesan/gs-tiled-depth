import numpy as np
import pytest

from gs_tiled_depth.intersections import align_intersections


def _edge():
    points = np.array([[0.01, -0.01, 0.0], [0.02, 0.01, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    regions = [([0], [0.0, 1.0, 0.0], 0.0), ([1], [1.0, 0.0, 0.0], 0.0)]
    return points, faces, regions


def test_shared_line_preserves_tangent_and_nonjunction_vertices():
    points, faces, regions = _edge()
    original = points.copy()
    result, metrics = align_intersections(points, faces, regions, 0.05)
    np.testing.assert_array_equal(original, points)
    np.testing.assert_allclose(result[:2, :2], 0, atol=1e-14)
    np.testing.assert_array_equal(result[:, 2], original[:, 2])
    np.testing.assert_array_equal(result[2:], original[2:])
    assert metrics["moved_vertices"] == 2
    assert metrics["maximum_displacement"] == pytest.approx(np.hypot(0.02, 0.01))


def test_three_plane_corner():
    points = np.array([[0.01, 0.01, 0.01], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1]])
    regions = [([0], [0, 0, 1], 0.0), ([1], [1, 0, 0], 0.0), ([2], [0, 1, 0], 0.0)]
    result, metrics = align_intersections(points, faces, regions, 0.05)
    np.testing.assert_allclose(result[0], 0, atol=1e-14)
    assert metrics["corner_vertices"] == 1


@pytest.mark.parametrize(
    "reason", ["parallel", "distance", "unowned", "pinch", "nonmanifold", "overlap", "collapse"]
)
def test_ambiguous_or_unsafe_junction_is_unchanged(reason):
    points, faces, regions = _edge()
    if reason == "parallel":
        regions[1] = ([1], [0, 1.0, 0], 0.0)
    elif reason == "distance":
        regions[0] = ([0], [0, 1.0, 0], -0.1)
    elif reason == "unowned":
        faces = np.vstack([faces, [0, 2, 3], [1, 3, 2]])
    elif reason == "pinch":
        points = np.vstack([points, [0.0, 0.0, -1.0]])
        faces[1, 0] = 4
    elif reason == "nonmanifold":
        faces = np.vstack([faces, [0, 1, 3]])
        regions[1] = ([1, 2], [1, 0, 0], 0.0)
    elif reason == "overlap":
        regions[1] = ([0, 1], [1, 0, 0], 0.0)
    elif reason == "collapse":
        points[2] = [0.0, 0.0, 0.5]
    result, metrics = align_intersections(points, faces, regions, 0.05)
    np.testing.assert_array_equal(result, points)
    assert metrics["rejected_vertices"] == metrics["candidate_vertices"]


def test_export_rounding_does_not_collapse_junction():
    points, faces, regions = _edge()
    points[:2, :2] = [-0.02, 0.0]
    points[2, 0] = 0.004
    safe, _ = align_intersections(points, faces, regions, 0.05)
    assert safe[0, 0] == pytest.approx(0.0)
    result, _ = align_intersections(
        points, faces, regions, 0.05, origin=np.array([200000.0, 0.0, 0.0])
    )
    np.testing.assert_array_equal(result, points)


def test_oblique_planes_project_to_closest_point_on_line():
    points, faces, _ = _edge()
    # Both planes contain the line (0, 0, 0) + t * (1, 0, 4).
    normal = np.array([4.0, 2.0, -1.0])
    normal /= np.linalg.norm(normal)
    tangent = np.array([1.0, 0.0, 4.0])
    points[1, 0] += 0.25
    regions = [([0], [0.0, 1.0, 0.0], 0.0), ([1], normal, 0.0)]
    result, _ = align_intersections(points, faces, regions, 0.05)
    targets = np.outer(points[:2] @ tangent, tangent) / (tangent @ tangent)
    np.testing.assert_allclose(result[:2], targets, atol=1e-14)
