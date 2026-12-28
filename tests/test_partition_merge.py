import numpy as np

from gs_tiled_depth._partition import _merge, _merge_many, _shared_vertices


def test_partition_merge_keeps_source_order_and_omits_unused_points():
    vertices = np.arange(250_003 * 3, dtype=float).reshape(-1, 3)
    n = len(vertices)
    left = (np.eye(3), np.array([[n + 2, 1, n - 1]], dtype=np.int32))
    right = (np.eye(3) * 2, np.array([[n - 1, n + 3, 1]], dtype=np.int64))
    points, faces = _merge(vertices, left, right)
    np.testing.assert_array_equal(points, [vertices[1], vertices[-1], left[0][2], right[0][0]])
    np.testing.assert_array_equal(faces, [[2, 0, 1], [1, 3, 0]])
    assert faces.dtype == np.int32


def test_partition_merge_many_and_shared_vertices():
    vertices = np.arange(6 * 3, dtype=float).reshape(-1, 3)
    n = len(vertices)
    p0 = (np.array([[10.0, 0.0, 0.0]]), np.array([[0, 1, n]], dtype=np.int32))
    p1 = (np.array([[20.0, 0.0, 0.0]]), np.array([[1, 2, n + 1]], dtype=np.int32))
    p2 = (np.array([[30.0, 0.0, 0.0]]), np.array([[2, 0, n + 2]], dtype=np.int32))
    points, faces = _merge_many(vertices, (p0, p1, p2))
    np.testing.assert_array_equal(
        points, [vertices[0], vertices[1], vertices[2], p0[0][0], p1[0][0], p2[0][0]]
    )
    np.testing.assert_array_equal(faces, [[0, 1, 3], [1, 2, 4], [2, 0, 5]])

    src_faces = np.array([[0, 1, 3], [1, 2, 4], [2, 5, 0]], dtype=np.int32)
    part_id = np.array([0, 1, 2], dtype=np.uint8)
    shared = _shared_vertices(src_faces, part_id, 6)
    np.testing.assert_array_equal(shared, [True, True, True, False, False, False])
