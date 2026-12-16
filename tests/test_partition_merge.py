import numpy as np

from gs_tiled_depth._partition import _merge


def test_partition_merge_keeps_source_order_and_omits_unused_points():
    vertices = np.arange(250_003 * 3, dtype=float).reshape(-1, 3)
    n = len(vertices)
    left = (np.eye(3), np.array([[n + 2, 1, n - 1]], dtype=np.int32))
    right = (np.eye(3) * 2, np.array([[n - 1, n + 3, 1]], dtype=np.int64))
    points, faces = _merge(vertices, left, right)
    np.testing.assert_array_equal(points, [vertices[1], vertices[-1], left[0][2], right[0][0]])
    np.testing.assert_array_equal(faces, [[2, 0, 1], [1, 3, 0]])
    assert faces.dtype == np.int32
