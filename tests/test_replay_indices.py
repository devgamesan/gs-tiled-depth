import numpy as np
import pytest

from gs_tiled_depth import _replay


@pytest.mark.parametrize("axis", range(4), ids=["vertices", "slots", "collapses", "order"])
def test_index_dtype_checks_each_range(axis):
    counts = [np.iinfo(np.int32).max] * 4
    assert _replay._index_dtype(*counts) is np.int32
    counts[axis] += 1
    assert _replay._index_dtype(*counts) is np.int64


@pytest.mark.parametrize("face_dtype", [np.int32, np.int64])
def test_replay_matches_wide_indices(monkeypatch, face_dtype):
    # First collapse would pinch an edge. The second is independent and safe.
    vertices = np.arange(27, dtype=float).reshape(-1, 3)
    faces = np.array([[0, 1, 2], [1, 0, 3], [5, 1, 4], [6, 7, 8], [6, 8, 2]], dtype=face_dtype)
    triangles = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [5, 6, 2]])
    collapses = np.array([[0, 5], [6, 7]])
    native = vertices[[0, 1, 2, 3, 4, 6, 8]]

    def run(dtype):
        order = _replay.native_roots(faces, len(vertices), triangles, collapses)
        assert order.dtype == dtype
        positions = vertices.copy()
        mapped, restored = _replay.replay(
            faces, positions, collapses, np.zeros(len(vertices), bool), order, native
        )
        assert restored == 1
        used, result = _replay.compact(mapped, len(vertices))
        assert used.dtype == dtype
        assert result.dtype == face_dtype
        return order, positions, used, result

    actual = run(np.int32)
    monkeypatch.setattr(_replay, "_index_dtype", lambda *args: np.int64)
    reference = run(np.int64)
    for left, right in zip(actual, reference, strict=True):
        np.testing.assert_array_equal(left, right)


def test_invalid_native_collapse_does_not_wrap_to_valid_vertex():
    faces = np.array([[0, 1, 2]])
    collapses = np.array([[0, 2**32 + 3]], dtype=np.int64)
    assert _replay.native_roots(faces, 4, faces, collapses) is None
