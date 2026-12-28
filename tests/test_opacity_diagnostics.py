import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.eval_opacity_quantiles import known, residual, threshold  # noqa: E402


def test_reprojection_uses_pixel_centers_and_preserves_unknowns():
    ref = dict(
        intrinsic_matrix=np.eye(3),
        pose=np.eye(4),
        near=1.0,
        far=2.0,
        depth=np.array([[1.5, 1.0, 0.0]]),
    )
    points = np.array([[0.5, 0.5, 1.0], [3.0, 1.0, 2.0], [2.5, 0.5, 1.0], [-0.5, 0.5, 1.0]])
    np.testing.assert_allclose(residual(points, ref, 0.5), [1.0, -2.0, np.nan, np.nan])


def test_occlusion_alone_is_not_an_error():
    rows = np.zeros((4, 8))
    rows[:, 6:] = [[1.0, 3.0], [2.0, -2.0], [3.0, 3.0], [np.inf, -np.inf]]
    np.testing.assert_array_equal(known(rows, 1), rows[[0, 2]])
    np.testing.assert_array_equal(known(rows, 2), rows[:3])


def test_training_cutoff_cannot_split_equal_scores():
    scores = np.array([3.0, 2.0, 2.0, 2.0, 2.0])
    labels = np.array([True, True, False, False, False])
    assert threshold(scores, labels) == 3.0
