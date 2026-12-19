import sys
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).parents[1]))

from tools.transfer_floor import offsets


def sheet(height, grade=0):
    scene = o3d.t.geometry.RaycastingScene()
    points = np.array(
        [[-2, height, -2], [2, height, -2], [2, height, 2], [-2, height, 2]], np.float32
    )
    points[:, 1] += grade * points[:, 0]
    scene.add_triangles(points, np.array([[0, 2, 1], [2, 0, 3]], np.uint32))
    return scene


def test_orbit_support_does_not_transfer_a_height_bias():
    points = np.array([[0.0, 0.01, 0.0], [0.5, 0.02, 0.0]])
    delta, valid = offsets(points, [sheet(0, 0.02), sheet(0.03, 0.02)], 0.05)
    assert valid.all()
    np.testing.assert_allclose(delta, [-0.01, -0.01], atol=1e-6)


def test_different_level_grade_or_missing_support_is_rejected():
    points = np.array([[0.0, 0.01, 0.0]])
    for other in [sheet(0.12), sheet(0, 0.08), sheet(-1)]:
        delta, valid = offsets(points, [sheet(0), other], 0.05)
        assert not valid.any()
        assert not delta.any()
