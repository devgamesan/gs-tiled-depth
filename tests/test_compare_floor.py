import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from tools.compare_floor import audit, cast, residuals, samples


def test_refit_separates_height_shift_from_roughness():
    xy = np.indices((20, 20)).reshape(2, -1).T * 0.05
    original = xy[:, 0] * 0.03
    heights = np.array([[original, original], [original + 0.04, original + 0.04]])
    heights[1, 0, :40] = np.nan
    heights[0, 1, :41] = np.nan
    result = residuals(xy, heights)
    assert result["squares"] == 1
    assert result["rays"] == 360
    assert result["local_p95_m"] == pytest.approx([0, 0])
    assert result["reference_p95_m"] == pytest.approx([0, 0.04])
    with pytest.raises(ValueError, match="common coverage"):
        residuals(xy, heights[:, 1:])


def test_audit_counts_only_new_defects():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 2]])
    after = vertices.copy()
    after[2] *= -1
    after[3] = 0
    assert audit(vertices, after, faces) == dict(moved=2, area_m2=1, flips=1, new_degenerate=1)


def test_downward_rays_use_y_up_coordinates_and_ignore_out_of_band_hits():
    grid = dict(origin=np.array([1.0, 2.0]), strength=np.ones((5, 5)), guide=np.full((5, 5), 0.5))
    _, rays, _ = samples(grid)
    assert rays.shape == (1, 400, 6)
    assert rays[0, 0] == pytest.approx([1.025, 0.66, -2.025, 0, -1, 0])
    vertices = np.array([[1, 0.5, -2], [3, 0.5, -2], [1, 0.5, -4]], dtype=np.float32)
    test_rays = rays[0, :2].copy()
    test_rays[1, 1] += 0.2
    hit = cast(vertices, np.array([[0, 1, 2]]), test_rays)
    assert hit[0] == pytest.approx(0.5)
    assert np.isnan(hit[1])
