import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.surface_stats import stats, step_dimensions  # noqa: E402


def grid():
    x, z = np.meshgrid(np.arange(6) - 2.5, np.arange(4))
    normals = np.broadcast_to([0, 1, 0], (*x.shape, 3))
    return x, z, normals, np.ones_like(x, dtype=bool)


def test_ramp_seam_and_mask():
    x, z, _, mask = grid()
    normals = np.broadcast_to([1, -1, 0], (*x.shape, 3))
    y = x + 2
    y[0] += 10
    mask[0] = False
    result = stats(x, z, y, normals, mask, 0)
    assert result == pytest.approx(dict(rms=0, p95=0, normal_deg=0, slope_deg=45, jump=0))
    y[x > 0] += 0.25
    assert stats(x, z, y, normals, mask, 0)["jump"] == pytest.approx(0.25)
    mask[:, 2] = False
    assert stats(x, z, y, normals, mask, 0)["jump"] is None


def test_roughness_and_missing_support():
    x, z, normals, mask = grid()
    y = (-1.0) ** np.indices(x.shape).sum(axis=0) * 0.1
    result = stats(x, z, y, normals, mask)
    assert result["rms"] == pytest.approx(0.1)
    assert result["p95"] == pytest.approx(0.1)
    assert result["jump"] is None
    assert stats(x, z, x, normals, mask)["normal_deg"] == pytest.approx(45)
    for sparse in (z == 1, z < 0):
        assert all(value is None for value in stats(x, z, y, normals, sparse, 0).values())


def test_measured_steps():
    d = np.arange(31)
    y = np.where(d < 9, 0.0, np.where(d < 21, 2.0, 3.0))
    centers = [5, 15, 25]
    assert step_dimensions(d, y, centers) == {"rise": [2, 1], "width": [12]}
    assert step_dimensions(d, -y, centers) == {"rise": [-2, -1], "width": [12]}
    y[9] = np.nan
    assert step_dimensions(d, y, centers)["width"] == [None]
    y[13:18] = np.nan
    assert step_dimensions(d, y, centers)["rise"] == [None, None]
    with pytest.raises(ValueError):
        step_dimensions(d, y, [1, 1])
