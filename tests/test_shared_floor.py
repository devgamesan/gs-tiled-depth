import numpy as np
import pytest

from gs_tiled_depth.floor_detection import shared_floor_regions

VOXEL = 0.05


def _ramp():
    axis = np.linspace(-3, 3, 121)
    x, z = np.meshgrid(axis, axis)
    height = 0.06 * x + 0.002 * np.sin(np.pi * x) * np.cos(np.pi * z)
    points = np.column_stack((x.ravel(), height.ravel(), z.ravel()))
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1]
    width = len(axis)
    faces = cells.reshape(-1, 1, 1) + np.array([[0, width, 1], [1, width, width + 1]])
    return points, faces.reshape(-1, 3)


@pytest.mark.parametrize("supported", [False, True])
def test_shared_ramp_crosses_welded_seam_without_changing_grade(supported):
    points, faces = _ramp()
    mask = np.ones(len(faces), bool)
    support = mask.copy() if supported else None
    diagnostics = []
    [(ids, normal, offset)] = shared_floor_regions(points, faces, mask, VOXEL, support, diagnostics)
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(faces)))
    assert normal[1] > 0
    assert -normal[0] / normal[1] == pytest.approx(0.06, abs=1e-4)
    assert abs(normal[2]) < 1e-4
    assert abs(offset) < 1e-4
    assert diagnostics[0]["reason"] == "supported"
    assert diagnostics[0]["semantic_fraction"] == pytest.approx(float(supported))


def test_shared_regions_do_not_cross_vetoed_stair_strip():
    points, faces = _ramp()
    centers = points[faces, 0].mean(axis=1)
    mask = abs(centers) > 0.2
    points[points[:, 0] > 0, 1] += 0.2
    regions = list(shared_floor_regions(points, faces, mask.copy(), VOXEL, mask, []))
    assert len(regions) == 2
    for ids, normal, offset in regions:
        right = centers[ids[0]] > 0
        expected = np.flatnonzero(mask & ((centers > 0) == right))
        np.testing.assert_array_equal(np.sort(ids), expected)
        assert -offset / normal[1] == pytest.approx(0.2 if right else 0.0, abs=1e-4)


@pytest.mark.parametrize("height", [lambda x: 0.04 * x**2, lambda x: 0.2 * abs(x)])
def test_confident_floor_labels_cannot_override_grade_changes(height):
    points, faces = _ramp()
    points[:, 1] = height(points[:, 0])
    original = points.copy()
    mask = np.ones(len(faces), bool)
    diagnostics = []
    assert not list(shared_floor_regions(points, faces, mask, VOXEL, mask.copy(), diagnostics))
    assert diagnostics
    np.testing.assert_array_equal(points, original)


def test_shared_floor_skips_steep_connectors():
    points, faces = _ramp()
    points[:, 1] = points[:, 0]
    mask = np.ones(len(faces), bool)
    assert not list(shared_floor_regions(points, faces, mask, VOXEL, None, []))
