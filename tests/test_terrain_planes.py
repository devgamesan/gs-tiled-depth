import numpy as np
import pytest

from gs_tiled_depth.floor_geometry import fit_terrain_planes
from gs_tiled_depth.planar_remesh import rebuild_planes

VOXEL = 0.05
ORIGIN = np.array([21.0, 4.0, -32.0])


def _terrain():
    axis = np.linspace(-3, 3, 121)
    x, z = np.meshgrid(axis, axis)
    ripple = 0.002 * np.sin(np.pi * x) * np.cos(np.pi * z)
    points = np.column_stack((x.ravel(), ripple.ravel(), z.ravel()))
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1]
    width = len(axis)
    faces = cells.reshape(-1, 1, 1) + np.array([[0, width, 1], [1, width, width + 1]])
    return points, faces.reshape(-1, 3)


def test_fit_gently_noisy_ramp_allows_planar_rebuild():
    points, faces = _terrain()
    target = 0.06 * points[:, 0]
    points[:, 1] += target
    fixed = np.zeros(len(points), dtype=bool)
    updated, regions = fit_terrain_planes(points, faces, fixed, VOXEL, ORIGIN)
    assert regions
    np.testing.assert_array_equal(updated[:, [0, 2]], points[:, [0, 2]])
    assert np.percentile(abs(updated[:, 1] - target), 95) < 0.001
    for ids, normal, offset in regions:
        assert np.linalg.norm(normal) == pytest.approx(1)
        assert normal[1] > 0
        planar = np.max(abs(updated[faces[ids]] @ normal + offset), axis=1) <= 1e-5 * VOXEL
        assert planar.mean() > 0.95

    rebuilt, metrics = rebuild_planes(updated, faces, regions, VOXEL, ORIGIN)
    assert metrics["rebuilt"] > 0
    assert len(rebuilt) < len(faces) / 2
    a, b, c = updated[rebuilt].transpose(1, 0, 2)
    projected = np.cross(b - a, c - a)[:, 1] / 2
    assert np.all(projected > 0)
    assert projected.sum() == pytest.approx(36.0)


def test_fit_terrain_preserves_step_between_landings():
    points, faces = _terrain()
    x = points[:, 0]
    target = np.where(x < 0, -0.1, 0.1)
    points[:, 1] += target
    updated, regions = fit_terrain_planes(points, faces, np.zeros(len(points), bool), VOXEL, ORIGIN)
    assert regions
    # Steep triangles connecting the two levels must never become a landing.
    for ids, _, _ in regions:
        assert np.all(np.ptp(target[faces[ids]], axis=1) == 0)
    assert np.max(abs(updated[:, 1] - target)) < 0.005
    lower = updated[np.isclose(x, -VOXEL), 1]
    upper = updated[np.isclose(x, 0), 1]
    np.testing.assert_allclose(upper - lower, 0.2, atol=0.005)


def test_fit_terrain_leaves_fixed_vertices_untouched():
    points, faces = _terrain()
    fixed = points[:, 0] == -3
    points[fixed, 1] += 0.01
    original = points.copy()
    updated, regions = fit_terrain_planes(points, faces, fixed.copy(), VOXEL, ORIGIN)
    assert regions
    np.testing.assert_array_equal(updated[fixed], original[fixed])
    interior = points[:, 0] > -2
    assert np.std(updated[interior, 1]) < np.std(original[interior, 1])


def test_local_planes_respect_original_grade_limit():
    from gs_tiled_depth.floor_geometry import replace_patches

    points, faces = _terrain()
    x = points[:, 0]
    points[:, 1] = 0.26 * x + 0.01 * np.sin(15 * x)
    mask = x[faces].max(axis=1) < 2.0
    updated, _, _ = replace_patches(
        points, faces, mask, None, None, VOXEL, origin=ORIGIN, terrain_regions=[]
    )
    for i in range(3):
        a, b = faces[:, i], faces[:, (i + 1) % 3]
        diff = points[a] - points[b]
        run = np.hypot(diff[:, 0], diff[:, 2])
        limit = np.maximum(abs(diff[:, 1]), 0.15 * run) + np.minimum(0.08 * run, 0.1 * VOXEL)
        assert np.all(abs(updated[a, 1] - updated[b, 1]) <= limit + 1e-10)
