import numpy as np
import pytest

from gs_tiled_depth.floor_geometry import fit_terrain_planes, merge_terrain_planes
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


def _plane_patch(ids, grade, height):
    normal = np.array([-grade, 1.0, 0.0])
    scale = np.linalg.norm(normal)
    return np.flatnonzero(ids), normal / scale, -height / scale


def test_merge_terrain_planes_refits_adjacent_noisy_ramp():
    points, faces = _terrain()
    points[:, 1] += 0.06 * points[:, 0]
    left = points[faces, 0].mean(axis=1) < 0
    regions = [_plane_patch(left, 0.0598, -0.0005), _plane_patch(~left, 0.0602, 0.0005)]
    merged = merge_terrain_planes(points, faces, regions, VOXEL)
    assert len(merged) == 1
    ids, normal, offset = merged[0]
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(faces)))
    assert np.linalg.norm(normal) == pytest.approx(1)
    assert -normal[0] / normal[1] == pytest.approx(0.06, abs=1e-5)
    assert abs(offset) < 1e-5


@pytest.mark.parametrize("junction", ["gap", "grade_change"])
def test_merge_terrain_planes_keeps_distinct_patches(junction):
    points, faces = _terrain()
    x = points[:, 0]
    grade = 0.15 if junction == "grade_change" else 0.0
    points[:, 1] += grade * np.maximum(x, 0)
    if junction == "gap":
        faces = faces[abs(x[faces].mean(axis=1)) > 0.2]
    left = x[faces].mean(axis=1) < 0
    regions = [_plane_patch(left, 0.0, 0.0), _plane_patch(~left, grade, 0.0)]
    merged = merge_terrain_planes(points, faces, regions, VOXEL)
    assert len(merged) == 2
    for ids, normal, _ in merged:
        on_left = left[ids[0]]
        np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(left == on_left))
        assert -normal[0] / normal[1] == pytest.approx(0.0 if on_left else grade, abs=1e-4)


def test_parallel_planes_with_height_disagreement_stay_separate():
    points, faces = _terrain()
    left = points[faces, 0].mean(axis=1) < 0
    regions = [_plane_patch(left, 0, -0.002), _plane_patch(~left, 0, 0.002)]
    assert len(merge_terrain_planes(points, faces, regions, VOXEL)) == 2


def test_merge_keeps_shared_boundary_outliers():
    points, faces = _terrain()
    left = points[faces, 0].mean(axis=1) < 0
    regions = [_plane_patch(left, 0, 0), _plane_patch(~left, 0, 0)]
    points[(points[:, 0] == 0) & (points[:, 2] == 0), 1] = 0.03
    assert len(merge_terrain_planes(points, faces, regions, VOXEL)) == 2


def test_merge_preserves_outlying_fringe_triangles():
    points, faces = _terrain()
    left = points[faces, 0].mean(axis=1) < 0
    regions = [_plane_patch(left, 0, 0), _plane_patch(~left, 0, 0)]
    points[0, 1] = 0.01
    merged = merge_terrain_planes(points, faces, regions, VOXEL)
    assert len(merged) == 1
    ids, _, _ = merged[0]
    np.testing.assert_array_equal(np.sort(ids), np.flatnonzero((faces != 0).all(axis=1)))


def test_merge_refits_across_three_adjacent_regions():
    points, faces = _terrain()
    x = points[faces, 0].mean(axis=1)
    regions = [_plane_patch(mask, 0, 0) for mask in (x < -1, (x >= -1) & (x < 1), x >= 1)]
    merged = merge_terrain_planes(points, faces, regions, VOXEL)
    assert len(merged) == 1
    np.testing.assert_array_equal(np.sort(merged[0][0]), np.arange(len(faces)))


def _bumpy_ramp(height=0.03):
    axis = np.linspace(-3, 3, 121)
    x, z = np.meshgrid(axis, axis)
    # 0.8 m wide Gaussian bumps of the requested height on a 6% sloped ramp.
    bumps = height * (
        np.exp(-((x - 0.8) ** 2 + (z - 0.6) ** 2) / (2 * 0.4**2))
        - np.exp(-((x + 0.9) ** 2 + (z + 0.5) ** 2) / (2 * 0.4**2))
    )
    target = 0.06 * x
    points = np.column_stack((x.ravel(), (target + bumps).ravel(), z.ravel()))
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1]
    width = len(axis)
    faces = cells.reshape(-1, 1, 1) + np.array([[0, width, 1], [1, width, width + 1]])
    return points, faces.reshape(-1, 3), target.ravel()


def _ramp_normal_tilt(points, faces, grade):
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    ref = np.array([-grade, 1.0, 0.0])
    ref /= np.linalg.norm(ref)
    return np.degrees(np.arccos(np.clip(normals @ ref, -1.0, 1.0)))


def test_semantic_floor_support_flattens_broad_bumps_preserving_ramp_grade():
    from gs_tiled_depth.floor_geometry import replace_patches

    points, faces, target = _bumpy_ramp()
    mask = np.ones(len(faces), dtype=bool)
    base_pts, _, _ = replace_patches(points, faces, mask.copy(), None, None, VOXEL, origin=ORIGIN)
    wide_pts, _, _ = replace_patches(
        points,
        faces,
        mask.copy(),
        None,
        None,
        VOXEL,
        origin=ORIGIN,
        floor_support=np.ones(len(faces), dtype=bool),
    )
    interior = (np.abs(points[:, 0]) < 2.2) & (np.abs(points[:, 2]) < 2.2)
    err_before = np.percentile(np.abs(points[interior, 1] - target[interior]), 95)
    err_base = np.percentile(np.abs(base_pts[interior, 1] - target[interior]), 95)
    err_wide = np.percentile(np.abs(wide_pts[interior, 1] - target[interior]), 95)
    assert err_wide < 0.5 * err_before
    assert err_wide < err_base

    centers = points[faces].mean(axis=1)
    f_int = (np.abs(centers[:, 0]) < 2.2) & (np.abs(centers[:, 2]) < 2.2)
    tilt_before = np.percentile(_ramp_normal_tilt(points, faces[f_int], 0.06), 95)
    tilt_wide = np.percentile(_ramp_normal_tilt(wide_pts, faces[f_int], 0.06), 95)
    assert tilt_wide < 0.5 * tilt_before

    # Verify overall ramp slope is preserved.
    design = np.column_stack(
        [wide_pts[interior, 0], wide_pts[interior, 2], np.ones(interior.sum())]
    )
    coeff = np.linalg.lstsq(design, wide_pts[interior, 1], rcond=None)[0]
    assert coeff[0] == pytest.approx(0.06, abs=0.005)
    assert abs(coeff[1]) < 0.005


def test_semantic_floor_support_preserves_fixed_boundaries():
    from gs_tiled_depth.floor_geometry import replace_patches

    points, faces, _ = _bumpy_ramp()
    # Exclude the border strip so its vertices remain fixed via shared[ids].
    centers = points[faces].mean(axis=1)
    mask = (np.abs(centers[:, 0]) < 2.5) & (np.abs(centers[:, 2]) < 2.5)
    fixed_verts = np.zeros(len(points), dtype=bool)
    fixed_verts[faces[~mask]] = True
    original = points.copy()
    updated, _, _ = replace_patches(
        points,
        faces,
        mask.copy(),
        None,
        None,
        VOXEL,
        origin=ORIGIN,
        floor_support=np.ones(len(faces), dtype=bool),
    )
    np.testing.assert_array_equal(updated[fixed_verts], original[fixed_verts])


def test_semantic_floor_support_flattens_bump_taller_than_one_voxel():
    from gs_tiled_depth.floor_geometry import replace_patches

    # A 9 cm bump exceeds the one-voxel limit of the base terrain path, so
    # only the wider floor-supported correction is allowed to remove it.
    points, faces, target = _bumpy_ramp(height=0.09)
    mask = np.ones(len(faces), dtype=bool)
    regions = []
    updated, _, _ = replace_patches(
        points,
        faces,
        mask.copy(),
        None,
        None,
        VOXEL,
        origin=ORIGIN,
        terrain_regions=regions,
        floor_support=np.ones(len(faces), dtype=bool),
    )
    # The preconditioned sheet must support a planar rebuild, as _correct_floor
    # requests via terrain_regions.
    assert regions
    interior = (np.abs(points[:, 0]) < 2.2) & (np.abs(points[:, 2]) < 2.2)
    err_before = np.percentile(np.abs(points[interior, 1] - target[interior]), 95)
    err_wide = np.percentile(np.abs(updated[interior, 1] - target[interior]), 95)
    assert err_wide < 0.15 * err_before
    assert err_wide < 0.01
    # Underlying ramp grade must survive the robust correction.
    design = np.column_stack([updated[interior, 0], updated[interior, 2], np.ones(interior.sum())])
    coeff = np.linalg.lstsq(design, updated[interior, 1], rcond=None)[0]
    assert coeff[0] == pytest.approx(0.06, abs=0.005)
    assert abs(coeff[1]) < 0.005


def test_semantic_floor_support_partial_mask_has_no_boundary_crease():
    from gs_tiled_depth.floor_geometry import replace_patches

    points, faces, _ = _bumpy_ramp()
    centers = points[faces].mean(axis=1)
    mask = np.ones(len(faces), dtype=bool)
    half_support = centers[:, 0] < 0.0
    updated, _, _ = replace_patches(
        points,
        faces,
        mask.copy(),
        None,
        None,
        VOXEL,
        origin=ORIGIN,
        floor_support=half_support,
    )
    # Check adjacent vertical step across the semantic boundary x = 0 stays smooth.
    seam_edges = np.abs(centers[:, 0]) <= 0.1
    seam_faces = faces[seam_edges]
    heights = updated[seam_faces, 1]
    runs = np.hypot(
        updated[seam_faces[:, 1], 0] - updated[seam_faces[:, 0], 0],
        updated[seam_faces[:, 1], 2] - updated[seam_faces[:, 0], 2],
    )
    # Grid spacing is 0.05 m; a 6% slope gives 3 mm rise per step.
    assert np.all(np.ptp(heights, axis=1) < 0.01)
    assert np.all(runs > 0)
