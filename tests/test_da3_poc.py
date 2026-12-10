"""CPU checks for the DA3 PoC's depth and camera conventions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools" / "da3_poc"))

from compare import compare_reprojection, project_samples
from hybrid import count_multiview_support
from pose_scale import align_poses_umeyama, camera_to_world
from render import _camera_directions


def test_umeyama_uses_camera_centers_and_recovers_positive_scale():
    estimate = np.repeat(np.eye(4)[None], 8, axis=0)
    estimate[:, :3, 3] = np.array([[x, y, z] for x in (-2, 1) for y in (-1, 2) for z in (0, 3)])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([2, -4, 3])
    reference = estimate.copy()
    reference[:, :3, :3] = rotation @ estimate[:, :3, :3]
    reference[:, :3, 3] = 2.5 * (estimate[:, :3, 3] @ rotation.T) + translation

    reference_w2c = camera_to_world(reference)
    estimate_w2c = camera_to_world(estimate)
    fitted_rotation, fitted_translation, fitted_scale, aligned = align_poses_umeyama(
        reference_w2c[:, :3], estimate_w2c, return_aligned=True
    )

    np.testing.assert_allclose(fitted_rotation, rotation, atol=1e-12)
    np.testing.assert_allclose(fitted_translation, translation, atol=1e-12)
    assert fitted_scale == pytest.approx(2.5)
    np.testing.assert_allclose(aligned, reference_w2c, atol=1e-12)


def test_ransac_umeyama_handles_da3s_twelve_view_alignment_path():
    angles = np.arange(12) * (2 * np.pi / 12)
    estimate = np.repeat(np.eye(4)[None], 12, axis=0)
    estimate[:, :3, 3] = np.column_stack((4 * np.cos(angles), 4 * np.sin(angles), np.ones(12)))
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([2, -4, 3])
    reference = estimate.copy()
    reference[:, :3, :3] = rotation @ estimate[:, :3, :3]
    reference[:, :3, 3] = 1.7 * (estimate[:, :3, 3] @ rotation.T) + translation
    reference[3, :3, 3] += [8, -4, 2]

    reference_w2c = camera_to_world(reference)
    estimate_w2c = camera_to_world(estimate)
    fitted_rotation, fitted_translation, fitted_scale, aligned = align_poses_umeyama(
        reference_w2c,
        estimate_w2c,
        return_aligned=True,
        ransac=True,
        random_state=42,
    )

    np.testing.assert_allclose(fitted_rotation, rotation, atol=1e-12)
    np.testing.assert_allclose(fitted_translation, translation, atol=1e-12)
    assert fitted_scale == pytest.approx(1.7)
    np.testing.assert_allclose(
        camera_to_world(aligned)[[i for i in range(12) if i != 3]],
        reference[[i for i in range(12) if i != 3]],
        atol=1e-12,
    )


@pytest.mark.parametrize("views", [8, 12, 16, 20, 24])
def test_arc_camera_elevation_is_fixed_across_view_counts(views):
    directions = _camera_directions(views, 360)
    reference = _camera_directions(8, 360)[4]

    np.testing.assert_allclose(directions[:, 2], reference[2], atol=1e-12)
    np.testing.assert_allclose(directions[views // 2], reference, atol=1e-12)


def test_multiview_support_counts_only_depth_consistent_other_views():
    depth = np.full((2, 3, 3), 4.0)
    depth[1, 1, 1] = 2.0
    valid = np.ones_like(depth, dtype=bool)
    intrinsics = np.repeat(np.array([[[1, 0, 1], [0, 1, 1], [0, 0, 1]]]), 2, axis=0)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)

    support = count_multiview_support(depth, valid, intrinsics, poses)

    assert np.all(support[:, 0, 0] == 1)
    assert np.all(support[:, 1, 1] == 0)


def test_reprojection_uses_camera_z_and_counts_occlusion_and_missing_target_pixels():
    depth = np.full((2, 5, 5), 4.0)
    intrinsics = np.repeat(np.array([[[4, 0, 2], [0, 4, 2], [0, 0, 1]]]), 2, axis=0)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = -1
    masks = np.ones_like(depth, dtype=bool)
    masks[1, 0, 0] = False
    depth[1, 2, 2] = 2
    y, x = np.indices((5, 5))
    pixels = np.column_stack((x.ravel(), y.ravel(), np.ones(25)))
    residuals = project_samples(depth, pixels, masks, intrinsics, poses, 0, 1).reshape(5, 5)

    assert np.isnan(residuals[:, 0]).all()
    assert np.isnan(residuals[0, 1])
    assert residuals[2, 3] == pytest.approx(1)
    assert np.count_nonzero(residuals == 0) == 18

    results = compare_reprojection(depth, depth, masks, intrinsics, poses)
    assert results["counts"]["paired_with_both_behind"] == 1
    assert results["counts"]["paired_visible"] < results["counts"]["paired_target_supported"]
    assert (
        results["relative_camera_z_error"]["ed_all_paired"]
        == results["relative_camera_z_error"]["da3_all_paired"]
    )
