"""CPU checks for the DA3 PoC's depth and camera conventions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools" / "da3_poc"))

from compare import compare_reprojection, project_samples
from pose_scale import align_poses_umeyama, camera_to_world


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
