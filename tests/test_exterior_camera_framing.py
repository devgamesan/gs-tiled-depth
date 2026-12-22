"""Tests for per-direction projected-core exterior camera framing and audit metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from gs_tiled_depth import virtual_depth

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.check_gaussians import coverage  # noqa: E402


def _box_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )


@pytest.mark.parametrize("resolution", [(1024, 512), (512, 1024), (768, 768)])
def test_projected_core_framing_respects_portrait_and_landscape_fov(resolution):
    lo = np.array([-2.0, -3.0, -1.0])
    hi = np.array([2.0, 3.0, 4.0])
    corners = _box_corners(lo, hi)
    fov = 60.0
    margin = 1.35
    cameras, focal, near, far, clips = virtual_depth._tile_cameras_with_clips(
        corners, lo, hi, 12, resolution, fov, margin, 1.15
    )
    width, height = resolution
    tan_y = math.tan(math.radians(fov) / 2.0)
    tan_x = tan_y * (width / height)
    assert math.isclose(focal, height / (2.0 * tan_y))
    assert near == min(c[0] for c in clips)
    assert far == max(c[1] for c in clips)
    for (_, w2c), (vn, vf) in zip(cameras, clips, strict=True):
        cam = corners @ w2c[:3, :3].T + w2c[:3, 3]
        assert np.all(cam[:, 2] >= vn - 1e-9)
        assert np.all(cam[:, 2] <= vf + 1e-9)
        assert np.all(np.abs(cam[:, 0]) * margin <= cam[:, 2] * tan_x + 1e-9)
        assert np.all(np.abs(cam[:, 1]) * margin <= cam[:, 2] * tan_y + 1e-9)


def test_2d_bounds_ignore_distant_out_of_core_z_outlier_for_distance():
    lo2 = np.array([0.0, 0.0])
    hi2 = np.array([10.0, 10.0])
    core_pts = np.array([[1.0, 1.0, 0.0], [9.0, 9.0, 2.0]], dtype=np.float32)
    outlier = np.array([[-2.0, -2.0, 40.0]], dtype=np.float32)
    points_with_outlier = np.vstack((core_pts, outlier))

    cams_clean, _, _, _, _ = virtual_depth._tile_cameras_with_clips(
        core_pts, lo2, hi2, 12, (768, 768), 60.0, 1.35, 1.15
    )
    cams_out, _, _, _, clips_out = virtual_depth._tile_cameras_with_clips(
        points_with_outlier, lo2, hi2, 12, (768, 768), 60.0, 1.35, 1.15
    )
    for (c_clean, _), (c_out, _) in zip(cams_clean, cams_out, strict=True):
        np.testing.assert_allclose(c_clean, c_out, atol=1e-9)
    assert all(vn > 0 and vf > vn for vn, vf in clips_out)


def test_2d_bounds_fallback_and_unbounded_none():
    pts = np.array([[0.0, 0.0, 0.0], [4.0, 6.0, 8.0]], dtype=np.float32)
    # 2D core contains no points -> falls back to all points' Z range.
    lo_fb, hi_fb = virtual_depth._tile_core_bounds(
        pts, np.array([10.0, 10.0]), np.array([20.0, 20.0])
    )
    np.testing.assert_allclose(lo_fb, [10.0, 10.0, 0.0])
    np.testing.assert_allclose(hi_fb, [20.0, 20.0, 8.0])

    # tile_lower=None -> bounds fit all points.
    lo_none, hi_none = virtual_depth._tile_core_bounds(pts, None, None)
    np.testing.assert_allclose(lo_none, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(hi_none, [4.0, 6.0, 8.0])


def test_foreground_occluder_preserved_and_behind_camera_ignored():
    lo = np.array([-1.0, -1.0, -1.0])
    hi = np.array([1.0, 1.0, 1.0])
    core_corners = _box_corners(lo, hi)
    cameras, _, _, _, clips_base = virtual_depth._tile_cameras_with_clips(
        core_corners, lo, hi, 6, (768, 768), 60.0, 1.35, 1.15
    )
    # Place a foreground occluder halfway between view 0 camera and target.
    c2w0, w2c0 = cameras[0]
    cam0_pos = c2w0[:3, 3]
    occluder = (cam0_pos * 0.5)[None, :]
    # Place a remote point directly behind camera 0.
    behind_cam = (cam0_pos * 5.0)[None, :]
    pts = np.vstack((core_corners, occluder, behind_cam))

    cameras2, _, _, _, clips2 = virtual_depth._tile_cameras_with_clips(
        pts, lo, hi, 6, (768, 768), 60.0, 1.35, 1.15
    )
    np.testing.assert_allclose(cameras2[0][0][:3, 3], cam0_pos, atol=1e-9)
    occ_z = float((occluder @ w2c0[:3, :3].T + w2c0[:3, 3])[0, 2])
    assert clips2[0][0] <= occ_z
    assert clips2[0][0] < clips_base[0][0]
    assert clips2[0][0] >= 1e-5


def test_camera_audit_core_probes_and_nonsquare_resolution():
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([4.0, 4.0, 4.0])
    pts = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
            [2.0, 2.0, 15.0],
        ],
        dtype=np.float64,
    )
    ext = np.full_like(pts, 0.1)
    opacity = np.full(len(pts), 0.9, dtype=np.float32)
    depth = {
        "resolution": [800, 400],
        "views": 6,
        "vertical_fov_degrees": 60.0,
        "camera_margin": 1.35,
        "clip_radius_factor": 1.15,
    }
    report = coverage(pts, ext, lo, hi, 0.1, depth, opacity=opacity, core_lower=lo, core_upper=hi)
    assert report["core_probes"]["count"] == 3
    assert "all_pixels_per_voxel" in report["core_probes"]
    assert "visible_pixels_per_voxel" in report["core_probes"]
    assert "occluded_pixels_per_voxel" in report["core_probes"]
    assert report["core_probes"]["edge_outside_views"] == 0
    assert report["core_probes"]["depth_clipped_views"] == 0


def test_stitched_generation_includes_framing_algorithm_key():
    stitched_src = (
        Path(__file__).parents[1] / "src" / "gs_tiled_depth" / "stitched.py"
    ).read_text()
    assert '"virtual_depth_framing_algorithm": 2' in stitched_src
