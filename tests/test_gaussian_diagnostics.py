import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gs_tiled_depth import stitched as s

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.check_gaussians import audit_tiles, coverage  # noqa: E402


def test_trogir_support_crosses_vertical_halo():
    # Vertex 116635 from the Trogir crop (Paolo Tosolini, CC BY 4.0, see README).
    xyz = np.array([[8.408457756, -1.065299749, -29.742486954]], dtype=np.float32)
    center = np.array([1.0408973693847656, 18.697575569152832, 20.627551555633545])
    scale = 0.01684575369010134
    extents = np.array([[0.000697543203036, 0.002238099555541, 0.001100047318605]])
    origin = np.array([-60, -60, -center[2]]) * scale
    sizes = np.array([10, 10, 5]) * scale
    data = SimpleNamespace(count=1, positions_at=xyz.__getitem__)
    points = s._selection_positions(data, None, s._UP_Y_TO_Z, center, scale, 3)
    # A float32 endpoint falls below the halo despite the source support crossing it.
    assert xyz[0, 1] + extents[0, 2] / scale > -1
    assert (points.astype("f") + extents.astype("f"))[0, 2] < origin[2] - scale
    _, candidates = s._tile_gaussian_buckets_3d(
        points, origin, sizes, np.full(3, scale), support_half_extents=extents
    )
    np.testing.assert_array_equal(candidates[(6, 7, 0)], [0])


def test_opacity_infinities_are_valid_and_nan_is_distinct():
    alpha = s._sigmoid(np.array([-np.inf, np.inf, np.nan]))
    assert alpha[0] < 1 / 255
    assert alpha[1] == 1
    assert np.isnan(alpha[2])


def test_activated_opacity_clips_linear_values_and_keeps_nan():
    columns = {
        "opacity_linear": np.asarray(
            [-0.5, 0.0, 0.25, 1.0, 1.5, float("nan"), -np.inf, np.inf], dtype=np.float32
        )
    }
    alpha = s._activated_opacity(columns)
    assert alpha.dtype == np.float32
    np.testing.assert_allclose(alpha[[0, 1, 2, 3, 4]], [0.0, 0.0, 0.25, 1.0, 1.0])
    np.testing.assert_allclose(alpha[[6, 7]], [0.0, 1.0])
    assert np.isnan(alpha[5])
    np.testing.assert_allclose(s._activated_opacity(columns, np.asarray([0, 4])), [0.0, 1.0])
    np.testing.assert_allclose(s._activated_opacity(columns, slice(2, 5)), [0.25, 1.0, 1.0])


def test_activated_opacity_prefers_logit_opacity_over_linear():
    columns = {
        "opacity": np.zeros(3, dtype=np.float32),
        "opacity_linear": np.full(3, 0.9, dtype=np.float32),
    }
    alpha = s._activated_opacity(columns)
    np.testing.assert_allclose(alpha, s._sigmoid(np.zeros(3, dtype=np.float32)))


def test_activated_opacity_requires_an_opacity_property():
    with pytest.raises(ValueError, match="neither 'opacity' nor 'opacity_linear'"):
        s._activated_opacity({"x": np.zeros(1, dtype=np.float32)})


def test_fixed_square_camera_support_and_sampling(monkeypatch):
    # Fixed projection, f=100, depth=10: one voxel spans half a pixel.
    monkeypatch.setattr(s, "_tile_cameras", lambda *args: ([(None, np.eye(4))], 100, 1, 20))
    depth = dict(
        resolution=[200, 200],
        views=1,
        vertical_fov_degrees=90,
        camera_margin=1,
        clip_radius_factor=1,
    )
    centers = np.array([[0, 0, 10], [9, 0, 10], [0, 0, 10]], float)
    boxes = np.array([[1, 1, 1], [1, 1, 1], [11, 11, 11]], float)
    metrics = coverage(centers, boxes, None, None, 0.05, depth)
    assert metrics["partial_or_outside_views"] == 2
    assert metrics["never_fully_inside"] == 2
    assert metrics["depth_clipped_views"] == 1
    np.testing.assert_allclose(metrics["mean_view_pixels_per_voxel_p05_p50_p95"], [0.5] * 3)


def test_selection_oracle_detects_missing_candidate(monkeypatch):
    monkeypatch.setattr(s, "_tile_gaussian_buckets_2d", lambda *args: ({}, {}))
    result = audit_tiles(
        np.array([[0.99, 0.5, 0.5]]),
        np.array([[0.1, 0.1, 0.1]]),
        np.array([True]),
        np.zeros(3),
        np.array([1.2, 0.8, 0.8]),
        np.zeros(2),
        np.ones(2),
        np.zeros(2),
        0.05,
        {},
    )
    assert result["missing"] == 2


def test_trogir_low_opacity_rejections():
    # The complete 0.15-unit neighborhoods of two low-opacity centers in the
    # seating crop (Paolo Tosolini, CC BY 4.0, see README). IDs 3012017 and
    # 3103782 have zero and one neighbor respectively. Include a distant control.
    xyz = np.array(
        [
            [4.809248924, -0.124310359, -13.242412567],
            [4.909955978, -0.236364648, -13.063408852],
            [4.893879414, -0.092519738, -13.035870552],
            [5.029982567, 1.441880703, -16.732206345],
        ],
        dtype=np.float32,
    )
    columns = dict(zip("xyz", xyz.T, strict=True))
    columns["opacity"] = np.array([-3.3081069, -2.8457396, -0.6233514, 0.05491576])
    data = SimpleNamespace(
        count=4, columns=columns, minimum=xyz.min(axis=0), maximum=xyz.max(axis=0)
    )
    rule = dict(
        enabled=True,
        isolated_scale_enabled=False,
        opacity_max=0.1,
        neighbor_radius_voxels=3,
        min_neighbors=3,
    )
    kept, *_ = s._filter_floater_gaussians(data, {"floater_removal": rule}, 0.05)
    np.testing.assert_array_equal(kept, [2, 3])


def test_coverage_reports_angle_adjusted_sampling_and_z_stats():
    from gs_tiled_depth.virtual_depth import _camera_matrices

    # Flat plane of 16 points at z=0 with normal (0, 0, 1).
    xs, ys = np.meshgrid(np.linspace(-0.5, 0.5, 4), np.linspace(-0.5, 0.5, 4))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    ext = np.full_like(pts, 0.01)
    opacity = np.full(len(pts), 0.9, dtype=np.float32)
    target = np.zeros(3)
    # One near-normal view from above, one oblique view from below.
    cams = [
        _camera_matrices(np.array([0.0, 0.0, 5.0]), target),
        _camera_matrices(np.array([0.0, 4.33, -2.5]), target),
    ]
    depth = {
        "resolution": [400, 400],
        "views": 2,
        "vertical_fov_degrees": 60.0,
        "camera_margin": 1.0,
        "clip_radius_factor": 1.0,
    }
    focal = 400 / (2.0 * np.tan(np.radians(30.0)))
    report = coverage(
        pts,
        ext,
        np.array([-1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, 1.0]),
        0.05,
        depth,
        opacity=opacity,
        cameras_override=(cams, focal, 0.1, 20.0),
    )
    assert report["core_z_stats"]["xy_span"] == pytest.approx(2.0)
    assert report["exterior_elevation_stats"]["negative_z_view_count"] == 1
    assert report["exterior_elevation_stats"]["negative_z_view_fraction"] == pytest.approx(0.5)
    cp = report["core_probes"]
    assert cp["count"] == 16
    assert cp["effective_pixels_per_voxel"]["count"] > 0
    assert cp["near_normal_fraction_le_45deg"] > 0.4
    assert cp["grazing_fraction_gt_60deg"] is not None
    assert len(cp["camera_distance_p05_p50_p95"]) == 3
    assert len(cp["incidence_angle_deg_p05_p50_p95"]) == 3
    assert cp["fraction_good_views_ge_1"] == pytest.approx(1.0)
    assert cp["fraction_visible_only_poor"] == pytest.approx(0.0)
